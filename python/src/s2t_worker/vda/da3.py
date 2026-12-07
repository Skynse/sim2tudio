"""Uncalibrated multi-view 3D perception backed by Depth Anything 3 (DA3-SMALL).

Replaces the calibrated splat + Depth Anything V2 + objectness-probe + twin-arm-mask pipeline with a single
joint forward pass over raw ``[wrist, front]`` RGB frames. DA3-SMALL runs a DINOv2-S backbone with cross-view
3D attention and predicts per-view depth, confidence, intrinsics and relative extrinsics with view 0 (the
wrist camera) as the identity frame.

Metric scale and gripper-frame alignment come purely from the arm's forward kinematics on a flat desk
(``z = 0``): downward-pointing wrist rays have an exact analytical distance to ``z = 0`` from the wrist
camera's FK height, so taking a robust lower-tail ratio (ignoring closer jaws and objects) recovers true
metres on any desk or counter without ChArUco calibration or a splat. Every patch from both views is lifted
into true metric world coordinates, so ``icl`` transforms current, demo, and history tokens into the exact
metric gripper frame. Spatial cells are pooled by nearest (minimum-depth) patch to avoid smearing object
edges into mid-air."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image

from .geometry import Tokens
from .perception import CameraView, FrameTokens

#: Apache-2.0 multi-view model: ViT-S (384-d) with cross-view attention.
MODEL_ID = "depth-anything/DA3-SMALL"
PATCH = 14
#: Default input size (multiples of 14: 18 x 24 patch grid; ~24 ms in bf16 on RTX 3060 for 2 views).
DEFAULT_H, DEFAULT_W = 252, 336
#: ImageNet normalization expected by DA3's DINOv2 backbone.
_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass(frozen=True)
class DA3Config:
    """Resolution, spatial token grids, and desk-plane metric scaling for ``DA3Perception``."""

    model_id: str = MODEL_ID
    height: int = DEFAULT_H
    width: int = DEFAULT_W
    #: Spatial token grids ``(rows, cols)`` for view 0 (wrist: 3x3 patches/cell) and view 1+ (front: 3x4
    #: patches/cell). Both must divide the patch grid ``(height // 14, width // 14)`` evenly.
    wrist_grid: tuple[int, int] = (6, 8)
    other_grid: tuple[int, int] = (6, 6)
    #: Percentile of per-pixel desk-plane scale ratios ``(desk_z - cam_z) / ray_z`` used to lock onto the
    #: desk surface while ignoring closer jaws and foreground objects (which have larger scale ratios).
    desk_percentile: float = 25.0
    #: Fallback scale multiplier when no FK camera pose is supplied or the wrist camera looks horizontally/up.
    fallback_scale: float = 0.25
    #: Use bfloat16 autocast on CUDA for ~2x speedup.
    amp: bool = True


def _preprocess(images: list[np.ndarray], height: int, width: int) -> np.ndarray:
    """Resizes RGB uint8 images to ``(height, width)`` and applies ImageNet normalization -> ``(V, 3, H, W)``."""
    out = np.empty((len(images), 3, height, width), np.float32)
    for i, img in enumerate(images):
        if img.shape[0] != height or img.shape[1] != width:
            img = np.asarray(Image.fromarray(img).resize((width, height), Image.BILINEAR))
        x = (img.astype(np.float32) / 255.0 - _MEAN) / _STD
        out[i] = x.transpose(2, 0, 1)
    return out


def backproject_to_ref(
    depth: np.ndarray,
    intrinsics: np.ndarray,
    extrinsics: np.ndarray,
) -> np.ndarray:
    """Back-projects per-view depth maps ``(V, H, W)`` into view 0's OpenCV 3D frame using w2c ``extrinsics``
    ``(V, 3, 4)`` and ``intrinsics`` ``(V, 3, 3)`` -> ``(V, H, W, 3)``."""
    v, h, w = depth.shape
    ys, xs = np.meshgrid(np.arange(h, dtype=np.float32) + 0.5, np.arange(w, dtype=np.float32) + 0.5, indexing="ij")
    pts = np.empty((v, h, w, 3), np.float32)
    for i in range(v):
        fx, fy = float(intrinsics[i, 0, 0]), float(intrinsics[i, 1, 1])
        cx, cy = float(intrinsics[i, 0, 2]), float(intrinsics[i, 1, 2])
        z = depth[i].astype(np.float32)
        cam = np.stack([(xs - cx) / max(fx, 1e-6) * z, (ys - cy) / max(fy, 1e-6) * z, z], axis=-1)
        # DA3 extrinsics are world-to-camera [R | t] with view 0 at identity: p_ref = R^T (p_cam - t).
        r = extrinsics[i, :, :3].astype(np.float32)
        t = extrinsics[i, :, 3].astype(np.float32)
        pts[i] = np.einsum("hwc,dc->hwd", cam - t, r.T)
    return pts


def metric_world_points(
    pts_ref: np.ndarray,
    cam_pos: np.ndarray,
    cam_rot_cv: np.ndarray,
    desk_z: float = 0.0,
    desk_percentile: float = 25.0,
    fallback_scale: float = 0.25,
) -> tuple[np.ndarray, float]:
    """Scales DA3's view-0-frame 3D points ``(V, H, W, 3)`` into true metric world coordinates using the wrist
    camera's FK pose ``(cam_pos, cam_rot_cv)`` above the desk plane ``z = desk_z``.

    For every downward-pointing wrist ray, ``s_pixel = (desk_z - cam_pos[2]) / ray_world_z`` is the exact scale
    that places that pixel on ``z = desk_z``. Closer foreground objects and jaws have larger ``s_pixel``, so a
    lower-tail percentile (``desk_percentile``) locks cleanly onto the desk plane."""
    p_cam = np.asarray(cam_pos, np.float32)
    r_cam = np.asarray(cam_rot_cv, np.float32)
    d_w = np.einsum("hwc,dc->hwd", pts_ref[0], r_cam)
    norms = np.linalg.norm(d_w, axis=-1)
    down = np.isfinite(norms) & (norms > 1e-4) & (d_w[..., 2] < -0.15 * norms)
    if down.sum() >= 20 and p_cam[2] > desk_z + 0.01:
        s_pix = (desk_z - p_cam[2]) / d_w[down, 2]
        s_pix = s_pix[np.isfinite(s_pix) & (s_pix > 0.01) & (s_pix < 5.0)]
        if len(s_pix) >= 20:
            scale = float(np.clip(np.percentile(s_pix, desk_percentile), 0.03, 2.0))
        else:
            scale = _fallback_scale(pts_ref[0], fallback_scale)
    else:
        scale = _fallback_scale(pts_ref[0], fallback_scale)
    world = p_cam + np.einsum("vhwc,dc->vhwd", pts_ref * scale, r_cam)
    return world.astype(np.float32), scale


def _fallback_scale(pts0: np.ndarray, fallback_scale: float) -> float:
    z = pts0[..., 2]
    ok = np.isfinite(z) & (z > 1e-4)
    med = float(np.median(z[ok])) if ok.any() else 1.0
    return fallback_scale / max(med, 1e-3)


def _patch_center_sample(arr: np.ndarray, ph: int, pw: int) -> np.ndarray:
    """Samples the center pixel of each ``(H // ph, W // pw)`` patch from ``(H, W, ...)`` -> ``(ph, pw, ...)``."""
    h, w = arr.shape[:2]
    sh, sw = h // ph, w // pw
    ys = np.arange(ph) * sh + sh // 2
    xs = np.arange(pw) * sw + sw // 2
    return arr[np.ix_(ys, xs)]


def _pool_nearest(
    pts_patch: np.ndarray,
    depth_patch: np.ndarray,
    conf_patch: np.ndarray,
    feat_patch: np.ndarray,
    gh: int,
    gw: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pools a ``(ph, pw)`` patch grid into ``(gh * gw)`` tokens by selecting the nearest (minimum-depth) valid
    patch in each cell for both 3D position and feature, avoiding mid-air edge smearing."""
    ph, pw = depth_patch.shape
    assert ph % gh == 0 and pw % gw == 0, f"grid {(gh, gw)} does not divide {(ph, pw)}"
    bh, bw = ph // gh, pw // gw
    n_cells = gh * gw
    cell_size = bh * bw

    d = depth_patch.reshape(gh, bh, gw, bw).transpose(0, 2, 1, 3).reshape(n_cells, cell_size)
    p = pts_patch.reshape(gh, bh, gw, bw, 3).transpose(0, 2, 1, 3, 4).reshape(n_cells, cell_size, 3)
    c = conf_patch.reshape(gh, bh, gw, bw).transpose(0, 2, 1, 3).reshape(n_cells, cell_size)
    f = feat_patch.reshape(gh, bh, gw, bw, -1).transpose(0, 2, 1, 3, 4).reshape(n_cells, cell_size, -1)

    valid_p = np.isfinite(d) & (d > 1e-4) & np.all(np.isfinite(p), axis=-1)
    d_safe = np.where(valid_p, d, np.inf)
    best = np.argmin(d_safe, axis=1)
    rows = np.arange(n_cells)
    ok = valid_p[rows, best]
    pos = np.where(ok[:, None], p[rows, best], 0.0).astype(np.float32)
    feat = f[rows, best].astype(np.float32)
    conf = c[rows, best]
    score = np.where(ok, conf / (conf + 1.0), 0.0).astype(np.float32)
    return pos, feat, score, ok


class DA3Perception:
    """Joint multi-view 3D encoder using ``DA3-SMALL``. When given the wrist camera's FK pose ``cam_pose``
    (``(p_cam, r_cam_cv)``), lifts all patches into true metric world coordinates via the ``z = 0`` desk plane."""

    def __init__(self, config: DA3Config = DA3Config(), device: str | None = None):
        import torch
        from depth_anything_3.api import DepthAnything3

        self.config = config
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        api = DepthAnything3.from_pretrained(config.model_id).to(self.device).eval()
        self._model = api.model
        self._last_layer = len(self._model.backbone.pretrained.blocks) - 1
        self._torch = torch

    def raw(self, images: list[np.ndarray]) -> dict[str, np.ndarray]:
        """Runs DA3-SMALL on ``images`` (list of ``(H, W, 3)`` uint8 RGB, view 0 = wrist) and returns numpy
        arrays for ``depth``, ``conf``, ``extrinsics``, ``intrinsics``, ``features``, and ``points`` (in view 0's
        OpenCV 3D coordinate frame)."""
        torch = self._torch
        c = self.config
        x = torch.from_numpy(_preprocess(images, c.height, c.width))[None].to(self.device)
        ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (c.amp and self.device.startswith("cuda")) else torch.no_grad()
        with torch.no_grad(), ctx:
            out = self._model(x, export_feat_layers=[self._last_layer])
        depth = out["depth"][0].float().cpu().numpy()
        conf = out["depth_conf"][0].float().cpu().numpy()
        ext = out["extrinsics"][0].float().cpu().numpy()
        ixt = out["intrinsics"][0].float().cpu().numpy()
        feats = out["aux"][f"feat_layer_{self._last_layer}"][0].float().cpu().numpy()
        pts = backproject_to_ref(depth, ixt, ext)
        return {
            "depth": depth,
            "conf": conf,
            "extrinsics": ext,
            "intrinsics": ixt,
            "features": feats,
            "points": pts,
        }

    def observe(
        self,
        images: list[np.ndarray],
        cam_pose: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> FrameTokens:
        """Encodes raw ``[wrist, front, ...]`` RGB frames into dense 3D tokens and per-view context.

        When ``cam_pose = (p_cam, r_cam_cv)`` (the wrist camera's world FK pose) is given, tokens are returned
        in **true metric world coordinates** (metres) scaled from the ``z = 0`` desk plane. Without ``cam_pose``,
        falls back to normalized view-0 coordinates."""
        c = self.config
        r = self.raw(images)
        pts = r["points"]  # (V, H, W, 3)
        depth = r["depth"]  # (V, H, W)
        conf = r["conf"]  # (V, H, W)
        feats = r["features"]  # (V, ph, pw, 384)
        ph, pw = feats.shape[1], feats.shape[2]

        if cam_pose is not None:
            pts_out, _ = metric_world_points(pts, cam_pose[0], cam_pose[1], desk_z=0.0, desk_percentile=c.desk_percentile, fallback_scale=c.fallback_scale)
        else:
            scale = _fallback_scale(pts[0], c.fallback_scale)
            pts_out = (pts * scale).astype(np.float32)

        positions, features, scores, valids, context = [], [], [], [], []
        for i in range(len(images)):
            gh, gw = c.wrist_grid if i == 0 else c.other_grid
            p_patch = _patch_center_sample(pts_out[i], ph, pw)
            d_patch = _patch_center_sample(depth[i], ph, pw)
            c_patch = _patch_center_sample(conf[i], ph, pw)
            pos, feat, score, ok = _pool_nearest(p_patch, d_patch, c_patch, feats[i], gh, gw)
            positions.append(pos)
            features.append(feat)
            scores.append(score)
            valids.append(ok)
            context.append(feats[i].reshape(-1, feats.shape[-1]).mean(0).astype(np.float32))

        tokens = Tokens(
            position=np.concatenate(positions, axis=0),
            feature=np.concatenate(features, axis=0),
            score=np.concatenate(scores, axis=0),
            valid=np.concatenate(valids, axis=0),
        )
        return FrameTokens(tokens, np.stack(context, axis=0))

    def __call__(self, views: list[CameraView]) -> FrameTokens:
        """Drop-in ``Perception`` interface: orders ``wrist`` as view 0, reads its FK ``view`` matrix (if not
        identity) for metric desk-plane scaling, and ignores splat depth and arm masks."""
        ordered = sorted(views, key=lambda v: (0 if v.name == "wrist" else 1))
        cam_pose = None
        v0 = ordered[0].view
        if v0 is not None and not np.allclose(v0, np.eye(4)):
            # CameraView.view is OpenCV world-to-camera [R | t] -> c2w is R^T and p_cam = -R^T t.
            r_w2c = v0[:3, :3]
            t_w2c = v0[:3, 3]
            r_cam_cv = r_w2c.T
            p_cam = -(r_cam_cv @ t_w2c)
            cam_pose = (p_cam, r_cam_cv)
        return self.observe([v.rgb for v in ordered], cam_pose=cam_pose)
