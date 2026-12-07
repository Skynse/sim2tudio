"""vda's perception: from camera images to object tokens in the world.

Each camera's image goes through frozen DINOv2 (patch features) and Depth Anything V2 (relative depth). The
depth is aligned to known geometry: the splat's depth of the empty scene and the robot model's depth at the
measured joints, with a trimmed least-squares fit so the objects (which neither knows about) don't skew it. A
patch is foreground where it stands closer to the camera than the empty scene's surface, and isn't the arm.
Foreground patches are lifted into the world and ``geometry.voxel_tokens`` pools them into object tokens.

Foreground is decided by geometry, not appearance: the splat's look (a synthetic desk top, scan blur, other
lighting) doesn't match the real camera's, but its shape does. Checked on real stills: comparing DINO features
with the splat render flagged the whole real desk, while the aligned depth put it within a few millimetres.

Nothing here reads simulator ground truth about the objects: the inputs are the image, the camera's pose, the
splat and the robot's joints, all of which the real arm has too."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import geometry as g

#: DINOv2's patch size, and the image size every camera is resized to (a 32 x 24 patch grid).
PATCH = 14
INPUT_W, INPUT_H = 448, 336
#: Foreground is decided on a grid this many times finer than the patches (4 px cells at the input size), so
#: masking the arm doesn't also mask what is between the jaws.
FINE = 4
FINE_H, FINE_W = INPUT_H // PATCH * FINE, INPUT_W // PATCH * FINE
DINO = "facebook/dinov2-small"
DEPTH = "depth-anything/Depth-Anything-V2-Small-hf"
FEATURE_DIM = 384


@dataclass
class CameraView:
    """What one camera contributes to a frame. ``k`` and the background are at the image's resolution; ``view``
    is the OpenCV world-to-camera matrix."""

    name: str
    rgb: np.ndarray  # (H, W, 3) uint8
    k: np.ndarray
    view: np.ndarray
    background_depth: np.ndarray  # (H, W) metres, inf where empty: the splat alone, from the same pose
    arm: np.ndarray  # (H, W) bool: the robot model drawn at the measured joints
    arm_depth: np.ndarray  # (H, W) metres: the robot model's depth (used where ``arm``)


@dataclass(frozen=True)
class PerceptionConfig:
    """How far closer than the empty scene's surface (metres) a patch must be to count: its foreground score
    ramps from 0 at ``closer_lo`` to 1 at ``closer_hi``."""

    closer_lo: float = 0.008
    closer_hi: float = 0.02
    #: The same ramp as a share of the empty scene's depth, used where it's larger: monocular depth's error grows
    #: with distance, so a far camera needs more margin than a near one.
    closer_rel: tuple[float, float] = (0.0, 0.0)
    #: Depth is aligned only on what lies near the work area (the grid's box grown by this much, metres): the room
    #: beyond would otherwise decide the fit and leave the desk wrong.
    anchor_margin: float = 0.15
    #: Fit a tilt too (``geometry.align_depth_planar``), not only scale and shift. Off: a flat desk's inverse
    #: depth is itself a plane in the image, so the tilt alone fits it and objects vanish.
    planar: bool = False
    #: Decide foreground with the objectness probe (``objectness``) when it's trained; depth then only places
    #: points and rules out what lies behind the empty scene.
    objectness: bool = True
    #: Minimum probe probability for a patch to count as an object; below this it's zeroed so bare-desk
    #: patches don't fill empty token slots.
    objectness_min: float = 0.25
    #: How far behind the empty scene's surface a point may seem and still count (metres): estimated depth is
    #: rough, but an object can't be behind the desk (tightened to 1 cm so desk cable holes are dropped).
    behind_slack: float = 0.01
    #: The cameras whose foreground becomes tokens (None: all). The front camera's monocular depth is wrong by
    #: decimetres at its grazing angle, and its pose drifts between sessions; the wrist camera's comes from the
    #: arm's joints. The others still give context.
    token_cameras: tuple[str, ...] | None = ("wrist",)
    #: Patches with more of the arm than this are left out, as are their neighbours (its shadow and edges).
    max_arm: float = 0.05
    #: How many fine cells (about 5 px each) around the arm are left out too. On the real arm the twin's jaws
    #: drawn from the wrist camera miss the real ones' edges by a few cells; in sim they match exactly.
    arm_margin: int = 1
    #: Patches at least this much arm anchor the depth fit to the robot model's depth.
    solid_arm: float = 0.95
    #: The depth fit keeps this share of its anchors with the smallest residuals, refitting a few times.
    keep: float = 0.6
    rounds: int = 6
    #: Lifted points lower than this (metres above the desk) are depth errors, not objects on it.
    min_height: float = 0.005
    tokens: int = 64
    grid: g.Grid = field(default_factory=g.Grid)


@dataclass
class FrameTokens:
    """One frame as the policy sees it: object tokens (world positions) and one context feature per camera."""

    tokens: g.Tokens
    context: np.ndarray  # (cameras, C)


def _pool(a: np.ndarray, gh: int, gw: int, how: str = "mean") -> np.ndarray:
    """Mean of ``a`` (H, W) over a ``gh`` x ``gw`` grid of cells, ignoring non-finite values (inf where a cell has
    none). ``how="min"`` takes the nearest instead, for depth at object edges."""
    h, w = a.shape
    ys = np.linspace(0, h, gh + 1).astype(int)[:-1]
    xs = np.linspace(0, w, gw + 1).astype(int)[:-1]
    a = a.astype(np.float64)
    finite = np.isfinite(a)
    if how == "min":
        rows = np.minimum.reduceat(np.where(finite, a, np.inf), ys, axis=0)
        return np.minimum.reduceat(rows, xs, axis=1)
    total = np.add.reduceat(np.add.reduceat(np.where(finite, a, 0.0), ys, axis=0), xs, axis=1)
    count = np.add.reduceat(np.add.reduceat(finite.astype(np.float64), ys, axis=0), xs, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.inf)


def _dilate(mask: np.ndarray) -> np.ndarray:
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _border_mask(rgb: np.ndarray) -> np.ndarray:
    """Exact-black pixels connected to the image edges (left by lens undistortion), never interior dark objects."""
    black = (rgb == 0).all(axis=-1)
    if not (black[0].any() or black[-1].any() or black[:, 0].any() or black[:, -1].any()):
        return np.zeros(black.shape, bool)
    from scipy.ndimage import label

    labels, _ = label(black)
    edges = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    edges = edges[edges > 0]
    return np.isin(labels, edges)


class Encoders:
    """The frozen networks: DINOv2-small for patch features, Depth Anything V2 Small for relative depth (both
    Apache-2.0), in half precision on ``device``."""

    MEAN = np.array([0.485, 0.456, 0.406])
    STD = np.array([0.229, 0.224, 0.225])

    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoModelForDepthEstimation

        self.torch, self.device = torch, torch.device(device)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.dtype = dtype
        self.dino = AutoModel.from_pretrained(DINO, dtype=dtype).to(self.device).eval()
        self.depth = AutoModelForDepthEstimation.from_pretrained(DEPTH, dtype=dtype).to(self.device).eval()

    def _batch(self, images: list[np.ndarray]):
        torch = self.torch
        x = torch.from_numpy(np.stack(images)).to(self.device).permute(0, 3, 1, 2).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(INPUT_H, INPUT_W), mode="bilinear", antialias=True, align_corners=False)
        mean = torch.tensor(self.MEAN, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(self.STD, device=self.device).view(1, 3, 1, 1)
        return ((x - mean) / std).to(self.dtype)

    def features(self, images: list[np.ndarray]) -> np.ndarray:
        """Unit-length patch features (N, 24, 32, C)."""
        with self.torch.no_grad():
            h = self.dino(pixel_values=self._batch(images)).last_hidden_state[:, 1:].float()
        h = h / h.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return h.reshape(len(images), INPUT_H // PATCH, INPUT_W // PATCH, -1).cpu().numpy()

    def disparity(self, images: list[np.ndarray]) -> np.ndarray:
        """Relative disparity (N, FINE_H, FINE_W): larger is nearer, up to scale and shift."""
        with self.torch.no_grad():
            d = self.depth(pixel_values=self._batch(images)).predicted_depth.float()
            d = self.torch.nn.functional.adaptive_avg_pool2d(d[:, None], (FINE_H, FINE_W))[:, 0]
        return d.cpu().numpy()


class Perception:
    """Turns a frame's camera views into ``FrameTokens``."""

    def __init__(self, encoders: Encoders, config: PerceptionConfig = PerceptionConfig()):
        self.encoders, self.config = encoders, config
        from . import objectness

        self.objectness = objectness.Objectness(str(encoders.device)) if objectness.available() else None

    def foreground(self, v: CameraView, disparity: np.ndarray, patch_object: np.ndarray | None = None):
        """One camera's fine-grid foreground: aligned depth, the empty scene's depth, the (dilated) arm, the
        foreground score and the lifted points. None when depth can't be aligned."""
        c = self.config
        gh, gw = FINE_H, FINE_W
        arm_share = _pool(v.arm.astype(np.float32), gh, gw)
        arm = arm_share > c.max_arm
        for _ in range(c.arm_margin):
            arm = _dilate(arm)
        border = _dilate(_pool(_border_mask(v.rgb).astype(np.float32), gh, gw) > 0.0)
        bg_depth = _pool(v.background_depth, gh, gw)
        reference = np.where(arm_share >= c.solid_arm, _pool(np.where(v.arm, v.arm_depth, np.nan), gh, gw), bg_depth)
        anchors = np.isfinite(reference) & ~border & ((arm_share >= c.solid_arm) | ~arm)
        h, w = v.rgb.shape[:2]
        k = g.scaled_intrinsics(v.k, gw / w, gh / h)
        if c.anchor_margin is not None:
            bp = g.backproject(np.where(np.isfinite(reference), reference, np.inf), k, v.view)
            lo, hi = np.asarray(c.grid.lo) - c.anchor_margin, np.asarray(c.grid.hi) + c.anchor_margin
            with np.errstate(invalid="ignore"):
                anchors &= np.all((bp >= lo) & (bp <= hi), axis=-1)
        align = g.align_depth_planar if c.planar else g.align_depth_robust
        try:
            depth = align(disparity, reference, anchors, c.keep, c.rounds)
        except ValueError:
            return None
        if patch_object is not None:
            gated = np.where(patch_object >= c.objectness_min, patch_object, 0.0)
            score = np.repeat(np.repeat(gated, FINE, 0), FINE, 1).astype(np.float64)
            with np.errstate(invalid="ignore"):
                score[~(depth < bg_depth + c.behind_slack) & np.isfinite(bg_depth)] = 0.0
        else:
            lo = np.maximum(c.closer_lo, c.closer_rel[0] * bg_depth)
            hi = np.maximum(np.maximum(c.closer_hi, c.closer_rel[1] * bg_depth), lo + 1e-3)
            with np.errstate(invalid="ignore"):
                score = np.clip((bg_depth - depth - lo) / (hi - lo), 0.0, 1.0)
        score[arm | border | ~np.isfinite(depth) | ~np.isfinite(bg_depth)] = 0.0
        p = g.backproject(depth, k, v.view)
        with np.errstate(invalid="ignore"):
            score[~(p[..., 2] >= c.min_height)] = 0.0
        return depth, bg_depth, arm | border, score, p

    def __call__(self, views: list[CameraView]) -> FrameTokens:
        c = self.config
        gh, gw = FINE_H, FINE_W
        feats = self.encoders.features([v.rgb for v in views])
        disparity = self.encoders.disparity([v.rgb for v in views])
        points, features, scores, context = [], [], [], []
        for i, v in enumerate(views):
            # Each fine cell carries its patch's feature: an index into this camera's patch table.
            ph, pw = feats[i].shape[:2]
            table = feats[i].reshape(ph * pw, -1)
            cell_patch = (np.arange(gh)[:, None] // FINE) * pw + np.arange(gw)[None, :] // FINE
            probe = self.objectness(feats[i]) if (c.objectness and self.objectness is not None) else None
            fg = self.foreground(v, disparity[i], probe)
            if fg is None:
                context.append(np.zeros(table.shape[-1], np.float32))
                continue
            _, _, arm, score, p = fg
            quiet = (score == 0) & ~arm
            context.append(table[cell_patch[quiet]].mean(0) if quiet.any() else np.zeros(table.shape[-1], np.float32))
            if c.token_cameras is not None and v.name not in c.token_cameras:
                continue
            points.append(p.reshape(-1, 3))
            features.append((table, cell_patch.reshape(-1)))
            scores.append(score.reshape(-1))
        if points:
            # One table for every camera, with each camera's indices shifted past the ones before.
            offsets = np.cumsum([0] + [len(t) for t, _ in features[:-1]])
            table = np.concatenate([t for t, _ in features])
            index = np.concatenate([ix + o for (_, ix), o in zip(features, offsets)])
            tokens = g.voxel_tokens(np.concatenate(points), (table, index), np.concatenate(scores), c.grid, c.tokens)
        else:
            tokens = g.voxel_tokens(np.zeros((0, 3)), np.zeros((0, FEATURE_DIM)), np.zeros(0), c.grid, c.tokens)
        return FrameTokens(tokens, np.stack(context).astype(np.float32))
