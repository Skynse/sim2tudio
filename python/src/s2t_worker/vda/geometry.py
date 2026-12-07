"""The geometry of vda's perception: aligning estimated depth to the splat, lifting pixels into the world,
pooling them into voxel tokens, and expressing token positions in the gripper's frame. Plain numpy, so it is
tested without any network."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def fit_scale_shift(x: np.ndarray, y: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """The least-squares ``a, b`` with ``a * x + b ≈ y`` over ``mask`` (finite values only)."""
    m = mask & np.isfinite(x) & np.isfinite(y)
    if m.sum() < 2:
        raise ValueError("too few reference pixels to align depth")
    a, b = np.linalg.lstsq(np.stack([x[m], np.ones(m.sum())], 1), y[m], rcond=None)[0]
    return float(a), float(b)


#: Depth beyond which a pixel counts as empty, metres.
FAR = 10.0


def align_depth(disparity: np.ndarray, reference: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Metric depth from a relative-disparity estimate (larger is nearer, up to scale and shift, as monocular
    estimators give it), fitted so ``1/depth`` matches ``1/reference`` over ``mask``: the splat's depth of the
    empty scene where the image still shows it."""
    inv_ref = np.where(np.isfinite(reference) & (reference > 0), 1.0 / np.maximum(reference, 1e-6), np.nan)
    a, b = fit_scale_shift(disparity, inv_ref, mask)
    inv = a * disparity + b
    return np.where(inv > 1.0 / FAR, 1.0 / np.maximum(inv, 1e-6), np.inf)


def align_depth_robust(disparity: np.ndarray, reference: np.ndarray, mask: np.ndarray, keep: float = 0.6, rounds: int = 6) -> np.ndarray:
    """``align_depth`` with a trimmed fit: refits ``rounds`` times on the ``keep`` share of ``mask`` that fits best,
    so pixels the reference doesn't know about (objects on the desk) don't skew the scale. Reference depths past
    ``FAR`` (sky, or outside the scan) don't anchor anything."""
    inv_ref = np.where(np.isfinite(reference) & (reference > 0) & (reference < FAR), 1.0 / np.maximum(reference, 1e-6), np.nan)
    ok = mask & np.isfinite(inv_ref) & np.isfinite(disparity)
    used = ok
    for _ in range(rounds):
        a, b = fit_scale_shift(disparity, inv_ref, used)
        residual = np.abs(a * disparity + b - inv_ref)
        used = ok & (residual <= np.quantile(residual[ok], keep))
    inv = a * disparity + b
    return np.where(inv > 1.0 / FAR, 1.0 / np.maximum(inv, 1e-6), np.inf)


def align_depth_planar(disparity: np.ndarray, reference: np.ndarray, mask: np.ndarray, keep: float = 0.6, rounds: int = 6) -> np.ndarray:
    """``align_depth_robust`` with a tilt as well: ``1/depth ≈ a * disparity + b + c * u + d * v`` (``u, v`` the
    cell's position across the image, -1..1). Monocular estimators get a surface's slope slightly wrong, which a
    scale and shift alone leave as a ramp of false foreground across a desk."""
    h, w = disparity.shape
    u, v = np.meshgrid(np.linspace(-1, 1, w), np.linspace(-1, 1, h))
    inv_ref = np.where(np.isfinite(reference) & (reference > 0) & (reference < FAR), 1.0 / np.maximum(reference, 1e-6), np.nan)
    ok = mask & np.isfinite(inv_ref) & np.isfinite(disparity)
    if ok.sum() < 8:
        raise ValueError("too few reference pixels to align depth")
    basis = np.stack([disparity, np.ones_like(disparity), u, v], -1)
    used = ok
    for _ in range(rounds):
        coef = np.linalg.lstsq(basis[used], inv_ref[used], rcond=None)[0]
        residual = np.abs(basis @ coef - inv_ref)
        used = ok & (residual <= np.quantile(residual[ok], keep))
    inv = basis @ coef
    return np.where(inv > 1.0 / FAR, 1.0 / np.maximum(inv, 1e-6), np.inf)


def scaled_intrinsics(k: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """``k`` for an image resized by ``sx`` across and ``sy`` down (pixel-edge convention)."""
    out = np.asarray(k, dtype=np.float64).copy()
    out[0] *= sx
    out[1] *= sy
    return out


def backproject(depth: np.ndarray, k: np.ndarray, view: np.ndarray) -> np.ndarray:
    """World points (H, W, 3) of every pixel centre, from depth along the optical axis, the pinhole ``k`` and the
    OpenCV world-to-camera ``view``."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    # Empty pixels (infinite depth) come out non-finite, which Grid.index treats as outside.
    with np.errstate(invalid="ignore"):
        x = (u - k[0, 2]) / k[0, 0] * depth
        y = (v - k[1, 2]) / k[1, 1] * depth
        cam = np.stack([x, y, depth], -1)
        r, t = view[:3, :3], view[:3, 3]
        return (cam - t) @ r  # r^T (p - t), row-wise


@dataclass(frozen=True)
class Grid:
    """The workspace's voxel grid in the world (metres): the box from ``lo`` to ``hi`` in cubes of ``cell``."""

    lo: tuple[float, float, float] = (-0.05, -0.30, -0.02)
    hi: tuple[float, float, float] = (0.55, 0.30, 0.28)
    cell: float = 0.02

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(int(round((h - l) / self.cell)) for l, h in zip(self.lo, self.hi))

    def index(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Each point's flat voxel index, and whether it is inside the grid."""
        ijk = np.floor((points - np.asarray(self.lo)) / self.cell).astype(np.int64)
        shape = np.asarray(self.shape)
        inside = np.all((ijk >= 0) & (ijk < shape), axis=-1) & np.all(np.isfinite(points), axis=-1)
        ijk = np.clip(ijk, 0, shape - 1)
        return np.ravel_multi_index(ijk.T, self.shape), inside


@dataclass
class Tokens:
    """Object tokens of one frame: up to K voxels, padded. Positions are voxel means in the world."""

    position: np.ndarray  # (K, 3)
    feature: np.ndarray  # (K, C)
    score: np.ndarray  # (K,) summed foreground score; 0 where padded
    valid: np.ndarray  # (K,) bool


def voxel_tokens(points: np.ndarray, features, scores: np.ndarray, grid: Grid, k: int) -> Tokens:
    """Pools foreground points into voxels and keeps the ``k`` with the most foreground score: each token is the
    score-weighted mean position and feature of its voxel's points. ``points`` (N, 3) and ``scores`` (N,) are the
    foreground cells of every camera together; ``features`` is either (N, C), or a pair ``(table, index)`` where
    point ``i``'s feature is ``table[index[i]]`` (many fine cells share one patch's feature)."""
    from scipy import sparse

    table, index = features if isinstance(features, tuple) else (features, np.arange(len(features)))
    c = table.shape[1]
    out = Tokens(np.zeros((k, 3)), np.zeros((k, c), np.float32), np.zeros(k), np.zeros(k, bool))
    idx, inside = grid.index(points)
    keep = inside & (scores > 0)
    if not keep.any():
        return out
    idx, p, s, fi = idx[keep], points[keep], scores[keep], index[keep]
    voxels, inverse = np.unique(idx, return_inverse=True)
    total = np.bincount(inverse, weights=s)
    order = np.argsort(-total, kind="stable")[:k]
    n = len(order)
    pos = np.stack([np.bincount(inverse, weights=s * p[:, i]) for i in range(3)], 1) / total[:, None]
    # Each kept voxel's weight on each feature row, as a sparse matrix, then one product.
    rank = np.full(len(voxels), -1)
    rank[order] = np.arange(n)
    sel = rank[inverse] >= 0
    w = sparse.csr_matrix((s[sel], (rank[inverse][sel], fi[sel])), shape=(n, len(table)))
    feat = np.asarray(w @ table) / total[order][:, None]
    out.position[:n] = pos[order]
    out.feature[:n] = feat
    out.score[:n] = total[order]
    out.valid[:n] = True
    return out


def in_gripper_frame(points: np.ndarray, gripper_pos: np.ndarray, gripper_rot: np.ndarray) -> np.ndarray:
    """World points expressed in the gripper's frame (``gripper_rot``'s columns are its axes in the world)."""
    return (np.asarray(points) - np.asarray(gripper_pos)) @ np.asarray(gripper_rot)


def fourier(x: np.ndarray, frequencies: np.ndarray) -> np.ndarray:
    """Sin/cos features of each coordinate at each frequency (radians per metre), plus the coordinates."""
    a = x[..., None] * frequencies  # (..., 3, F)
    return np.concatenate([x, np.sin(a).reshape(*x.shape[:-1], -1), np.cos(a).reshape(*x.shape[:-1], -1)], -1)
