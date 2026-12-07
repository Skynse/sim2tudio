"""Splat erasers on the worker side: the volumes the studio's eraser entities describe, applied to the
Gaussians before rendering so dataset frames show exactly what the viewport shows.

This mirrors ``s2t_scene::hidden_mask`` (crates/s2t-scene/src/eraser.rs): a Gaussian is hidden if its centre
is inside any "erase" volume, or if there are "keep" volumes and it is inside none of them. Volumes are posed
in the splat's local frame and sized in its units, so they apply to the PLY's means directly."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EraserRef:
    """One eraser volume from the bundle: its pose in the splat's frame, its shape and its mode."""

    translation: tuple[float, float, float]
    rotation_xyzw: tuple[float, float, float, float]
    shape: dict
    mode: str  # "erase" or "keep"

    @staticmethod
    def from_json(raw: dict) -> "EraserRef":
        return EraserRef(tuple(raw["translation"]), tuple(raw["rotation"]), dict(raw["shape"]), raw.get("mode", "erase"))


def _rotation_matrix(xyzw) -> np.ndarray:
    x, y, z, w = xyzw
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def contains(shape: dict, p: np.ndarray) -> np.ndarray:
    """Which points (N, 3), in the shape's own frame, are inside it. Same rules as ``Shape::contains``."""
    kind = shape["type"]
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    if kind == "box":
        h = np.asarray(shape["half_extents"])
        return (np.abs(p) <= h).all(axis=1)
    if kind == "sphere":
        return (p * p).sum(axis=1) <= shape["radius"] ** 2
    if kind == "capsule":
        r, l = shape["radius"], shape["half_length"]
        zc = np.clip(z, -l, l)
        return x * x + y * y + (z - zc) ** 2 <= r * r
    if kind == "cylinder":
        r, l = shape["radius"], shape["half_length"]
        return (np.abs(z) <= l) & (x * x + y * y <= r * r)
    if kind == "plane":
        hx, hy = shape["half_size"]
        inside = z <= 0
        if hx != 0 or hy != 0:
            inside &= (np.abs(x) <= hx) & (np.abs(y) <= hy)
        return inside
    raise ValueError(f"unknown eraser shape {kind!r}")


def hidden_mask(means: np.ndarray, erasers: list[EraserRef]) -> np.ndarray:
    """Which Gaussians (by splat-local centre, (N, 3)) the erasers hide."""
    means = np.asarray(means, dtype=np.float64)
    hidden = np.zeros(len(means), dtype=bool)
    keeps = [e for e in erasers if e.mode == "keep"]
    inside = lambda e: contains(e.shape, (means - np.asarray(e.translation)) @ _rotation_matrix(e.rotation_xyzw))  # noqa: E731
    if keeps:
        kept = np.zeros(len(means), dtype=bool)
        for e in keeps:
            kept |= inside(e)
        hidden |= ~kept
    for e in erasers:
        if e.mode == "erase":
            hidden |= inside(e)
    return hidden
