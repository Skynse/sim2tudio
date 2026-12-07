"""The bundle the studio writes for the worker (``s2t-jobs`` on the Rust side): the scene as MJCF, the splat
with its world transform and eraser volumes, the cameras, and optionally a simulation state to render."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .erasers import EraserRef

BUNDLE_VERSION = 1


@dataclass(frozen=True)
class SplatRef:
    """A splat file and its world placement: ``world = scale * rotate(local) + translation``."""

    path: Path
    translation: tuple[float, float, float]
    rotation_xyzw: tuple[float, float, float, float]
    scale: float
    #: Eraser volumes in the splat's local frame; their Gaussians are left out of renders.
    erasers: tuple[EraserRef, ...] = field(default=())
    #: Splat pixels this close (metres, along the normal) to a static collider are taken to be that surface.
    surface_snap: float = 0.08


@dataclass(frozen=True)
class CameraRef:
    """A camera to render, by its MuJoCo (and LeRobot) name, at its real resolution."""

    name: str
    width: int
    height: int


@dataclass(frozen=True)
class Bundle:
    mjcf: Path
    splat: SplatRef | None
    cameras: list[CameraRef]
    qpos: list[float] | None


def load(path: str | Path) -> Bundle:
    """Reads a ``bundle.json``."""
    raw = json.loads(Path(path).read_text())
    if raw.get("version") != BUNDLE_VERSION:
        raise ValueError(f"bundle version {raw.get('version')} isn't {BUNDLE_VERSION}; update the worker or the app")
    splat = raw.get("splat")
    return Bundle(
        mjcf=Path(raw["mjcf"]),
        splat=SplatRef(
            path=Path(splat["path"]),
            translation=tuple(splat["translation"]),
            rotation_xyzw=tuple(splat["rotation"]),
            scale=float(splat["scale"]),
            erasers=tuple(EraserRef.from_json(e) for e in splat.get("erasers", [])),
            surface_snap=float(splat.get("surface_snap", 0.08)),
        )
        if splat
        else None,
        cameras=[CameraRef(c["name"], int(c["width"]), int(c["height"])) for c in raw["cameras"]],
        qpos=raw.get("qpos"),
    )
