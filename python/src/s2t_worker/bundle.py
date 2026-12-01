"""The bundle the studio writes for the worker (``s2t-jobs`` on the Rust side): the scene as MJCF, the splat
and its world transform, the cameras, and optionally a simulation state to render."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

BUNDLE_VERSION = 1


@dataclass(frozen=True)
class SplatRef:
    """A splat file and its world placement: ``world = scale * rotate(local) + translation``."""

    path: Path
    translation: tuple[float, float, float]
    rotation_xyzw: tuple[float, float, float, float]
    scale: float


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
        )
        if splat
        else None,
        cameras=[CameraRef(c["name"], int(c["width"]), int(c["height"])) for c in raw["cameras"]],
        qpos=raw.get("qpos"),
    )
