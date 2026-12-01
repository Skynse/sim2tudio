"""Task specs: what to do, how to vary it, and how to tell it worked. One TOML file per task, e.g.::

    name = "pick_cube"
    instruction = "pick up the {color} cube"
    expert = "pick"            # or "pick_place"
    fps = 30
    max_seconds = 10

    [object]                   # a dynamic collider in the scene, by name
    name = "cube"
    x = [0.18, 0.30]           # where it's dropped, in the robot's frame (metres)
    y = [-0.12, 0.12]
    yaw_deg = [-45, 45]
    colors = { red = [0.85, 0.2, 0.2], blue = [0.2, 0.35, 0.85] }   # fills {color}

    [targets.left]             # pick_place only: fills {target}; one is chosen per episode
    x = [0.20, 0.28]
    y = [0.14, 0.20]

    [success]
    kind = "lifted"            # or "placed"
    height = 0.05              # lifted: metres above where it started

Everything random is drawn from one seeded generator, so an episode is reproducible from its seed."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

EXPERTS = ("pick", "pick_place")
SUCCESS_KINDS = ("lifted", "placed")


@dataclass(frozen=True)
class Region:
    x: tuple[float, float]
    y: tuple[float, float]

    def sample(self, rng: np.random.Generator) -> np.ndarray:
        return np.array([rng.uniform(*self.x), rng.uniform(*self.y)])

    def contains(self, xy, margin: float = 0.0) -> bool:
        return (self.x[0] - margin <= xy[0] <= self.x[1] + margin) and (self.y[0] - margin <= xy[1] <= self.y[1] + margin)


@dataclass(frozen=True)
class Task:
    name: str
    instruction: str
    expert: str
    fps: int
    max_seconds: float
    object: str
    region: Region
    yaw_deg: tuple[float, float]
    colors: dict[str, tuple[float, float, float]]
    targets: dict[str, Region]
    success: str
    lift_height: float = 0.05


@dataclass(frozen=True)
class Episode:
    """One draw of a task's randomisation."""

    instruction: str
    object_xy: np.ndarray
    object_yaw: float  # radians
    color: tuple[float, float, float] | None
    target_name: str | None = None
    target: Region | None = None
    target_xy: np.ndarray | None = field(default=None)


def _pair(v, what: str) -> tuple[float, float]:
    if not (isinstance(v, list) and len(v) == 2):
        raise ValueError(f"{what} must be [min, max]")
    return float(v[0]), float(v[1])


def load(path: str | Path) -> Task:
    raw = tomllib.loads(Path(path).read_text())
    return parse(raw)


def parse(raw: dict) -> Task:
    obj = raw["object"]
    expert = raw.get("expert", "pick")
    if expert not in EXPERTS:
        raise ValueError(f"unknown expert {expert!r}; expected one of {EXPERTS}")
    success = raw.get("success", {}).get("kind", "lifted" if expert == "pick" else "placed")
    if success not in SUCCESS_KINDS:
        raise ValueError(f"unknown success kind {success!r}; expected one of {SUCCESS_KINDS}")
    targets = {k: Region(_pair(v["x"], f"targets.{k}.x"), _pair(v["y"], f"targets.{k}.y")) for k, v in raw.get("targets", {}).items()}
    if expert == "pick_place" and not targets:
        raise ValueError("a pick_place task needs at least one [targets.<name>] region")
    task = Task(
        name=raw["name"],
        instruction=raw["instruction"],
        expert=expert,
        fps=int(raw.get("fps", 30)),
        max_seconds=float(raw.get("max_seconds", 12)),
        object=obj["name"],
        region=Region(_pair(obj["x"], "object.x"), _pair(obj["y"], "object.y")),
        yaw_deg=_pair(obj.get("yaw_deg", [0, 0]), "object.yaw_deg"),
        colors={k: tuple(map(float, v)) for k, v in obj.get("colors", {}).items()},
        targets=targets,
        success=success,
        lift_height=float(raw.get("success", {}).get("height", 0.05)),
    )
    # Fail early on a template that needs a variable the task can't fill.
    sample(task, np.random.default_rng(0))
    return task


def sample(task: Task, rng: np.random.Generator) -> Episode:
    """Draws one episode's object pose, colour, target and instruction."""
    color_name, color = None, None
    if task.colors:
        color_name = str(rng.choice(sorted(task.colors)))
        color = task.colors[color_name]
    target_name, target, target_xy = None, None, None
    if task.targets:
        target_name = str(rng.choice(sorted(task.targets)))
        target = task.targets[target_name]
        target_xy = target.sample(rng)
    words = {"color": color_name, "target": target_name, "object": task.object}
    try:
        instruction = task.instruction.format(**{k: v for k, v in words.items() if v is not None})
    except KeyError as e:
        raise ValueError(f"instruction uses {{{e.args[0]}}}, which this task doesn't define") from None
    return Episode(
        instruction=instruction,
        object_xy=task.region.sample(rng),
        object_yaw=float(np.radians(rng.uniform(*task.yaw_deg))),
        color=color,
        target_name=target_name,
        target=target,
        target_xy=target_xy,
    )
