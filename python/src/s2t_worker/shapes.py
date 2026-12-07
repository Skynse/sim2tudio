"""Random objects for skills that generalise: instead of one modelled object, every episode gets a new shape
(a box, an upright cylinder or a cylinder lying on its side) with random size, mass and friction. The
policy never sees the shape itself, only its **description**: where it is, how long, wide and tall its
footprint is, and which way its long side points. A detector on the real arm can say the same about any
roughly convex object (a battery, a marker, a block), so a skill learned on random shapes in sim applies to
objects it has never seen.

The description (``observation.environment_state``) is nine numbers, in metres and the robot's frame::

    x, y            the object's centre on the desk
    length, width   its footprint's long and short sides (length >= width)
    height          how tall it stands
    cos 2a, sin 2a  the long side's direction a; doubled because a footprint turned half a turn is the same
    tx, ty          where it should go

It is taken once, when the episode starts, as a detector on the real arm would; it doesn't follow the
object while it's carried.

Rotation tasks append the direction the long side should end up in, doubled the same way
(``ROTATE_STATE_NAMES``), so the policy learns to turn an object rather than only move it."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

KINDS = ("box", "cylinder", "lying_cylinder")
#: Names for the environment-state vector, in order.
STATE_NAMES = ["x", "y", "length", "width", "height", "cos2yaw", "sin2yaw", "target_x", "target_y"]
#: The description for rotation tasks: the same, plus the long side's target direction.
ROTATE_STATE_NAMES = [*STATE_NAMES, "target_cos2yaw", "target_sin2yaw"]


@dataclass(frozen=True)
class ShapeRanges:
    """What random objects may be. Lengths are full sizes in metres. ``max_grip`` caps the side the jaws close
    across, so every object fits the gripper."""

    kinds: tuple[str, ...] = KINDS
    length: tuple[float, float] = (0.02, 0.10)
    width: tuple[float, float] = (0.015, 0.05)
    height: tuple[float, float] = (0.015, 0.06)
    mass_kg: tuple[float, float] = (0.01, 0.12)
    friction: tuple[float, float] = (0.6, 1.2)
    max_grip: float = 0.06
    #: The least length over width, so rotation tasks only get objects whose direction is plain to see.
    min_aspect: float = 1.0

    def __post_init__(self):
        unknown = set(self.kinds) - set(KINDS)
        if unknown or not self.kinds:
            raise ValueError(f"shape kinds must be some of {KINDS}; got {self.kinds}")
        for name in ("length", "width", "height", "mass_kg", "friction"):
            lo, hi = getattr(self, name)
            if not 0 < lo <= hi:
                raise ValueError(f"shapes.{name} must be [min, max] with 0 < min <= max")
        if self.min_aspect < 1.0:
            raise ValueError("shapes.min_aspect must be at least 1")
        if self.min_aspect > 1.0 and "cylinder" in self.kinds:
            raise ValueError("an upright cylinder is round, so it can't meet shapes.min_aspect; leave it out of kinds")


@dataclass(frozen=True)
class Shape:
    """One object: its kind and full footprint sizes (``length`` along its own x, ``length >= width``)."""

    kind: str
    length: float
    width: float
    height: float
    mass_kg: float
    friction: float
    rgba: tuple[float, float, float, float]

    @property
    def grip(self) -> float:
        """The width the jaws close across: the footprint's short side."""
        return self.width

    @property
    def elongated(self) -> bool:
        """Whether the jaws must close across the short side (the long one wouldn't fit, or would grip badly)."""
        return self.length > 1.2 * self.width

    def geom(self) -> tuple[int, np.ndarray, np.ndarray]:
        """MuJoCo geom type, size and orientation (in the body frame, whose x is the long side)."""
        if self.kind == "box":
            return mujoco.mjtGeom.mjGEOM_BOX, np.array([self.length / 2, self.width / 2, self.height / 2]), np.array([1.0, 0, 0, 0])
        if self.kind == "cylinder":
            return mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([self.width / 2, self.height / 2, 0.0]), np.array([1.0, 0, 0, 0])
        # Lying on its side: the cylinder's axis turned from z onto x.
        s = np.sqrt(0.5)
        return mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([self.width / 2, self.length / 2, 0.0]), np.array([s, 0, s, 0])


def random_shape(ranges: ShapeRanges, rng: np.random.Generator) -> Shape:
    """Draws one object within ``ranges``."""
    kind = str(rng.choice(ranges.kinds))
    width = rng.uniform(ranges.width[0], min(ranges.width[1], ranges.max_grip))
    if kind == "cylinder":
        length = width  # Round: its footprint is a circle.
        height = rng.uniform(*ranges.height)
    elif kind == "lying_cylinder":
        shortest = max(ranges.length[0], width * ranges.min_aspect)
        length = rng.uniform(shortest, max(ranges.length[1], shortest))
        height = width  # Its diameter, which is also its footprint's width.
    else:
        shortest = max(ranges.length[0], width * ranges.min_aspect)
        length = rng.uniform(shortest, max(ranges.length[1], shortest))
        height = rng.uniform(*ranges.height)
    rgba = (*rng.uniform(0.15, 0.95, 3), 1.0)
    return Shape(kind, float(length), float(width), float(height), float(rng.uniform(*ranges.mass_kg)), float(rng.uniform(*ranges.friction)), tuple(map(float, rgba)))


def apply(spec: mujoco.MjSpec, body: str, shape: Shape) -> None:
    """Turns the scene's dynamic object ``body`` (its first geom) into ``shape``. Compile the spec afterwards."""
    b = spec.body(body)
    if b is None:
        raise ValueError(f"the scene has no object called {body!r}")
    geoms = b.geoms
    if not geoms:
        raise ValueError(f"{body!r} has no geom to reshape")
    g = geoms[0]
    g.type, size, g.quat = shape.geom()
    g.size = size
    g.mass = shape.mass_kg
    g.friction = [shape.friction, 0.005, 0.0001]
    # Torsional and rolling friction too: jaws meet a round object along a line, which MuJoCo models as
    # a point, and without them the object pivots out of the grip.
    g.condim = 6
    g.rgba = shape.rgba


def describe(shape: Shape, xy, yaw: float, target_xy, target_yaw: float | None = None) -> np.ndarray:
    """The description of ``shape`` lying at ``xy`` with its long side at ``yaw`` radians: nine numbers, or
    eleven with the direction a rotation task should leave it in (``target_yaw``)."""
    values = [xy[0], xy[1], shape.length, shape.width, shape.height, np.cos(2 * yaw), np.sin(2 * yaw), target_xy[0], target_xy[1]]
    if target_yaw is not None:
        values += [np.cos(2 * target_yaw), np.sin(2 * target_yaw)]
    return np.array(values, dtype=np.float32)
