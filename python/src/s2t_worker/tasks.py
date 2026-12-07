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

A task with a ``[shapes]`` section (see ``shapes.ShapeRanges``) reshapes its object into a new random one every
episode and records it by description instead of by camera (``observation = "state"``), for skills that work
on objects never seen::

    [shapes]
    kinds = ["box", "cylinder", "lying_cylinder"]
    width = [0.015, 0.05]      # the side the jaws close across
    min_separation = 0.10      # pick_place: the target is at least this far from the object

A ``reorient`` task turns its object to a new direction and sets it back down, where it lay or at a target::

    expert = "reorient"
    instruction = "turn the object to {angle} degrees"   # {angle}: the target direction, -90 to 90
    [rotate]
    yaw_deg = [-90, 90]        # the long side's target direction
    min_turn_deg = 30          # at least this far from where it points now
    tolerance_deg = 10         # success: this close, as well as resting at its spot

A shape task can still be seen by camera: ``observation = "images"`` renders the random objects through the
scene's cameras instead of describing them, for vision policies. ``[cameras]`` then moves and turns each camera
a little every episode (``jitter_m``, ``jitter_deg``, both standard deviations), so a policy doesn't come to
depend on exactly where a real camera is mounted. ``[robot] rgb = [0.92, 0.92, 0.9]`` paints the arm's printed
parts (not its black motors) to match the real arm's filament, since cameras see the arm in every frame.

A ``[library]`` section draws the object from the object library (``assets/objects/catalog.toml``) instead:
a real scanned object every episode, picked by tag, that experts handle as a box of its measured size.
``{object}`` in the instruction is filled with its name::

    [library]
    tags = ["item"]            # any of these
    exclude = ["fragile"]      # none of these
    max_grip = 0.055           # only objects whose short side fits the jaws
    min_grasp_rate = 0.5       # only objects the survey's expert picked at least this often

A ``[scene]`` section makes a multi-object task instead: several library items and containers per episode,
and a kind of job to do with them (``objects.scene``: ``place_in``, ``tidy``, ``line_up``). Its instruction is
written per episode ("put the red mug in the blue bowl"), so ``instruction`` and ``[object]`` aren't needed::

    [scene]
    kind = "place_in"
    items = { tags = ["item"], count = [2, 4], min_grasp_rate = 0.75 }
    containers = { tags = ["container"], count = [1, 2] }
    x = [0.13, 0.30]
    y = [-0.14, 0.20]

``kind`` may also be a list (``["place_in", "tidy", "line_up"]``): each episode then draws one, so one dataset
holds several jobs, each told apart by its instruction.

``[render]`` picks what draws the simulated things in camera images. ``engine = "mujoco"`` (the default) is
MuJoCo's OpenGL renderer; ``engine = "rt"`` is the ray tracer (``raytrace``), lit by the room the splat shows
and casting shadows onto it, with ``spp`` light paths per pixel (16) and ``denoiser`` ``"optix"``, ``"oidn"``
or ``"none"``.

Footprint directions repeat every half turn, so a turn is never more than 90 degrees. With ``[shapes]`` the
object must have a direction: no upright cylinders, and ``min_aspect`` keeps boxes plainly longer than wide.

Everything random is drawn from one seeded generator, so an episode is reproducible from its seed."""

from __future__ import annotations

import dataclasses

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .shapes import ROTATE_STATE_NAMES, STATE_NAMES, Shape, ShapeRanges, random_shape
from .raytrace import RenderOptions, parse_options

if TYPE_CHECKING:
    from .objects.catalog import LibraryObject
    from .objects.scene import Layout, SceneSpec

EXPERTS = ("pick", "pick_place", "reorient", "scene")
SUCCESS_KINDS = ("lifted", "placed", "reoriented", "scene")


@dataclass(frozen=True)
class Rotate:
    """A reorient task's turn: the target direction's range, the least turn and the success tolerance (degrees)."""

    yaw_deg: tuple[float, float] = (-90.0, 90.0)
    min_turn_deg: float = 30.0
    tolerance_deg: float = 10.0
    #: Turn by exactly this much from wherever the object points instead (degrees, anticlockwise), so every
    #: episode is the same task: what a single demonstration can show.
    turn_deg: float | None = None

    def __post_init__(self):
        if not 0 <= self.min_turn_deg <= 90:
            raise ValueError("rotate.min_turn_deg must be between 0 and 90 (a footprint repeats every half turn)")
        if self.tolerance_deg <= 0:
            raise ValueError("rotate.tolerance_deg must be positive")


def half_turn(angle: float) -> float:
    """An angle in radians folded into [-pi/2, pi/2): footprint directions repeat every half turn."""
    return float((angle + np.pi / 2) % np.pi - np.pi / 2)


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
    #: Random objects instead of the scene's own, described by state rather than seen by camera.
    shapes: ShapeRanges | None = None
    #: pick_place: how far apart the object and its target are drawn, at least.
    min_separation: float = 0.0
    #: reorient: how the object is turned.
    rotate: Rotate | None = None
    #: ``"images"`` or ``"state"`` when the spec says so; otherwise shape tasks are ``"state"`` and others ``"images"``.
    observation_override: str | None = None
    #: Per-episode camera noise: position (metres) and angle (degrees) standard deviations.
    camera_jitter: tuple[float, float] = (0.0, 0.0)
    #: The colour the arm's printed parts are rendered in, to match the real arm; None keeps the model's own.
    robot_rgb: tuple[float, float, float] | None = None
    #: Library objects one is drawn from each episode (``[library]``); None uses the scene's own object.
    library: tuple[LibraryObject, ...] | None = None
    #: Multi-object tasks: what an episode gets and does (``[scene]``), and the catalog objects it draws from.
    scene: SceneSpec | None = None
    scene_items: tuple[LibraryObject, ...] = ()
    scene_containers: tuple[LibraryObject, ...] = ()
    #: The kinds a multi-kind scene task draws from per episode; empty for a single kind.
    scene_kinds: tuple[str, ...] = ()
    #: Which renderer draws the simulated things (``[render]``): MuJoCo's, or the ray tracer lit by the splat.
    render: RenderOptions = RenderOptions()
    #: ``[recovery] noise_rad``: how far (radians, standard deviation) the arm's joints are pushed off the
    #: expert's path while recording, so demonstrations show the way back. 0 records the clean path.
    recovery_noise: float = 0.0

    @property
    def observation(self) -> str:
        """What policies see: ``"images"`` from the scene's cameras, or ``"state"`` (the object's description)."""
        if self.observation_override is not None:
            return self.observation_override
        return "state" if self.shapes is not None else "images"

    @property
    def state_names(self) -> list[str]:
        """The names of a shape task's description: with the target direction for rotation tasks."""
        return ROTATE_STATE_NAMES if self.rotate is not None else STATE_NAMES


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
    shape: Shape | None = None
    #: reorient: the direction the object's long side should end up in, radians.
    target_yaw: float | None = None
    #: The library object used this episode, if the task draws them (``shape`` is then its box equivalent).
    library_object: LibraryObject | None = None
    #: Multi-object tasks: the episode's objects, where they start and where they should go.
    layout: Layout | None = None


def _pair(v, what: str) -> tuple[float, float]:
    if not (isinstance(v, list) and len(v) == 2):
        raise ValueError(f"{what} must be [min, max]")
    return float(v[0]), float(v[1])


def load(path: str | Path) -> Task:
    raw = tomllib.loads(Path(path).read_text())
    return parse(raw)


def parse(raw: dict) -> Task:
    if "scene" in raw:
        return _parse_scene(raw)
    obj = raw["object"]
    expert = raw.get("expert", "pick")
    if expert not in EXPERTS:
        raise ValueError(f"unknown expert {expert!r}; expected one of {EXPERTS}")
    success = raw.get("success", {}).get("kind", {"pick": "lifted", "pick_place": "placed", "reorient": "reoriented"}.get(expert, "lifted"))
    if success not in SUCCESS_KINDS:
        raise ValueError(f"unknown success kind {success!r}; expected one of {SUCCESS_KINDS}")
    targets = {k: Region(_pair(v["x"], f"targets.{k}.x"), _pair(v["y"], f"targets.{k}.y")) for k, v in raw.get("targets", {}).items()}
    if expert == "pick_place" and not targets:
        raise ValueError("a pick_place task needs at least one [targets.<name>] region")
    rotate = None
    if expert == "reorient":
        if "rotate" not in raw:
            raise ValueError("a reorient task needs a [rotate] section")
        r = raw["rotate"]
        rotate = Rotate(
            yaw_deg=_pair(r.get("yaw_deg", [-90, 90]), "rotate.yaw_deg"),
            min_turn_deg=float(r.get("min_turn_deg", 30)),
            tolerance_deg=float(r.get("tolerance_deg", 10)),
            turn_deg=float(r["turn_deg"]) if "turn_deg" in r else None,
        )
        if "success" not in raw:
            success = "reoriented"
    shape_ranges = _shapes(raw["shapes"]) if "shapes" in raw else None
    observation = raw.get("observation")
    if observation is not None and observation not in ("images", "state"):
        raise ValueError(f"observation must be \"images\" or \"state\"; got {observation!r}")
    library = _library(raw["library"]) if "library" in raw else None
    if library is not None and shape_ranges is not None:
        raise ValueError("a task draws its object from [shapes] or [library], not both")
    if observation == "state" and shape_ranges is None and library is None:
        raise ValueError("observation = \"state\" needs a [shapes] or [library] section to describe")
    cams = raw.get("cameras", {})
    jitter = (float(cams.get("jitter_m", 0.0)), float(cams.get("jitter_deg", 0.0)))
    if min(jitter) < 0:
        raise ValueError("cameras.jitter_m and jitter_deg must not be negative")
    robot_rgb = raw.get("robot", {}).get("rgb")
    if robot_rgb is not None:
        if not (isinstance(robot_rgb, list) and len(robot_rgb) == 3 and all(0 <= float(c) <= 1 for c in robot_rgb)):
            raise ValueError("robot.rgb must be three numbers from 0 to 1")
        robot_rgb = tuple(float(c) for c in robot_rgb)
    if rotate is not None and shape_ranges is not None and "cylinder" in shape_ranges.kinds:
        raise ValueError("a reorient task needs objects with a direction; an upright cylinder has none, so leave it out of shapes.kinds")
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
        shapes=shape_ranges,
        min_separation=float(raw.get("shapes", {}).get("min_separation", 0.0)),
        rotate=rotate,
        observation_override=observation,
        camera_jitter=jitter,
        robot_rgb=robot_rgb,
        library=library,
        render=parse_options(raw.get("render", {})),
        recovery_noise=float(raw.get("recovery", {}).get("noise_rad", 0.0)),
    )
    # Fail early on a template that needs a variable the task can't fill.
    sample(task, np.random.default_rng(0))
    return task


def _parse_scene(raw: dict) -> Task:
    from .objects import catalog
    from .objects.scene import KINDS, MAX_TALLNESS, Draw, SceneSpec

    sc = raw["scene"]
    raw_kind = sc.get("kind", "place_in")
    kinds = [raw_kind] if isinstance(raw_kind, str) else list(raw_kind)
    if not kinds:
        raise ValueError("scene.kind must name at least one kind")
    for kind in kinds:
        if kind not in KINDS:
            raise ValueError(f"unknown scene kind {kind!r}; expected one of {KINDS}")
    kind = kinds[0]
    cat = catalog.load(Path(sc["catalog"])) if "catalog" in sc else catalog.load()

    def draw(d: dict, what: str) -> Draw:
        lo, hi = (int(v) for v in d.get("count", [1, 1]))
        if not 0 <= lo <= hi:
            raise ValueError(f"scene.{what}.count must be [min, max] with 0 <= min <= max")
        return Draw(tuple(d.get("tags", [what[:-1]])), tuple(d.get("exclude", [])), (lo, hi))

    items = draw(sc.get("items", {}), "items")
    needs_container = any(k in ("place_in", "tidy") for k in kinds)
    containers = draw(sc["containers"], "containers") if "containers" in sc else None
    if needs_container and (containers is None or containers.count[0] < 1):
        raise ValueError(f"a {kind} scene needs [scene] containers with count of at least 1")
    max_grip = float(sc.get("items", {}).get("max_grip", 0.055))
    min_rate = float(sc.get("items", {}).get("min_grasp_rate", 0.0))
    pool_items = tuple(
        o
        for o in cat.select(items.tags, items.exclude)
        if not o.container
        and o.size[1] <= max_grip
        and o.size[2] <= MAX_TALLNESS * o.size[1]
        and (o.grasp_rate or 0.0) >= min_rate
    )
    pool_conts = tuple(o for o in cat.select(containers.tags, containers.exclude) if o.container) if containers else ()
    if not pool_items or (containers and not pool_conts):
        raise ValueError("no catalogued objects match [scene]; loosen its tags, max_grip or min_grasp_rate")
    spec = SceneSpec(
        kind=kind,
        items=items,
        containers=containers,
        x=_pair(sc.get("x", [0.12, 0.33]), "scene.x"),
        y=_pair(sc.get("y", [-0.12, 0.24]), "scene.y"),
        min_gap=float(sc.get("min_gap", 0.02)),
    )
    cams = raw.get("cameras", {})
    robot_rgb = raw.get("robot", {}).get("rgb")
    task = Task(
        name=raw["name"],
        instruction=raw.get("instruction", ""),
        expert="scene",
        fps=int(raw.get("fps", 30)),
        max_seconds=float(raw.get("max_seconds", 30)),
        object="",
        region=Region(spec.x, spec.y),
        yaw_deg=(0.0, 0.0),
        colors={},
        targets={},
        success="scene",
        camera_jitter=(float(cams.get("jitter_m", 0.0)), float(cams.get("jitter_deg", 0.0))),
        robot_rgb=None if robot_rgb is None else tuple(float(c) for c in robot_rgb),
        scene=spec,
        scene_items=pool_items,
        scene_containers=pool_conts,
        scene_kinds=tuple(kinds) if len(kinds) > 1 else (),
        render=parse_options(raw.get("render", {})),
    )
    sample(task, np.random.default_rng(0))
    return task


def _library(raw: dict) -> tuple:
    from .objects import catalog

    cat = catalog.load(Path(raw["catalog"])) if "catalog" in raw else catalog.load()
    max_grip = float(raw.get("max_grip", 0.055))
    min_rate = float(raw.get("min_grasp_rate", 0.0))
    chosen = [
        o
        for o in cat.select(raw.get("tags", ["item"]), raw.get("exclude", []))
        if o.size[1] <= max_grip and (o.grasp_rate or 0.0) >= min_rate
    ]
    if not chosen:
        raise ValueError("no catalogued object matches [library]; loosen its tags, max_grip or min_grasp_rate")
    return tuple(chosen)


def _shapes(raw: dict) -> ShapeRanges:
    fields = {k: _pair(v, f"shapes.{k}") for k, v in raw.items() if k in ("length", "width", "height", "mass_kg", "friction")}
    if "kinds" in raw:
        fields["kinds"] = tuple(raw["kinds"])
    for name in ("max_grip", "min_aspect"):
        if name in raw:
            fields[name] = float(raw[name])
    return ShapeRanges(**fields)


def sample(task: Task, rng: np.random.Generator) -> Episode:
    """Draws one episode's object pose, colour, target and instruction."""
    if task.scene is not None:
        from .objects import scene

        spec = task.scene
        if task.scene_kinds:
            # Only multi-kind tasks draw this, so single-kind tasks' seeds give the episodes they always did.
            spec = dataclasses.replace(spec, kind=str(rng.choice(task.scene_kinds)))
        layout = scene.sample(spec, list(task.scene_items), list(task.scene_containers), rng)
        return Episode(instruction=layout.instruction, object_xy=np.zeros(2), object_yaw=0.0, color=None, layout=layout)
    color_name, color = None, None
    if task.colors:
        color_name = str(rng.choice(sorted(task.colors)))
        color = task.colors[color_name]
    target_name, target, target_xy = None, None, None
    if task.targets:
        target_name = str(rng.choice(sorted(task.targets)))
        target = task.targets[target_name]
        target_xy = target.sample(rng)
    object_xy = task.region.sample(rng)
    object_yaw = float(np.radians(rng.uniform(*task.yaw_deg)))
    # Draws only shape tasks make come last, so other tasks' seeds give the episodes they always did.
    shape = None
    if task.shapes is not None:
        shape = random_shape(task.shapes, rng)
        if target is not None:
            for _ in range(100):
                if np.linalg.norm(target_xy - object_xy) >= task.min_separation:
                    break
                target_xy = target.sample(rng)
            else:
                raise ValueError("the target region never lies far enough from the object; lower min_separation")
    target_yaw = None
    if task.rotate is not None:
        if target_xy is None:
            target_xy = object_xy.copy()  # Turned where it lies.
        lo, hi = np.radians(task.rotate.yaw_deg)
        for _ in range(100 if task.rotate.turn_deg is None else 0):
            target_yaw = half_turn(rng.uniform(lo, hi))
            if abs(half_turn(target_yaw - object_yaw)) >= np.radians(task.rotate.min_turn_deg) - 1e-9:
                break
        else:
            if task.rotate.turn_deg is None:
                raise ValueError("rotate.yaw_deg never lies min_turn_deg from the object's direction; widen it")
            target_yaw = half_turn(object_yaw + np.radians(task.rotate.turn_deg))
    library_object = None
    if task.library is not None:
        library_object = task.library[int(rng.integers(len(task.library)))]
        length, width, height = library_object.size
        shape = Shape("box", length, width, height, library_object.mass_kg, library_object.friction, (1.0, 1.0, 1.0, 1.0))
    words = {"color": color_name, "target": target_name, "object": library_object.name if library_object else task.object}
    if target_yaw is not None:
        words["angle"] = round(np.degrees(target_yaw))
    try:
        instruction = task.instruction.format(**{k: v for k, v in words.items() if v is not None})
    except KeyError as e:
        raise ValueError(f"instruction uses {{{e.args[0]}}}, which this task doesn't define") from None
    return Episode(
        instruction=instruction,
        object_xy=object_xy,
        object_yaw=object_yaw,
        color=color,
        target_name=target_name,
        target=target,
        target_xy=target_xy,
        shape=shape,
        target_yaw=target_yaw,
        library_object=library_object,
    )
