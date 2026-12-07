"""Multi-object scenes for library tasks: which catalogued objects an episode gets, where they lie, what the
arm should do with them, and how to tell it's done.

A task's ``[scene]`` section says what may appear::

    [scene]
    kind = "place_in"          # place_in, tidy, line_up
    items = { tags = ["item"], count = [2, 4] }
    containers = { tags = ["container"], count = [1, 2] }
    x = [0.12, 0.33]           # the area objects' footprints stay inside, robot frame (metres)
    y = [-0.12, 0.24]
    min_gap = 0.02             # free space kept between footprints

Kinds:
- ``place_in``: one item goes into one container ("put the {item} in the {container}"); the rest are clutter.
- ``tidy``: every item goes into the one container ("put everything in the {container}").
- ``line_up``: every item goes to a spot on a line across the front of the workspace ("line up the objects").

Each episode's objects become free bodies named ``obj0``, ``obj1``, … (``build``), replacing the scene's own
dynamic object. Goals are written in the frame of what they refer to (a container's canonical frame, or the
robot's), so they stay right after the objects settle."""

from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .catalog import LibraryObject, apply, prefix

KINDS = ("place_in", "tidy", "line_up")
#: Free space kept between an item and a container's inner wall, metres.
WALL_GAP = 0.006
#: How close an item's centre must end to its goal to count (line_up), metres.
GOAL_TOLERANCE = 0.03


@dataclass(frozen=True)
class Draw:
    """How many objects of which kind an episode gets."""

    tags: tuple[str, ...]
    exclude: tuple[str, ...] = ()
    count: tuple[int, int] = (1, 1)


@dataclass(frozen=True)
class SceneSpec:
    """A task's ``[scene]`` section."""

    kind: str
    items: Draw
    containers: Draw | None
    x: tuple[float, float]
    y: tuple[float, float]
    min_gap: float = 0.02


@dataclass(frozen=True)
class Placed:
    """One object in an episode: its body name, what it is, and where it starts (robot frame)."""

    body: str
    obj: LibraryObject
    role: str  # "item" or "container"
    xy: tuple[float, float]
    yaw: float


@dataclass(frozen=True)
class Goal:
    """Where one item should end up: at ``offset`` in ``frame``'s canonical frame (a container body), or in
    the robot's frame when ``frame`` is None. ``yaw`` is the item's long-side direction in that frame, if it
    must be turned to fit."""

    item: str
    frame: str | None
    offset: tuple[float, float]
    yaw: float | None = None


@dataclass(frozen=True)
class Layout:
    placed: tuple[Placed, ...]
    goals: tuple[Goal, ...]
    instruction: str
    #: The job: ``place_in``, ``tidy`` or ``line_up``.
    kind: str = "place_in"

    def find(self, body: str) -> Placed:
        return next(p for p in self.placed if p.body == body)


def radius(obj: LibraryObject) -> float:
    """Half the footprint's diagonal: a disc no turn of the object leaves."""
    return float(np.hypot(obj.size[0], obj.size[1]) / 2)


#: Items taller than this many times their short side tip over when set down (on the desk or in a container),
#: so scene tasks leave them out.
MAX_TALLNESS = 2.0
#: Items taller than this many times their short side count as tall: a container must be at least
#: ``MIN_DEPTH_SHARE`` of their height deep and leave ``TALL_GAP`` more room around them.
TALL = 1.5
MIN_DEPTH_SHARE = 0.35
TALL_GAP = 0.015


def fits(item: LibraryObject, container: LibraryObject) -> float | None:
    """The yaw (in the container's frame) that fits the item's footprint inside the container's opening, or
    None if no axis-aligned turn does, or the item is too tall and thin to stay standing in it."""
    if item.size[2] > MAX_TALLNESS * item.size[1]:
        return None
    gap = WALL_GAP
    if item.size[2] > TALL * item.size[1]:
        # A tall item tips over in a shallow dish, and swings as it's carried, so it needs depth around it and
        # room to spare in the opening.
        if container.interior["rim"] - container.interior["floor"] < MIN_DEPTH_SHARE * item.size[2]:
            return None
        gap += TALL_GAP
    hx, hy = (h - gap for h in container.interior["half"])
    long, short = item.size[0] / 2, item.size[1] / 2
    if long <= hx and short <= hy:
        return 0.0
    if long <= hy and short <= hx:
        return float(np.pi / 2)
    return None


class LayoutError(ValueError):
    """An episode's objects couldn't be placed: that seed is skipped, and if every seed is, the area is too small."""


def _place(objs: list[LibraryObject], spec: SceneSpec, rng: np.random.Generator, tries: int = 200) -> list[tuple] | None:
    """Non-overlapping centres and yaws for ``objs`` (biggest first) in the scene's area, or None."""
    out: list[tuple] = []
    for obj in objs:
        r = radius(obj)
        if spec.x[1] - spec.x[0] < 2 * r or spec.y[1] - spec.y[0] < 2 * r:
            return None
        for _ in range(tries):
            # The whole footprint stays inside the area (off a desk's edge, an object falls).
            xy = np.array([rng.uniform(spec.x[0] + r, spec.x[1] - r), rng.uniform(spec.y[0] + r, spec.y[1] - r)])
            if all(np.linalg.norm(xy - p) >= r + q + spec.min_gap for p, q, _ in out):
                out.append((xy, r, float(rng.uniform(-np.pi, np.pi))))
                break
        else:
            return None
    return out


def sample(spec: SceneSpec, items: list[LibraryObject], containers: list[LibraryObject], rng: np.random.Generator, attempts: int = 50) -> Layout:
    """Draws one episode's objects, their starting poses and their goals."""
    # Containers too big to lie in the area at all would only waste attempts.
    room = min(spec.x[1] - spec.x[0], spec.y[1] - spec.y[0]) / 2
    containers = [c for c in containers if radius(c) <= room]
    for _ in range(attempts):
        layout = _try(spec, items, containers, rng)
        if layout is not None:
            return layout
    raise LayoutError("couldn't lay out a scene: widen the scene's x/y, or draw fewer or smaller objects")


def _distinct(pool: list[LibraryObject], n: int, rng: np.random.Generator, taken: set[str]) -> list[LibraryObject] | None:
    """``n`` objects with names not already ``taken`` (instructions must say which one), or None."""
    order = rng.permutation(len(pool))
    out = []
    for i in order:
        o = pool[int(i)]
        if o.name not in taken:
            out.append(o)
            taken.add(o.name)
            if len(out) == n:
                return out
    return None


def _try(spec: SceneSpec, items: list[LibraryObject], containers: list[LibraryObject], rng: np.random.Generator) -> Layout | None:
    n_items = int(rng.integers(spec.items.count[0], spec.items.count[1] + 1))
    # Lining up uses no containers, even in a task whose other kinds do (they'd only crowd the area).
    uses_containers = spec.containers is not None and spec.kind != "line_up"
    n_cont = int(rng.integers(spec.containers.count[0], spec.containers.count[1] + 1)) if uses_containers else 0
    taken: set[str] = set()
    if spec.kind == "place_in":
        # The item to move first, from all that fit some container, then a container it fits: drawing the
        # container first would make the few items that small containers take come up in most episodes.
        movable = [it for it in items if any(fits(it, c) is not None for c in containers)]
        first = _distinct(movable, 1, rng, taken)
        if first is None:
            return None
        target = _distinct([c for c in containers if fits(first[0], c) is not None], 1, rng, taken)
        others = _distinct(containers, n_cont - 1, rng, taken) if n_cont > 1 else []
        rest = _distinct(items, n_items - 1, rng, taken) if n_items > 1 else []
        if target is None or others is None or rest is None:
            return None
        conts, its = target + others, first + rest
    elif spec.kind == "tidy":
        # The container, then items one at a time that still fit beside the others in it: random handfuls
        # seldom fit one container together.
        conts = _distinct(containers, 1, rng, taken)
        if conts is None:
            return None
        its = []
        for i in rng.permutation(len(items)):
            it = items[int(i)]
            if it.name in taken or fits(it, conts[0]) is None or _slots(its + [it], conts[0]) is None:
                continue
            its.append(it)
            taken.add(it.name)
            if len(its) == n_items:
                break
        if len(its) < spec.items.count[0]:
            return None
    else:
        conts = _distinct(containers, n_cont, rng, taken) if n_cont else []
        its = _distinct(items, n_items, rng, taken)
        if conts is None or its is None:
            return None
    goals: list[tuple[int, str | None, tuple, float | None]] = []
    if spec.kind == "place_in":
        target = 0
        yaw = fits(its[0], conts[target])
        c = conts[target].interior["centre"]
        goals.append((0, f"c{target}", (c[0], c[1]), yaw))
        instruction = f"put the {its[0].name} in the {conts[target].name}"
    elif spec.kind == "tidy":
        slots = _slots(its, conts[0])
        if slots is None:
            return None
        goals += [(i, "c0", xy, yaw) for i, (xy, yaw) in enumerate(slots)]
        instruction = f"put everything in the {conts[0].name}"
    elif spec.kind == "line_up":
        # Spots across the front of the area, spaced by footprint, ordered left to right. Each item lies with
        # its long side along the line, so the jaws (which open across the short side) open across the line,
        # not into the neighbours.
        widths = [it.size[0] + 0.03 for it in its]
        span = sum(widths)
        if span > spec.y[1] - spec.y[0]:
            return None
        y = (spec.y[0] + spec.y[1]) / 2 - span / 2
        x = spec.x[0] + LINE_SETBACK
        for i, w in enumerate(widths):
            goals.append((i, None, (x, y + w / 2), float(np.pi / 2)))
            y += w
        instruction = "line up the objects"
    else:
        raise ValueError(f"unknown scene kind {spec.kind!r}")
    # Containers first (biggest), then items; line_up keeps its goal strip clear of starting items.
    objs = conts + its
    keep_clear = spec.kind == "line_up"
    poses = _place(objs, spec if not keep_clear else _behind(spec), rng)
    if poses is None:
        return None
    placed = tuple(
        Placed(f"c{i}" if i < len(conts) else f"i{i - len(conts)}", o, "container" if i < len(conts) else "item", tuple(map(float, p[0])), p[2])
        for i, (o, p) in enumerate(zip(objs, poses))
    )
    goals_out = tuple(Goal(f"i{i}", frame, tuple(map(float, xy)), yaw) for i, frame, xy, yaw in goals)
    return Layout(placed, goals_out, instruction, spec.kind)


#: How far behind the area's front edge line_up's line runs: right at the front, nearest the base, the arm
#: can't reach down to the desk and drags things instead of setting them down.
LINE_SETBACK = 0.06


def _behind(spec: SceneSpec) -> SceneSpec:
    """The area minus a strip along its front, where line_up's goals are."""
    from dataclasses import replace

    return replace(spec, x=(spec.x[0] + LINE_SETBACK + 0.05, spec.x[1]))


def _slots(items: list[LibraryObject], container: LibraryObject) -> list | None:
    """Spots for ``items`` side by side along the container's opening (its x), each turned to fit, or None."""
    hx, hy = (h - WALL_GAP for h in container.interior["half"])
    cx, cy = container.interior["centre"]
    out, x = [], -hx
    for it in items:
        if it.size[2] > MAX_TALLNESS * it.size[1]:
            return None
        # Across the row: whichever side is shorter goes along x, as long as the other fits across.
        options = [(it.size[1], it.size[0], np.pi / 2), (it.size[0], it.size[1], 0.0)]
        for along, across, yaw in sorted(options):
            if across / 2 <= hy and x + along <= hx:
                out.append(((cx + x + along / 2, cy), yaw))
                x += along + 0.005
                break
        else:
            return None
    # Centre the row in the opening.
    shift = (hx - x + 0.005) / 2
    return [((px + shift, py), yaw) for (px, py), yaw in out]


def build(spec: mujoco.MjSpec, layout: Layout, remove: tuple[str, ...] = ()) -> None:
    """Puts ``layout``'s objects into ``spec`` as free bodies, taking out the previous episode's (and the
    scene bodies named in ``remove``). Compile the spec afterwards."""
    for name in remove:
        b = spec.body(name)
        if b is not None:
            spec.delete(b)
    for b in list(spec.worldbody.bodies):
        if b.name.startswith(("c", "i")) and b.name[1:].isdigit():
            tag = prefix(b.name)
            spec.delete(b)
            for assets in (spec.meshes, spec.textures, spec.materials):
                for a in list(assets):
                    if a.name.startswith(tag):
                        spec.delete(a)
    for p in layout.placed:
        z = p.obj.size[2] / 2 + 0.001
        body = spec.worldbody.add_body(name=p.body, pos=[p.xy[0], p.xy[1], z], quat=[np.cos(p.yaw / 2), 0, 0, np.sin(p.yaw / 2)])
        body.add_freejoint()
        apply(spec, p.body, p.obj)


def frame_pose(data: mujoco.MjData, model: mujoco.MjModel, body: str) -> tuple[np.ndarray, float]:
    """A body's centre and yaw (its long side's direction) as it lies now."""
    i = model.body(body).id
    x = data.xmat[i].reshape(3, 3)[:, 0]
    return data.xpos[i].copy(), float(np.arctan2(x[1], x[0]))


def goal_world(goal: Goal, model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, float | None]:
    """A goal's spot (x, y) in the robot frame now, and the item's yaw there (None: any)."""
    if goal.frame is None:
        return np.array(goal.offset), goal.yaw
    centre, yaw = frame_pose(data, model, goal.frame)
    c, s = np.cos(yaw), np.sin(yaw)
    off = np.array([c * goal.offset[0] - s * goal.offset[1], s * goal.offset[0] + c * goal.offset[1]])
    return centre[:2] + off, None if goal.yaw is None else yaw + goal.yaw


def inside(item: LibraryObject, item_pos: np.ndarray, container: LibraryObject, cont_pos: np.ndarray, cont_yaw: float, margin: float = 0.005) -> bool:
    """Whether an item's centre lies over a container's opening and its bottom above the container's floor
    (it's in, not beside it on the desk)."""
    c, s = np.cos(cont_yaw), np.sin(cont_yaw)
    d = item_pos[:2] - cont_pos[:2]
    local = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]]) - container.interior["centre"]
    half = np.array(container.interior["half"]) + margin
    bottom = item_pos[2] - item.size[2] / 2
    floor = cont_pos[2] - container.size[2] / 2 + container.interior["floor"]
    return bool(np.all(np.abs(local) <= half) and bottom >= floor - 0.01)
