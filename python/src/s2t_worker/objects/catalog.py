"""The curated object library, ``assets/objects/catalog.toml``: the models tasks may use, each with a name for
instructions, tags tasks select by, and what the survey measured. Every object is used in its **canonical
frame** (see ``survey``): centred on its footprint at half height, x along its long side. In that frame an
object is, to the experts, a box of its ``size``, so the pick-and-place code written for primitives applies.

``apply`` puts a library object into a scene spec as the body a task moves, replacing whatever that body was."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from . import LIBRARY
from .survey import COLLISION_GROUP, model_spec


@dataclass(frozen=True)
class LibraryObject:
    """One catalogued object."""

    id: str
    #: The model's MJCF, resolved against the library folder.
    model: Path
    #: What instructions call it ("red mug").
    name: str
    tags: tuple[str, ...]
    #: Footprint long and short sides and height, metres, in its rest pose.
    size: tuple[float, float, float]
    mass_kg: float
    #: The collision pieces' density that gives ``mass_kg`` (kg/m³).
    density: float
    inner_pos: tuple[float, float, float]
    inner_quat: tuple[float, float, float, float]
    friction: float = 0.9
    #: Containers: the interior in the canonical frame (``centre``, ``half`` sizes, ``floor`` and ``rim``
    #: heights above the desk).
    interior: dict | None = None
    #: The fraction of survey trials the top-down expert picked it in (items only).
    grasp_rate: float | None = None

    @property
    def container(self) -> bool:
        return self.interior is not None

    def has(self, tags) -> bool:
        """Whether it carries any of ``tags``, or is named by one (its id), so a task can pick exact objects."""
        return bool(set(tags) & {*self.tags, self.id})


@dataclass
class Catalog:
    """The catalogued objects by id."""

    objects: dict[str, LibraryObject] = field(default_factory=dict)

    def select(self, tags, exclude=()) -> list[LibraryObject]:
        """The objects with any of ``tags`` and none of ``exclude``, in id order."""
        return [o for _, o in sorted(self.objects.items()) if o.has(tags) and not o.has(exclude)]


def parse(raw: dict, library: Path = LIBRARY) -> Catalog:
    """Builds a catalog from parsed TOML (``[[object]]`` tables)."""
    objects = {}
    for row in raw.get("object", []):
        try:
            obj = LibraryObject(
                id=row["id"],
                model=library / row["model"],
                name=row["name"],
                tags=tuple(row["tags"]),
                size=tuple(row["size"]),
                mass_kg=float(row["mass_kg"]),
                density=float(row["density"]),
                inner_pos=tuple(row["inner_pos"]),
                inner_quat=tuple(row["inner_quat"]),
                friction=float(row.get("friction", 0.9)),
                interior=row.get("interior"),
                grasp_rate=row.get("grasp_rate"),
            )
        except KeyError as e:
            raise ValueError(f"catalog object {row.get('id', '?')!r} lacks {e.args[0]!r}") from None
        if obj.id in objects:
            raise ValueError(f"catalog lists {obj.id!r} twice")
        if len(obj.size) != 3 or min(obj.size) <= 0 or obj.size[0] < obj.size[1]:
            raise ValueError(f"{obj.id}: size must be [long, short, height], all positive, long >= short")
        if not obj.tags:
            raise ValueError(f"{obj.id}: needs at least one tag")
        objects[obj.id] = obj
    return Catalog(objects)


def load(path: Path = LIBRARY / "catalog.toml", library: Path = LIBRARY) -> Catalog:
    """Reads the catalog file."""
    return parse(tomllib.loads(Path(path).read_text()), library)


def prefix(body: str) -> str:
    """The name prefix of everything ``apply`` adds for ``body``, so the next call can take it out again."""
    return f"lib_{body}_"


def apply(spec: mujoco.MjSpec, body: str, obj: LibraryObject, friction: float | None = None) -> None:
    """Makes the scene's free ``body`` into ``obj``: removes its own geoms (and any library object put there
    before, with its assets) and attaches the model in its canonical frame, weighing ``obj.mass_kg``.
    Compile the spec afterwards."""
    b = spec.body(body)
    if b is None:
        raise ValueError(f"the scene has no object called {body!r}")
    tag = prefix(body)
    for g in list(b.geoms):
        spec.delete(g)
    for child in list(b.bodies):
        spec.delete(child)
    for fr in list(b.frames):
        spec.delete(fr)
    for assets in (spec.meshes, spec.textures, spec.materials):
        for a in list(assets):
            if a.name.startswith(tag):
                spec.delete(a)
    model = model_spec(obj.model).body("model")
    mu = obj.friction if friction is None else friction
    for g in model.geoms:
        if g.group == COLLISION_GROUP:
            g.density = obj.density
            # Sliding friction only (condim 3, the default). The primitives add torsional and rolling friction
            # (condim 6), but on mesh pieces that made the pick expert fail every time on a block it always picks
            # with condim 3 (tests/test_objects.py).
            g.friction = [mu, 0.005, 0.0001]
    b.add_frame(pos=list(obj.inner_pos), quat=list(obj.inner_quat)).attach_body(model, tag, "")


def object_geoms(m: mujoco.MjModel, body: int) -> np.ndarray:
    """The geoms of ``body`` and the library model attached under it."""
    inside = [body] + [b for b in range(m.nbody) if m.body_parentid[b] == body]
    return np.flatnonzero(np.isin(m.geom_bodyid, inside))
