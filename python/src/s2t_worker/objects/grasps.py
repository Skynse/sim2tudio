"""Grasp trials: whether the expert actually handles a library object, on the real scene with the arm: picks it,
carries it, sets it down at a spot and lets go of it. Each object is treated as a box of its surveyed size (its
canonical frame). The rate goes into the catalog, and tasks can require a minimum
(``[library] min_grasp_rate``), so experts only meet objects they can handle and every recorded episode is a
clean demonstration."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import mujoco

from ..bundle import Bundle
from .catalog import LibraryObject
from .survey import model_spec


def density_for(model_xml: Path, mass_kg: float) -> float:
    """The collision density (kg/m³) that makes the model weigh ``mass_kg``."""
    scene = mujoco.MjSpec()
    b = scene.worldbody.add_body(name="obj")
    b.add_freejoint()
    b.add_frame().attach_body(model_spec(model_xml).body("model"), "o_", "")
    m = scene.compile()
    volume = m.body_subtreemass[m.body("obj").id] / 1000.0  # MuJoCo's default density is water's.
    return float(mass_kg / max(volume, 1e-9))


def from_survey(row: dict, model: Path, name: str | None = None, tags=("item",)) -> LibraryObject:
    """A catalog entry for a surveyed model, before it's been named and tagged by hand."""
    return LibraryObject(
        id=row["id"],
        model=model,
        name=name or row["id"].replace("_", " ").lower(),
        tags=tuple(tags),
        size=tuple(row["size"]),
        mass_kg=row["mass_kg"],
        density=round(density_for(model, row["mass_kg"]), 2),
        inner_pos=tuple(row["inner_pos"]),
        inner_quat=tuple(row["inner_quat"]),
        interior=row.get("interior"),
    )


#: The trial: move the object alone to a spot at the front of the desk. A scene task, so success means it was
#: picked, carried, set down and let go of, resting at the spot. (Lifting alone isn't enough: a short object
#: can wedge in the jaws and lift fine, then never come out.)
TRIAL = {
    "name": "trial",
    "fps": 30,
    "max_seconds": 20,
    "scene": {
        "kind": "line_up",
        "items": {"tags": ["item"], "count": [1, 1], "min_grasp_rate": 0.0, "max_grip": 1.0},
        # Out to the desk's far edge (x = 0.375): behind line_up's line there must be room to start a long item.
        "x": [0.12, 0.37],
        "y": [-0.12, 0.24],
    },
}


def trial_rate(bundle: Bundle, obj: LibraryObject, trials: int = 4, first_seed: int = 0) -> float:
    """The fraction of ``trials`` episodes (random start pose) in which the expert moves ``obj`` to a spot and
    leaves it resting there."""
    from .. import tasks
    from ..generate import Generator

    task = dataclasses.replace(tasks.parse(TRIAL), scene_items=(obj,))
    gen = Generator(bundle, task, render=False)
    wins = sum(gen.run(first_seed + i).success for i in range(trials))
    return wins / trials


def _trial_row(bundle: Bundle, obj: LibraryObject, trials: int) -> dict:
    try:
        return {"id": obj.id, "grasp_rate": trial_rate(bundle, obj, trials)}
    except Exception as e:  # One bad model (or one too big to lay out) shouldn't stop the rest.
        return {"id": obj.id, "grasp_rate": 0.0, "error": str(e)}


def trial_all(bundle: Bundle, objects: list[LibraryObject], out: Path, trials: int = 4, processes: int | None = None) -> None:
    """Runs ``trial_rate`` for every object, one object per CPU process, into ``out`` (JSON lines, in the order
    they finish; resumable: done ids are skipped)."""
    from ..parallel import map_unordered

    done = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text().splitlines()}
    todo = [(bundle, obj, trials) for obj in objects if obj.id not in done]
    with out.open("a") as f:
        for row in map_unordered(_trial_row, todo, processes):
            f.write(json.dumps(row) + "\n")
            f.flush()
