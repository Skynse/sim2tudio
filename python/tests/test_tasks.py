from pathlib import Path

import numpy as np
import pytest

from s2t_worker import tasks

TASKS = Path(__file__).resolve().parents[2] / "tasks"


def minimal(**over):
    raw = {"name": "t", "instruction": "pick up the {color} cube", "object": {"name": "cube", "x": [0.2, 0.3], "y": [-0.1, 0.1], "colors": {"red": [1, 0, 0]}}}
    raw.update(over)
    return raw


@pytest.mark.parametrize("path", sorted(TASKS.glob("*.toml")), ids=lambda p: p.stem)
def test_the_example_tasks_load(path):
    task = tasks.load(path)
    assert "{" not in tasks.sample(task, np.random.default_rng(1)).instruction


def test_an_episode_is_reproducible_from_its_seed():
    task = tasks.load(TASKS / "place_cube.toml")
    a, b = (tasks.sample(task, np.random.default_rng(7)) for _ in range(2))
    assert a.instruction == b.instruction and np.array_equal(a.object_xy, b.object_xy) and np.array_equal(a.target_xy, b.target_xy)
    assert task.region.contains(a.object_xy) and a.target.contains(a.target_xy)


def test_mistakes_are_caught_when_the_task_loads():
    with pytest.raises(ValueError, match="unknown expert"):
        tasks.parse(minimal(expert="juggle"))
    with pytest.raises(ValueError, match="needs at least one"):
        tasks.parse(minimal(expert="pick_place"))
    with pytest.raises(ValueError, match=r"\{target\}"):
        tasks.parse(minimal(instruction="put it on the {target}"))
    with pytest.raises(ValueError, match=r"object.x"):
        tasks.parse(minimal(object={"name": "cube", "x": [0.2], "y": [0, 1]}))
