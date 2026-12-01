"""The scripted experts run in physics alone (no rendering), on the SO-101 with a cube on a table."""

import pytest

from s2t_worker import tasks
from s2t_worker.bundle import Bundle
from s2t_worker.generate import Generator


def task(expert, **success):
    raw = {
        "name": expert,
        "instruction": "move the cube",
        "expert": expert,
        "object": {"name": "cube", "x": [0.16, 0.30], "y": [-0.12, 0.12], "yaw_deg": [-45, 45]},
        "success": success,
    }
    if expert == "pick_place":
        raw["object"]["y"] = [-0.05, 0.05]
        raw["targets"] = {"left": {"x": [0.18, 0.26], "y": [0.14, 0.2]}, "right": {"x": [0.18, 0.26], "y": [-0.2, -0.14]}}
    return tasks.parse(raw)


@pytest.mark.parametrize("expert", ["pick", "pick_place"])
def test_the_expert_succeeds_across_randomised_episodes(scene, expert):
    gen = Generator(Bundle(scene, None, [], None), task(expert), render=False)
    results = [gen.run(seed) for seed in range(6)]
    assert all(r.success for r in results), [r.seed for r in results if not r.success]


def test_a_cube_left_alone_fails_the_lift_check(scene):
    gen = Generator(Bundle(scene, None, [], None), task("pick"), render=False)
    gen.expert.act = lambda t, dt: gen.ready.tolist() + [1.4]  # hold still with the jaws open
    assert not gen.run(0).success


def test_a_scene_without_the_object_is_refused(scene):
    raw = {"name": "x", "instruction": "x", "object": {"name": "mug", "x": [0.2, 0.3], "y": [0, 0.1]}}
    with pytest.raises(ValueError, match="no dynamic object called 'mug'"):
        Generator(Bundle(scene, None, [], None), tasks.parse(raw), render=False)
