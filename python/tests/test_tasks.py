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


def test_a_shape_task_draws_a_new_object_and_a_distant_target_each_episode():
    task = tasks.load(TASKS / "pick_place_shapes.toml")
    assert task.observation == "state" and task.shapes.max_grip == 0.06
    episodes = [tasks.sample(task, np.random.default_rng(seed)) for seed in range(200)]
    assert len({e.shape for e in episodes}) == 200
    assert all(np.linalg.norm(e.target_xy - e.object_xy) >= task.min_separation for e in episodes)
    again = tasks.sample(task, np.random.default_rng(7))
    assert again.shape == episodes[7].shape and np.allclose(again.target_xy, episodes[7].target_xy)


def test_tasks_without_shapes_still_see_images_and_draw_as_before():
    task = tasks.load(TASKS / "place_cube.toml")
    assert task.observation == "images" and task.shapes is None
    assert tasks.sample(task, np.random.default_rng(3)).shape is None


def rotate_task(**rotate):
    return tasks.parse(
        {
            "name": "turn",
            "instruction": "turn the object to {angle} degrees",
            "expert": "reorient",
            "object": {"name": "cube", "x": [0.18, 0.26], "y": [-0.06, 0.12], "yaw_deg": [-90, 90]},
            "shapes": {"kinds": ["box", "lying_cylinder"], "min_aspect": 1.6},
            "rotate": {"yaw_deg": [-90, 90], "min_turn_deg": 30, **rotate},
        }
    )


def turn(a: float, b: float) -> float:
    """The smallest turn between two footprint directions, which repeat every half turn, in degrees."""
    d = (np.degrees(b - a) + 90) % 180 - 90
    return abs(d)


def test_a_rotation_task_turns_the_object_in_place_by_at_least_its_minimum():
    task = rotate_task()
    assert task.observation == "state" and task.rotate.tolerance_deg == 10
    for seed in range(200):
        e = tasks.sample(task, np.random.default_rng(seed))
        assert np.allclose(e.target_xy, e.object_xy)  # no [targets]: turned where it lies
        assert turn(e.object_yaw, e.target_yaw) >= 30 - 1e-9
        assert e.shape.length >= 1.6 * e.shape.width
        angle = round((np.degrees(e.target_yaw) + 90) % 180 - 90)
        assert e.instruction == f"turn the object to {angle} degrees"


def test_a_rotation_task_needs_an_object_with_a_direction():
    with pytest.raises(ValueError, match="direction"):
        tasks.parse(
            {
                "name": "turn",
                "instruction": "turn it",
                "expert": "reorient",
                "object": {"name": "cube", "x": [0.2, 0.3], "y": [0, 0.1]},
                "shapes": {"kinds": ["cylinder", "box"]},
                "rotate": {"yaw_deg": [-90, 90]},
            }
        )
    with pytest.raises(ValueError, match=r"\[rotate\]"):
        tasks.parse(minimal(expert="reorient"))


def test_tasks_without_rotate_draw_the_same_episodes_as_before():
    task = tasks.load(TASKS / "pick_place_shapes.toml")
    e = tasks.sample(task, np.random.default_rng(7))
    assert e.target_yaw is None
    assert task.state_names == __import__("s2t_worker.shapes", fromlist=["x"]).STATE_NAMES


def test_a_shape_task_can_ask_for_camera_images_with_jittered_cameras():
    raw = tomllib_load(TASKS / "rotate_shapes.toml")
    raw["observation"] = "images"
    raw["cameras"] = {"jitter_m": 0.01, "jitter_deg": 2.0}
    task = tasks.parse(raw)
    assert task.observation == "images" and task.camera_jitter == (0.01, 2.0)
    assert tasks.parse(tomllib_load(TASKS / "rotate_shapes.toml")).observation == "state"
    with pytest.raises(ValueError, match="observation"):
        tasks.parse({**raw, "observation": "smell"})


def tomllib_load(path):
    import tomllib

    return tomllib.loads(path.read_text())


def test_a_scene_task_with_several_kinds_draws_one_per_episode():
    from pathlib import Path

    import numpy as np

    from s2t_worker import tasks

    root = Path(__file__).resolve().parents[2]
    mixed = tasks.load(root / "tasks/library_mixed.toml")
    kinds = [tasks.sample(mixed, np.random.default_rng(seed)).layout.kind for seed in range(40)]
    assert set(kinds) == {"place_in", "tidy", "line_up"}
    # A single kind draws nothing extra: its seeds give the episodes they always did.
    single = tasks.load(root / "tasks/library_place_in.toml")
    assert not single.scene_kinds
    with pytest.raises(ValueError, match="unknown scene kind"):
        tasks.parse({"name": "x", "scene": {"kind": ["place_in", "juggle"], "containers": {"count": [1, 1]}}})


def test_a_fixed_turn_aims_the_same_amount_from_wherever_the_object_points():
    import tomllib

    from s2t_worker.tasks import half_turn, parse, sample

    raw = tomllib.loads(open(Path(__file__).parents[2] / "tasks" / "rotate_shapes_vision.toml").read())
    raw["rotate"]["turn_deg"] = 60
    task = parse(raw)
    rng = np.random.default_rng(0)
    for _ in range(20):
        e = sample(task, rng)
        assert abs(half_turn(e.target_yaw - e.object_yaw) - np.radians(60)) < 1e-9
