"""A whole (tiny) dataset: one episode rendered by MuJoCo alone and written with LeRobot."""

from pathlib import Path

import pytest

from s2t_worker import tasks
from s2t_worker.bundle import Bundle, CameraRef
from s2t_worker.generate import features, generate


def test_one_episode_becomes_a_loadable_lerobot_dataset(scene, tmp_path):
    try:
        from s2t_worker.sim import Sim

        Sim(scene).render("front", 64, 48)
    except Exception as e:  # no EGL/OSMesa on this machine
        pytest.skip(f"MuJoCo can't render here: {e}")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    bundle = Bundle(scene, None, [CameraRef("front", 64, 48)], None)
    task = tasks.parse(
        {"name": "pick", "instruction": "pick up the {color} cube", "fps": 15, "object": {"name": "cube", "x": [0.2, 0.25], "y": [-0.05, 0.05], "colors": {"red": [1, 0, 0]}}}
    )
    out = tmp_path / "ds"
    assert generate(bundle, task, out, episodes=1, repo_id="local/test", device="cpu") == 1

    ds = LeRobotDataset("local/test", root=out)
    assert ds.num_episodes == 1 and ds.fps == 15
    frame = ds[0]
    assert frame["task"] == "pick up the red cube"
    assert tuple(frame["observation.images.front"].shape) == (3, 48, 64)
    assert frame["observation.state"].shape == (6,) and frame["action"].shape == (6,)
    assert set(features(bundle)) == {"observation.state", "action", "observation.images.front"}


def shape_task(**shapes):
    return tasks.parse(
        {
            "name": "shapes",
            "instruction": "put the object at the target",
            "expert": "pick_place",
            "fps": 15,
            "object": {"name": "cube", "x": [0.18, 0.24], "y": [-0.08, 0.0], "yaw_deg": [-90, 90]},
            "targets": {"spot": {"x": [0.15, 0.28], "y": [-0.12, 0.18]}},
            "shapes": {"min_separation": 0.1, **shapes},
        }
    )


def test_a_shape_episode_only_succeeds_at_its_target_point(scene):
    from s2t_worker.generate import Generator

    gen = Generator(Bundle(scene, None, [], None), shape_task(), render=False)
    rng = __import__("numpy").random.default_rng(1)
    episode = tasks.sample(gen.task, rng)
    gen._reset(episode, rng)
    # Resting untouched where it started: inside the (workspace-wide) target region, but not at the target.
    assert not gen.succeeded(episode)


def test_shape_episodes_are_written_as_descriptions_without_video(scene, tmp_path):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from s2t_worker import shapes

    bundle = Bundle(scene, None, [CameraRef("front", 64, 48)], None)
    out = tmp_path / "ds"
    assert generate(bundle, shape_task(kinds=["box"]), out, episodes=2, repo_id="local/shapes", device="cpu", max_attempts=10) == 2
    ds = LeRobotDataset("local/shapes", root=out)
    assert ds.num_episodes == 2
    frame = ds[0]
    assert "observation.images.front" not in frame
    assert frame["observation.environment_state"].shape == (len(shapes.STATE_NAMES),)
    # The description is fixed for the episode and names a box that fits the gripper.
    assert (ds[1]["observation.environment_state"] == frame["observation.environment_state"]).all()
    assert 0 < float(frame["observation.environment_state"][3]) <= 0.06


def test_the_reorient_expert_turns_shapes_to_their_target_direction(scene):
    """Most expert episodes must succeed, or there's nothing to learn from; success means turned to within the
    tolerance and set back down where it was."""
    import numpy as np

    from s2t_worker.generate import Generator

    task = tasks.load(Path(__file__).resolve().parents[2] / "tasks" / "rotate_shapes.toml")
    gen = Generator(Bundle(scene, None, [], None), task, render=False)
    results = [gen.run(seed) for seed in range(12)]
    assert sum(r.success for r in results) >= 9, [r.success for r in results]
    rng = np.random.default_rng(0)
    episode = tasks.sample(task, rng)
    gen._reset(episode, rng)
    assert gen.environment_state.shape == (len(task.state_names),)
    assert not gen.succeeded(episode)  # untouched, it still points the old way


def test_image_shape_tasks_render_cameras_and_jitter_them_each_episode(scene):
    import numpy as np

    from s2t_worker.generate import Generator

    try:
        from s2t_worker.sim import Sim

        Sim(scene).render("front", 64, 48)
    except Exception as e:  # no EGL/OSMesa on this machine
        pytest.skip(f"MuJoCo can't render here: {e}")
    raw = __import__("tomllib").loads((Path(__file__).resolve().parents[2] / "tasks" / "rotate_shapes.toml").read_text())
    raw.update(observation="images", cameras={"jitter_m": 0.01, "jitter_deg": 2.0}, fps=15)
    task = tasks.parse(raw)
    bundle = Bundle(scene, None, [CameraRef("front", 64, 48)], None)
    assert set(features(bundle, task)) == {"observation.state", "action", "observation.images.front"}
    gen = Generator(bundle, task, device="cpu")
    cam = gen.sim.model.camera("front").id
    poses = []
    for seed in range(3):
        rng = np.random.default_rng(seed)
        gen._reset(tasks.sample(task, rng), rng)
        poses.append(gen.sim.model.cam_pos[cam].copy())
    moved = [np.linalg.norm(p - poses[0]) for p in poses[1:]]
    assert all(0 < m < 0.06 for m in moved)
    frames = []
    gen.run(0, on_frame=frames.append)
    assert frames[0]["observation.images.front"].shape == (48, 64, 3)
    assert "observation.environment_state" not in frames[0]


def test_robot_rgb_paints_the_printed_parts_but_not_the_motors(scene):
    import numpy as np

    from s2t_worker.generate import Generator

    raw = __import__("tomllib").loads((Path(__file__).resolve().parents[2] / "tasks" / "rotate_shapes.toml").read_text())
    before = Generator(Bundle(scene, None, [], None), tasks.parse(raw), render=False).sim.model
    raw["robot"] = {"rgb": [0.92, 0.92, 0.9]}
    after = Generator(Bundle(scene, None, [], None), tasks.parse(raw), render=False).sim.model
    light = before.mat_rgba[:, :3].mean(1) > 0.3
    assert light.any() and (~light).any()
    assert np.allclose(after.mat_rgba[light, :3], [0.92, 0.92, 0.9])
    assert np.allclose(after.mat_rgba[~light], before.mat_rgba[~light])
