"""A whole (tiny) dataset: one episode rendered by MuJoCo alone and written with LeRobot."""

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
