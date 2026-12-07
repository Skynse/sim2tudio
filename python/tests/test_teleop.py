"""Teleoperating the simulation: a session driven by targets and jaw commands, recorded into a dataset."""

import numpy as np
import pytest

from s2t_worker import tasks
from s2t_worker.bundle import Bundle, CameraRef


def pick_task():
    return tasks.parse(
        {"name": "pick", "instruction": "pick up the cube", "fps": 15, "object": {"name": "cube", "x": [0.22, 0.24], "y": [-0.02, 0.02]}}
    )


def test_commands_parse_and_bad_ones_are_rejected():
    from s2t_worker.teleop import Gripper, Quit, Save, Target, parse_command

    t = parse_command('{"cmd": "target", "pos": [0.2, 0.0, 0.05], "yaw": 0.5, "tilt": 0.1}')
    assert isinstance(t, Target) and t.pos == (0.2, 0.0, 0.05) and t.yaw == 0.5 and t.tilt == 0.1
    assert parse_command('{"cmd": "target", "pos": [0.2, 0.0, 0.05]}').yaw == 0.0
    assert parse_command('{"cmd": "gripper", "closed": true}') == Gripper(True)
    assert isinstance(parse_command('{"cmd": "save"}'), Save)
    assert isinstance(parse_command('{"cmd": "quit"}'), Quit)
    for bad in ('{"cmd": "dance"}', '{"cmd": "target", "pos": [1, 2]}', "not json", '{"cmd": "gripper"}'):
        with pytest.raises(ValueError):
            parse_command(bad)


def drive_pick(session):
    """Moves the jaws over the cube, down around it, shuts them and lifts: what a person does in the viewport."""
    from s2t_worker.teleop import Gripper, Target

    x, y = session.episode.object_xy
    fps = session.task.fps
    for pos, seconds in (((x, y, 0.10), 1.5), ((x, y, 0.02), 1.5)):
        session.command(Target(pos, 0.0, 0.0))
        for _ in range(int(seconds * fps)):
            session.step()
    session.command(Gripper(True))
    for _ in range(int(0.8 * fps)):
        session.step()
    session.command(Target((x, y, 0.12), 0.0, 0.0))
    for _ in range(int(1.5 * fps)):
        session.step()


def test_a_driven_session_lifts_the_cube_and_says_so(scene):
    from s2t_worker.teleop import TeleopSession

    session = TeleopSession(Bundle(scene, None, [], None), pick_task())
    session.begin()
    assert not session.success()
    drive_pick(session)
    assert session.success()
    # Every frame played was kept: the joint state, the commanded action and the whole state for rendering.
    rec = session.finish(save=True)
    assert rec is not None and rec.seed == 0
    n = len(rec.qpos)
    assert n == len(rec.states) == len(rec.actions) > 60
    assert rec.qpos[0].shape == (session.gen.sim.model.nq,)
    # The next episode starts on the next seed.
    assert session.seed == 1


def test_discarding_keeps_nothing_and_moves_on(scene):
    from s2t_worker.teleop import TeleopSession

    session = TeleopSession(Bundle(scene, None, [], None), pick_task(), seed=5)
    session.begin()
    for _ in range(5):
        session.step()
    assert session.finish(save=False) is None
    assert session.seed == 6


def test_a_saved_episode_renders_into_a_dataset_frame_for_frame(scene, tmp_path):
    try:
        from s2t_worker.sim import Sim

        Sim(scene).render("front", 64, 48)
    except Exception as e:  # no EGL/OSMesa on this machine
        pytest.skip(f"MuJoCo can't render here: {e}")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from s2t_worker.teleop import TeleopSession, render_episodes

    bundle = Bundle(scene, None, [CameraRef("front", 64, 48)], None)
    session = TeleopSession(bundle, pick_task())
    session.begin()
    drive_pick(session)
    rec = session.finish(save=True)
    out = tmp_path / "ds"
    render_episodes(bundle, pick_task(), [rec], out, repo_id="local/teleop", device="cpu")
    ds = LeRobotDataset("local/teleop", root=out)
    assert ds.num_episodes == 1 and len(ds) == len(rec.qpos)
    first, last = ds[0], ds[len(ds) - 1]
    assert first["task"] == "pick up the cube"
    np.testing.assert_allclose(last["action"].numpy(), rec.actions[-1], atol=1e-4)
    image = last["observation.images.front"]
    assert tuple(image.shape) == (3, 48, 64) and float(image.std()) > 0.01
