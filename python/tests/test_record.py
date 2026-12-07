"""Recording sessions against fake hardware, registered exactly as a third-party LeRobot plugin registers
(a config subclass plus a device class beside it), so the plugin path the real adapters take is the one
tested."""

from __future__ import annotations

import io
import json
import queue
import threading
from dataclasses import dataclass

import numpy as np
import pytest
from lerobot.robots import Robot, RobotConfig
from lerobot.teleoperators import Teleoperator, TeleoperatorConfig

from s2t_worker import record, so101

MOTORS = [n.removesuffix(".pos") for n in so101.FEATURE_NAMES]


@RobotConfig.register_subclass("s2t_fake_arm")
@dataclass
class FakeArmConfig(RobotConfig):
    port: str = ""
    cameras: dict = None  # type: ignore[assignment]

    def __post_init__(self):
        self.cameras = self.cameras or {}


class FakeArm(Robot):
    """An SO-101-shaped follower with a 32x24 wrist camera; it reports whatever it was last sent."""

    config_class = FakeArmConfig
    name = "s2t_fake_arm"

    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.cameras = {"wrist": None}
        self.q = np.zeros(6, dtype=np.float32)
        self.connected = False

    @property
    def observation_features(self):
        return {**{f"{m}.pos": float for m in MOTORS}, "wrist": (24, 32, 3)}

    @property
    def action_features(self):
        return {f"{m}.pos": float for m in MOTORS}

    @property
    def is_connected(self):
        return self.connected

    def connect(self, calibrate=True):
        self.connected = True

    @property
    def is_calibrated(self):
        return True

    def calibrate(self):
        pass

    def configure(self):
        pass

    def get_observation(self):
        img = np.full((24, 32, 3), 128, dtype=np.uint8)
        return {**{f"{m}.pos": float(v) for m, v in zip(MOTORS, self.q)}, "wrist": img}

    def send_action(self, action):
        self.q = np.array([action[f"{m}.pos"] for m in MOTORS], dtype=np.float32)
        return action

    def disconnect(self):
        self.connected = False


@TeleoperatorConfig.register_subclass("s2t_fake_leader")
@dataclass
class FakeLeaderConfig(TeleoperatorConfig):
    port: str = ""


class FakeLeader(Teleoperator):
    """A leader that sweeps the shoulder and asks for ENTER while connecting, like the encoder leader."""

    config_class = FakeLeaderConfig
    name = "s2t_fake_leader"

    def __init__(self, config):
        super().__init__(config)
        self.t = 0
        self.connected = False

    @property
    def action_features(self):
        return {f"{m}.pos": float for m in MOTORS}

    @property
    def feedback_features(self):
        return {}

    @property
    def is_connected(self):
        return self.connected

    def connect(self, calibrate=True):
        input("Hold the leader at rest and press ENTER")
        self.connected = True

    @property
    def is_calibrated(self):
        return True

    def calibrate(self):
        pass

    def configure(self):
        pass

    def get_action(self):
        self.t += 1
        return {f"{m}.pos": (float(self.t) if m == "shoulder_pan" else 50.0) for m in MOTORS}

    def send_feedback(self, feedback):
        pass

    def disconnect(self):
        self.connected = False


def rig(tmp_path, fps=10):
    raw = {
        "fps": fps,
        "robot": {"type": "s2t_fake_arm", "id": "f1", "port": "/dev/null"},
        "teleop": {"type": "s2t_fake_leader", "id": "l1", "port": "/dev/null"},
        "cameras": [{"name": "wrist", "device": "0", "width": 32, "height": 24}],
    }
    path = tmp_path / "rig.json"
    path.write_text(json.dumps(raw))
    return record.Rig.load(path)


def session(tmp_path, lines):
    """A connected session on fake hardware, sending its progress into ``lines``."""
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.teleoperators.utils import make_teleoperator_from_config

    r = rig(tmp_path)
    robot = make_robot_from_config(record.robot_config(r))
    teleop = make_teleoperator_from_config(record.teleop_config(r))
    with record.Prompts(send=lines.append) as prompts:
        prompts.answers.put("")
        teleop.connect()
    robot.connect()
    return record.Session(robot, teleop, tmp_path / "data", r.fps, tmp_path / "previews", send=lines.append)


def test_the_rig_builds_lerobot_configs_with_cameras_named_for_their_scene_cameras(tmp_path):
    r = rig(tmp_path)
    config = record.robot_config(r)
    assert config.type == "s2t_fake_arm" and config.id == "f1" and config.port == "/dev/null"
    (name, cam), = config.cameras.items()
    assert name == "wrist" and cam.index_or_path == 0 and (cam.width, cam.height, cam.fps) == (32, 24, 10)
    assert record.teleop_config(r).type == "s2t_fake_leader"


def test_prompts_go_to_the_studio_and_wait_for_its_answer():
    lines = []
    with record.Prompts(send=lines.append) as prompts:
        threading.Timer(0.05, prompts.answers.put, args=("ok",)).start()
        assert input("press ENTER") == "ok"
    assert lines == [{"prompt": "press ENTER"}]
    assert input is not prompts.input


def test_saved_episodes_land_in_a_dataset_the_sim_can_train_alongside(tmp_path):
    from lerobot.datasets import LeRobotDataset

    lines = []
    s = session(tmp_path, lines)
    assert s.command({"cmd": "start", "task": ""}) and s.state == "teleop"
    assert lines[-1] == {"error": "an episode needs a task (the instruction the policy will be given)"}
    s.command({"cmd": "start", "task": "put the cube on the left"})
    for _ in range(5):
        s.step()
    s.command({"cmd": "save"})
    s.command({"cmd": "start", "task": "thrown away"})
    for _ in range(3):
        s.step()
    s.command({"cmd": "discard"})
    s.step()  # Teleoperating between episodes records nothing.
    s.close()
    assert [l["record"] for l in lines if "record" in l] == ["teleop", "recording", "saving", "teleop", "recording", "teleop", "closed"]
    assert any("qpos" in l and len(l["qpos"]) == 6 for l in lines)
    assert (tmp_path / "previews/wrist.png").is_file()

    ds = LeRobotDataset("local/data", root=tmp_path / "data")
    assert ds.num_episodes == 1 and ds.num_frames == 5
    assert ds.features["action"]["names"] == so101.FEATURE_NAMES
    assert ds.features["observation.state"]["names"] == so101.FEATURE_NAMES
    frame = ds[4]
    assert frame["task"] == "put the cube on the left"
    assert frame["action"][0].item() == pytest.approx(frame["observation.state"][0].item() + 1)
    assert tuple(frame["observation.images.wrist"].shape) == (3, 24, 32)


def test_a_new_session_appends_to_an_existing_dataset(tmp_path):
    from lerobot.datasets import LeRobotDataset

    for _ in range(2):
        s = session(tmp_path, [])
        s.command({"cmd": "start", "task": "t"})
        s.step()
        s.step()
        s.command({"cmd": "save"})
        s.close()
    assert LeRobotDataset("local/data", root=tmp_path / "data").num_episodes == 2


def test_episodes_end_by_themselves_at_their_time_limit(tmp_path):
    lines = []
    s = session(tmp_path, lines)
    s.command({"cmd": "start", "task": "t", "max_s": 0.3})  # 3 frames at 10 fps.
    for _ in range(5):
        s.step()
    assert s.state == "teleop" and s.dataset.num_episodes == 1
    s.close()


def test_commands_come_from_stdin_and_answers_go_to_the_waiting_prompt():
    commands: queue.Queue = queue.Queue()
    prompts = record.Prompts(send=lambda _: None)
    stream = io.StringIO('{"cmd": "answer", "text": "y"}\nnot json\n{"cmd": "start", "task": "t"}\n')
    record._read_commands(commands, prompts, stream)
    assert prompts.answers.get_nowait() == "y"
    assert commands.get_nowait() == {"cmd": "start", "task": "t"}
    assert commands.get_nowait() == {"cmd": "quit"}  # Stdin closing ends the session.


def test_what_devices_print_reaches_the_studio_line_by_line():
    lines = []
    out = record.DeviceOutput(send=lines.append)
    print("  waiting... no serial", file=out, end="")
    print(" data yet", file=out)
    print("", file=out)
    assert lines == [{"device": "waiting... no serial data yet"}]


def test_the_studios_saved_rig_loads_as_it_is(tmp_path):
    """``~/.sim2tudio/record.json`` keeps the rig under ``rig`` and names device types ``kind``."""
    import json

    path = tmp_path / "record.json"
    path.write_text(json.dumps({"rig": {"robot": {"kind": "so101_follower", "id": "mk1", "port": "/dev/ttyACM0"}, "teleop": {"kind": "gamepad"}, "cameras": [], "fps": 30}}))
    rig = record.Rig.load(path)
    assert rig.robot.type == "so101_follower" and rig.robot.id == "mk1" and rig.teleop.type == "gamepad"
