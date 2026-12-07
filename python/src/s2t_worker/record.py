"""Teleoperated recording on real hardware into a LeRobot dataset, driven by the studio.

A recording session connects a robot and a teleoperator, then keeps the robot following the teleoperator
until it is told to quit. Episodes are recorded on demand in between, so the studio's buttons replace
``lerobot-record``'s arrow keys and timers. The studio sends one JSON command per line on stdin
(``start``, ``save``, ``discard``, ``answer``, ``quit``); state, joint telemetry, camera previews and
prompts go out as JSON lines on stdout.

Hardware comes from LeRobot itself, so the adapters are standard LeRobot plugins. A robot, teleoperator or
camera type is anything LeRobot has registered: its built-ins, plus any installed ``lerobot_robot_*``,
``lerobot_teleoperator_*`` or ``lerobot_camera_*`` package, which LeRobot imports by name. The control loop
is LeRobot's ``record_loop`` (``lerobot/scripts/lerobot_record.py``) step for step, built from the same
public pieces (processors, ``build_dataset_frame``, ``add_frame``); it's written out here so it can stream
telemetry between frames and take commands instead of keystrokes. Datasets are what ``lerobot-record``
writes, so the two can append to each other's datasets.

Prompts a device asks for while connecting (LeRobot's calibration, a leader's "hold it at rest and press
ENTER") arrive through ``input()``, which the session routes to the studio as ``{"prompt": ...}`` and
answers with what the studio sends back."""

from __future__ import annotations

import builtins
import dataclasses
import glob
import importlib
import io
import json
import os
import pkgutil
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import so101

#: How often joint telemetry goes out (the viewport's twin), and camera previews are written, in Hz.
TELEMETRY_HZ = 15
PREVIEW_HZ = 5


#: Where progress lines go. :func:`record` points ``sys.stdout`` at stderr while devices run (adapters print
#: freely, and their text must not land among the JSON lines), so this keeps the real stdout.
_progress = sys.stdout


def emit(obj: dict) -> None:
    """One progress line for the studio."""
    print(json.dumps(obj), file=_progress, flush=True)


class DeviceOutput(io.TextIOBase):
    """What ``sys.stdout`` is while devices run: each line they print goes to stderr (the log) and to the
    studio as ``{"device": line}``, so status a device prints while it waits ("no serial data yet") is seen."""

    def __init__(self, send=emit):
        self.send = send
        self.pending = ""

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        sys.stderr.write(text)
        self.pending += text
        *lines, self.pending = self.pending.split("\n")
        for line in lines:
            if line.strip():
                self.send({"device": line.strip()})
        return len(text)

    def flush(self) -> None:
        sys.stderr.flush()


_registered = False


def register_all() -> None:
    """Registers every robot, teleoperator and camera type LeRobot knows: its built-ins (which only register
    when their modules are imported) and installed third-party plugins. Types that fail to import (a
    missing optional SDK) are skipped and named on stderr. Only the first call does any work."""
    global _registered
    if _registered:
        return
    _registered = True
    import lerobot.cameras
    import lerobot.robots
    import lerobot.teleoperators
    from lerobot.utils.import_utils import register_third_party_plugins

    for pkg in (lerobot.robots, lerobot.teleoperators, lerobot.cameras):
        for module in pkgutil.iter_modules(pkg.__path__):
            try:
                importlib.import_module(f"{pkg.__name__}.{module.name}")
            except Exception as e:  # noqa: BLE001 - an unusable built-in shouldn't hide the rest.
                print(f"s2t-worker: skipping {pkg.__name__}.{module.name}: {e}", file=sys.stderr)
    register_third_party_plugins()


def _fields(config_cls) -> list[dict]:
    """A config class's fields as the studio shows them: name, type and default (as text)."""
    out = []
    for f in dataclasses.fields(config_cls):
        if f.name == "cameras":
            continue
        if f.default is not dataclasses.MISSING:
            value = f.default
        elif f.default_factory is not dataclasses.MISSING:
            value = f.default_factory()
        else:
            value = None
        try:
            default = json.loads(json.dumps(value))
        except (TypeError, ValueError):
            default = str(value)
        out.append({"name": f.name, "type": getattr(f.type, "__name__", str(f.type)), "default": default})
    return out


def _has_cameras(config_cls) -> bool:
    return any(f.name == "cameras" for f in dataclasses.fields(config_cls))


def devices() -> dict:
    """What can be recorded with on this machine: the registered robot, teleoperator and camera types with
    their config fields, and the serial ports and video devices plugged in (stable by-id paths on Linux)."""
    register_all()
    from lerobot.cameras import CameraConfig
    from lerobot.robots import RobotConfig
    from lerobot.teleoperators import TeleoperatorConfig

    def types(registry) -> dict:
        out = {}
        for name in sorted(registry.get_known_choices()):
            cls = registry.get_choice_class(name)
            out[name] = {"fields": _fields(cls), "cameras": _has_cameras(cls)}
        return out

    ports = sorted(glob.glob("/dev/serial/by-id/*"))
    if not ports:
        try:
            from serial.tools import list_ports

            ports = sorted(p.device for p in list_ports.comports())
        except ImportError:
            ports = []
    return {
        "robots": types(RobotConfig),
        "teleoperators": types(TeleoperatorConfig),
        "camera_types": sorted(CameraConfig.get_known_choices()),
        "ports": ports,
        "cameras": sorted(glob.glob("/dev/v4l/by-id/*-video-index0")),
    }


# The rig, as the studio writes it.


@dataclass
class DeviceSpec:
    """A robot or teleoperator: its LeRobot type, calibration id, port, and any other config fields."""

    type: str
    id: str | None = None
    port: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_json(cls, raw: dict) -> "DeviceSpec":
        # The studio's saved rig (``~/.sim2tudio/record.json``) says ``kind``; the rig it writes for a job says ``type``.
        return cls(raw.get("type") or raw["kind"], raw.get("id") or None, raw.get("port") or None, dict(raw.get("extra") or {}))


@dataclass
class CameraSpec:
    """A real camera, named for its LeRobot key (the scene camera it stands for)."""

    name: str
    device: str
    width: int
    height: int
    type: str = "opencv"


@dataclass
class Rig:
    """Everything a session connects to."""

    robot: DeviceSpec
    teleop: DeviceSpec
    cameras: list[CameraSpec]
    fps: int = 30

    @classmethod
    def load(cls, path: str | Path) -> "Rig":
        raw = json.loads(Path(path).read_text())
        raw = raw.get("rig", raw)  # The studio's saved file keeps the rig under "rig".
        cams = [CameraSpec(c["name"], str(c["device"]), int(c["width"]), int(c["height"]), c.get("type", "opencv")) for c in raw.get("cameras", [])]
        return cls(DeviceSpec.from_json(raw["robot"]), DeviceSpec.from_json(raw["teleop"]), cams, int(raw.get("fps", 30)))


def _device_config(registry, spec: DeviceSpec, cameras: dict | None = None):
    """A LeRobot device config from a spec, decoded the way LeRobot's own command line decodes one."""
    import draccus

    cls = registry.get_choice_class(spec.type)
    plain = {**spec.extra}
    if spec.id is not None:
        plain["id"] = spec.id
    if spec.port is not None:
        plain["port"] = spec.port
    config = draccus.decode(cls, plain)
    if cameras and _has_cameras(cls):
        config = dataclasses.replace(config, cameras=cameras)
    return config


def camera_configs(rig: Rig) -> dict:
    """The rig's cameras as LeRobot camera configs, keyed by name. A device that is all digits is an index."""
    from lerobot.cameras import CameraConfig

    register_all()
    out = {}
    for c in rig.cameras:
        source: int | Path = int(c.device) if c.device.isdigit() else Path(c.device)
        cls = CameraConfig.get_choice_class(c.type)
        out[c.name] = cls(index_or_path=source, width=c.width, height=c.height, fps=rig.fps)
    return out


def robot_config(rig: Rig):
    from lerobot.robots import RobotConfig

    return _device_config(RobotConfig, rig.robot, camera_configs(rig))


def teleop_config(rig: Rig):
    from lerobot.teleoperators import TeleoperatorConfig

    register_all()
    return _device_config(TeleoperatorConfig, rig.teleop)


# Prompts.


class Prompts:
    """Routes ``input()`` to the studio: the prompt goes out as a progress line and the call waits for an
    ``answer`` command. Installed for the whole session, so a prompt at any time (connecting, a device
    asking to recalibrate) reaches the user."""

    def __init__(self, send: Callable[[dict], None] = emit):
        self.answers: queue.Queue[str] = queue.Queue()
        self._send = send
        self._original = builtins.input

    def input(self, prompt: object = "") -> str:
        self._send({"prompt": str(prompt)})
        return self.answers.get()

    def __enter__(self) -> "Prompts":
        builtins.input = self.input
        return self

    def __exit__(self, *exc) -> None:
        builtins.input = self._original


# The session.


class Session:
    """A connected robot and teleoperator, and the dataset episodes go into.

    ``step()`` runs one control tick (observe, teleoperate, record if recording); commands change state
    between ticks. States: ``teleop`` (the robot follows, nothing is recorded), ``recording``, and
    ``closed`` after :meth:`close`."""

    def __init__(self, robot, teleop, dataset_dir: Path, fps: int, previews: Path | None = None, send: Callable[[dict], None] = emit):
        from lerobot.processor import make_default_processors

        self.robot, self.teleop, self.fps = robot, teleop, fps
        self.previews, self.send = previews, send
        self.teleop_proc, self.robot_proc, self.obs_proc = make_default_processors()
        self.dataset = open_dataset(dataset_dir, robot, fps, self._features())
        self.state = "teleop"
        self.task = ""
        self.frames = 0
        self.max_frames: int | None = None
        self._tick = 0
        self._report()

    def _features(self) -> dict:
        from lerobot.datasets import aggregate_pipeline_dataset_features, create_initial_features
        from lerobot.utils.feature_utils import combine_feature_dicts

        return combine_feature_dicts(
            aggregate_pipeline_dataset_features(
                pipeline=self.teleop_proc, initial_features=create_initial_features(action=self.robot.action_features), use_videos=True
            ),
            aggregate_pipeline_dataset_features(
                pipeline=self.obs_proc, initial_features=create_initial_features(observation=self.robot.observation_features), use_videos=True
            ),
        )

    def _report(self) -> None:
        self.send({"record": self.state, "episodes": self.dataset.num_episodes, "frame": self.frames, "task": self.task})

    def command(self, cmd: dict) -> bool:
        """Applies one command; returns False when the session should end."""
        from lerobot.robots.utils import start_episode

        name = cmd.get("cmd")
        if name == "start" and self.state == "teleop":
            self.task = str(cmd.get("task") or "").strip()
            if not self.task:
                self.send({"error": "an episode needs a task (the instruction the policy will be given)"})
                return True
            seconds = cmd.get("max_s")
            self.max_frames = int(round(float(seconds) * self.fps)) if seconds else None
            start_episode(self.robot)
            self.state, self.frames = "recording", 0
        elif name == "save" and self.state == "recording":
            self._save()
        elif name == "discard" and self.state == "recording":
            self.dataset.clear_episode_buffer()
            self.state, self.frames = "teleop", 0
        elif name == "quit":
            return False
        else:
            return True
        self._report()
        return True

    def _save(self) -> None:
        if self.frames == 0:
            self.dataset.clear_episode_buffer()
        else:
            self.state = "saving"
            self._report()
            self.dataset.save_episode()
        self.state, self.frames = "teleop", 0

    def step(self) -> None:
        """One control tick, LeRobot's ``record_loop`` body: observe, take the teleoperator's action, send it
        and, while recording, add the frame."""
        from lerobot.utils.constants import ACTION, OBS_STR
        from lerobot.utils.feature_utils import build_dataset_frame

        obs = self.robot.get_observation()
        obs_processed = self.obs_proc(obs)
        action = self.teleop.get_action()
        action_processed = self.teleop_proc((action, obs))
        self.robot.send_action(self.robot_proc((action_processed, obs)))
        if self.state == "recording":
            frame = {
                **build_dataset_frame(self.dataset.features, obs_processed, prefix=OBS_STR),
                **build_dataset_frame(self.dataset.features, action_processed, prefix=ACTION),
                "task": self.task,
            }
            self.dataset.add_frame(frame)
            self.frames += 1
            if self.max_frames is not None and self.frames >= self.max_frames:
                self._save()
                self._report()
            elif self.frames % self.fps == 0:
                self._report()
        self._telemetry(obs)
        self._tick += 1

    def _telemetry(self, obs: dict) -> None:
        if self._tick % max(1, self.fps // TELEMETRY_HZ) == 0:
            joints = {k: float(v) for k, v in obs.items() if isinstance(v, (int, float, np.floating))}
            line: dict[str, Any] = {"joints": joints}
            if all(name in joints for name in so101.FEATURE_NAMES):
                line["qpos"] = [float(q) for q in so101.from_lerobot(np.array([joints[n] for n in so101.FEATURE_NAMES]))]
            self.send(line)
        if self.previews is not None and self._tick % max(1, self.fps // PREVIEW_HZ) == 0:
            write_previews(self.previews, obs)

    def close(self) -> None:
        if self.state == "recording":
            self.dataset.clear_episode_buffer()
        self.state = "closed"
        self.dataset.finalize()
        self._report()


def open_dataset(root: Path, robot, fps: int, features: dict):
    """The dataset episodes go into: created, or resumed when ``root`` already holds one (it must have been
    recorded with matching features and fps, as ``lerobot-record --resume`` requires).

    Video is encoded while recording (LeRobot's ``streaming_encoding``) rather than written as PNG frames and
    encoded when the episode is saved, so saving takes moments instead of keeping the operator waiting."""
    from lerobot.common.control_utils import sanity_check_dataset_robot_compatibility
    from lerobot.datasets import LeRobotDataset

    root = Path(root)
    repo_id = f"local/{root.name}"
    if (root / "meta/info.json").is_file():
        dataset = LeRobotDataset.resume(repo_id, root=root, streaming_encoding=True)
        sanity_check_dataset_robot_compatibility(dataset, robot, fps, features)
        return dataset
    return LeRobotDataset.create(
        repo_id, fps, features=features, root=root, robot_type=robot.robot_type, use_videos=True, streaming_encoding=True
    )


def write_previews(folder: Path, obs: dict) -> None:
    """Writes each camera image in an observation as ``<name>.png``, atomically (so a reader never sees a
    half-written file). Quick to encode rather than small: they never leave the machine."""
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    for name, value in obs.items():
        if isinstance(value, np.ndarray) and value.ndim == 3 and value.shape[-1] == 3:
            tmp = folder / f".{name}.png"
            Image.fromarray(value.astype(np.uint8)).save(tmp, compress_level=1)
            os.replace(tmp, folder / f"{name}.png")


def _read_commands(commands: queue.Queue, prompts: Prompts, stream=sys.stdin) -> None:
    """Reads stdin until it closes: answers go to the waiting prompt, everything else to the session."""
    for line in stream:
        try:
            cmd = json.loads(line)
        except json.JSONDecodeError:
            print(f"s2t-worker: ignoring a line that isn't JSON: {line.strip()!r}", file=sys.stderr)
            continue
        if cmd.get("cmd") == "answer":
            prompts.answers.put(str(cmd.get("text", "")))
        else:
            commands.put(cmd)
    commands.put({"cmd": "quit"})
    prompts.answers.put("")


def record(rig: Rig, dataset_dir: Path, previews: Path | None) -> int:
    """Runs a session from the command line until ``quit`` (or stdin closing)."""
    from lerobot.robots.utils import make_robot_from_config
    from lerobot.teleoperators.utils import make_teleoperator_from_config

    global _progress
    _progress, sys.stdout = sys.stdout, DeviceOutput()
    register_all()
    commands: queue.Queue[dict] = queue.Queue()
    with Prompts() as prompts:
        threading.Thread(target=_read_commands, args=(commands, prompts), daemon=True).start()
        robot = make_robot_from_config(robot_config(rig))
        teleop = make_teleoperator_from_config(teleop_config(rig))
        emit({"record": "connecting"})
        session = None
        try:
            # The teleoperator first, as lerobot-record does, so the robot isn't left idle while it starts.
            teleop.connect()
            robot.connect()
            session = Session(robot, teleop, dataset_dir, rig.fps, previews)
            if previews is not None:
                emit({"previews": str(previews)})
            period = 1.0 / rig.fps
            running = True
            while running:
                start = time.perf_counter()
                while running and not commands.empty():
                    running = session.command(commands.get_nowait())
                if running:
                    session.step()
                    time.sleep(max(0.0, period - (time.perf_counter() - start)))
        finally:
            if session is not None:
                session.close()
            if robot.is_connected:
                robot.disconnect()
            if teleop.is_connected:
                teleop.disconnect()
    return 0
