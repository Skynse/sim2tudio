"""Teleoperating the simulation: a person drives the arm in the studio's viewport and the episodes become a
LeRobot dataset, just like generated ones but with a person's grasps, slips and retries in them.

The studio moves a target (where the point between the jaws should be, the jaws' yaw and how far they lean)
and opens or closes the jaws; IK (``expert.Ik``) turns the target into joint commands every frame. Episodes
are the task's own (``tasks.sample`` and ``Generator._reset`` from consecutive seeds), so the layouts, camera
jitter, arm colour and physics are those of generation and evaluation.

The session runs in real time and streams the episode to the viewport with the ``live`` lines of
``parallel`` (slot 0, which the studio draws at the scene's origin). Saving an episode hands its frames (each
frame's whole ``qpos`` and the action) to a render process, which puts the state back frame by frame and
renders the cameras the task's way (``[render]``), so teleoperation never waits on rendering.

Commands come as JSON lines on stdin:

- ``{"cmd": "target", "pos": [x, y, z], "yaw": r, "tilt": t}``: metres, radians;
- ``{"cmd": "gripper", "closed": true}``;
- ``{"cmd": "save"}`` and ``{"cmd": "discard"}``: end the episode and start the next;
- ``{"cmd": "quit"}``: finish rendering and the dataset, then exit.

Out go the ``live`` lines, ``{"teleop": {...}}`` state (seed, instruction, frames, success, saved, rendered)
a few times a second, and ``{"target": {...}}`` at each episode's start (where the jaws are), so the studio
can put its gizmo there."""

from __future__ import annotations

import json
import multiprocessing as mp
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from . import so101
from .bundle import Bundle
from .expert import Ik, down_rotation, tip_for
from .generate import Generator
from .objects.scene import LayoutError
from .tasks import Task, sample

#: How long the jaws take to go from open to shut, seconds.
GRIPPER_SECONDS = 0.3
#: How often state goes to the studio, per second.
STATE_HZ = 5
#: How often the wrist preview is rendered, per second. It is rendered between frames, and ray tracing it
#: costs a frame or two, so the loop catches up after each one.
PREVIEW_HZ = 2
#: How many seeds in a row may be passed over because their objects can't be placed.
MAX_SKIPPED = 20


@dataclass(frozen=True)
class Target:
    """Where the point between the jaws should be (world, metres), the jaws' yaw and lean (radians)."""

    pos: tuple[float, float, float]
    yaw: float = 0.0
    tilt: float = 0.0


@dataclass(frozen=True)
class Gripper:
    closed: bool


@dataclass(frozen=True)
class Save:
    pass


@dataclass(frozen=True)
class Discard:
    pass


@dataclass(frozen=True)
class Quit:
    pass


def parse_command(line: str):
    """One stdin line as a command; ValueError when it isn't one."""
    try:
        raw = json.loads(line)
    except json.JSONDecodeError as e:
        raise ValueError(f"not JSON: {line.strip()!r}") from e
    if not isinstance(raw, dict):
        raise ValueError("a command is a JSON object")
    cmd = raw.get("cmd")
    if cmd == "target":
        pos = raw.get("pos")
        if not (isinstance(pos, list) and len(pos) == 3):
            raise ValueError("target needs pos = [x, y, z]")
        return Target(tuple(float(v) for v in pos), float(raw.get("yaw", 0.0)), float(raw.get("tilt", 0.0)))
    if cmd == "gripper":
        if not isinstance(raw.get("closed"), bool):
            raise ValueError("gripper needs closed = true or false")
        return Gripper(raw["closed"])
    simple = {"save": Save, "discard": Discard, "quit": Quit}
    if cmd in simple:
        return simple[cmd]()
    raise ValueError(f"unknown command {cmd!r}")


@dataclass
class Recorded:
    """One played episode: its seed, and per frame the whole ``qpos`` (to render from), the joint state and
    the commanded action (LeRobot units)."""

    seed: int
    instruction: str
    qpos: list[np.ndarray] = field(default_factory=list)
    states: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)


class TeleopSession:
    """Episodes of ``task`` driven by targets and jaw commands, one frame per :meth:`step`."""

    def __init__(self, bundle: Bundle, task: Task, seed: int = 0, render: bool = False, device: str = "cuda"):
        self.bundle, self.task, self.seed = bundle, task, seed
        self.gen = Generator(bundle, task, device=device, render=render, search=False)
        self.episode = None
        self.target: Target | None = None
        self.closed = False
        self._grip = so101.GRIPPER_OPEN
        self._rec: Recorded | None = None

    def begin(self) -> None:
        """Lays out the episode for the current seed (passing over seeds whose objects don't fit) and puts
        the target where the jaws are."""
        for _ in range(MAX_SKIPPED):
            rng = np.random.default_rng(self.seed)
            try:
                episode = sample(self.task, rng)
                break
            except LayoutError:
                self.seed += 1
        else:
            raise LayoutError(f"{MAX_SKIPPED} seeds in a row couldn't be laid out")
        self.gen._reset(episode, rng)
        self.episode = episode
        m, d = self.gen.sim.model, self.gen.sim.data
        self.ik = Ik(m)
        self.ik.reset(d.qpos)
        rot = self.ik.tip_rotation()
        tip = d.site_xpos[m.site(so101.TIP_SITE).id]
        grasp = tip + rot @ np.asarray(so101.GRASP_OFFSET)
        jaws = rot[:, 2]
        self.target = Target(tuple(float(v) for v in grasp), float(np.arctan2(jaws[1], jaws[0])), 0.0)
        self.closed = False
        self._grip = float(d.ctrl[self.gen.actuators[5]])
        self._rec = Recorded(self.seed, episode.instruction)

    def command(self, cmd) -> None:
        """Applies a target or jaw command (the others are the caller's)."""
        if isinstance(cmd, Target):
            self.target = cmd
        elif isinstance(cmd, Gripper):
            self.closed = cmd.closed

    def step(self) -> None:
        """One frame: IK to the target, ease the jaws, record, then step the physics."""
        m, d, gen = self.gen.sim.model, self.gen.sim.data, self.gen
        dt = 1.0 / self.task.fps
        t = self.target
        pos = np.asarray(t.pos, dtype=np.float64)
        outward = pos[:2] if np.linalg.norm(pos[:2]) > 1e-3 else np.array([1.0, 0.0])
        rotation = down_rotation(np.array([np.cos(t.yaw), np.sin(t.yaw)]), outward, t.tilt)
        arm = self.ik.solve(tip_for(pos, rotation), rotation, free_roll=False, dt=dt)
        goal = so101.GRIPPER_CLOSED if self.closed else so101.GRIPPER_OPEN
        rate = (so101.GRIPPER_OPEN - so101.GRIPPER_CLOSED) / GRIPPER_SECONDS * dt
        self._grip += float(np.clip(goal - self._grip, -rate, rate))
        action = np.append(arm, self._grip)
        rec = self._rec
        rec.qpos.append(d.qpos.copy())
        rec.states.append(so101.to_lerobot(d.qpos[gen.arm_qpos]))
        rec.actions.append(so101.to_lerobot(action))
        d.ctrl[gen.actuators] = action
        for _ in range(gen.substeps):
            mujoco.mj_step(m, d)

    @property
    def frames(self) -> int:
        return len(self._rec.qpos) if self._rec is not None else 0

    def success(self) -> bool:
        """Whether the task's goal is met right now."""
        return bool(self.gen.succeeded(self.episode))

    def finish(self, save: bool) -> Recorded | None:
        """Ends the episode, returning what was played when saving, and moves on to the next seed."""
        rec = self._rec if save and self.frames else None
        self._rec = None
        self.seed += 1
        return rec


class EpisodeWriter:
    """Renders played episodes into a dataset: each is laid out again from its seed (the same model, camera
    jitter and colours), then each frame's ``qpos`` is put back and the cameras rendered."""

    def __init__(self, bundle: Bundle, task: Task, out: Path, repo_id: str, device: str = "cuda"):
        from .generate import create_dataset

        self.gen = Generator(bundle, task, device=device, render=True, search=False)
        self.dataset = create_dataset(bundle, task, out, repo_id)
        self.written = 0

    def write(self, rec: Recorded) -> None:
        gen = self.gen
        rng = np.random.default_rng(rec.seed)
        gen._reset(sample(gen.task, rng), rng)
        m, d = gen.sim.model, gen.sim.data
        for q, state, action in zip(rec.qpos, rec.states, rec.actions):
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            frame = {"observation.state": state, "action": action, "task": rec.instruction}
            for cam in gen.bundle.cameras if gen.renderer is not None else ():
                frame[f"observation.images.{cam.name}"] = gen.renderer.render(cam)[0]
            self.dataset.add_frame(frame)
        self.dataset.save_episode()
        self.written += 1

    def close(self) -> None:
        self.dataset.finalize()
        if self.gen.renderer is not None:
            self.gen.renderer.close()


def render_episodes(bundle: Bundle, task: Task, recs: list[Recorded], out: Path, repo_id: str, device: str = "cuda") -> int:
    """Writes ``recs`` to a new dataset at ``out``; returns how many."""
    writer = EpisodeWriter(bundle, task, out, repo_id, device)
    try:
        for rec in recs:
            writer.write(rec)
    finally:
        writer.close()
    return writer.written


def _render_process(bundle, task, out, repo_id, device, jobs, done) -> None:
    writer = EpisodeWriter(bundle, task, Path(out), repo_id, device)
    try:
        while (rec := jobs.get()) is not None:
            writer.write(rec)
            done.put(writer.written)
    finally:
        writer.close()
        done.put(None)


def emit(obj: dict) -> None:
    print(json.dumps(obj), flush=True)


def _read_commands(commands: queue.Queue, stream=sys.stdin) -> None:
    for line in stream:
        if not line.strip():
            continue
        try:
            commands.put(parse_command(line))
        except ValueError as e:
            print(f"s2t-worker: {e}", file=sys.stderr)
    commands.put(Quit())


def teleop(bundle: Bundle, task: Task, out: Path, live: Path, previews: Path | None, seed: int = 0, repo_id: str | None = None, device: str = "cuda") -> int:
    """Runs a session from the command line until ``quit`` (or stdin closing); returns episodes written."""
    from .evaluate import write_preview
    from .parallel import body_poses, scene_geoms

    live.mkdir(parents=True, exist_ok=True)
    if previews is not None:
        previews.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")
    jobs, done = ctx.Queue(), ctx.Queue()
    renderer = ctx.Process(target=_render_process, args=(bundle, task, str(out), repo_id or f"local/{task.name}", device, jobs, done), daemon=True)
    renderer.start()
    commands: queue.Queue = queue.Queue()
    threading.Thread(target=_read_commands, args=(commands,), daemon=True).start()
    session = TeleopSession(bundle, task, seed, render=previews is not None, device=device)
    saved = rendered = 0
    wrist = next((c for c in bundle.cameras if c.name == "wrist"), bundle.cameras[0] if bundle.cameras else None)

    def start():
        session.begin()
        m = session.gen.sim.model
        emit({"live": {"slot": 0, "seed": session.seed, "geoms": scene_geoms(m, live)}})
        t = session.target
        emit({"target": {"pos": list(t.pos), "yaw": t.yaw, "tilt": t.tilt}})

    def state():
        emit({"teleop": {"seed": session.seed, "instruction": session.episode.instruction, "frames": session.frames,
                         "success": session.success(), "saved": saved, "rendered": rendered}})

    start()
    dt = 1.0 / task.fps
    next_t = time.monotonic()
    i = 0
    quitting = False
    while not quitting:
        while True:
            try:
                cmd = commands.get_nowait()
            except queue.Empty:
                break
            if isinstance(cmd, (Target, Gripper)):
                session.command(cmd)
            elif isinstance(cmd, Save):
                rec = session.finish(save=True)
                if rec is not None:
                    jobs.put(rec)
                    saved += 1
                emit({"live": {"slot": 0, "seed": rec.seed if rec else session.seed - 1, "success": True}})
                start()
            elif isinstance(cmd, Discard):
                session.finish(save=False)
                start()
            elif isinstance(cmd, Quit):
                quitting = True
        if quitting:
            break
        session.step()
        emit({"live": {"slot": 0, "poses": body_poses(session.gen.sim.data)}})
        while True:
            try:
                n = done.get_nowait()
            except queue.Empty:
                break
            if n is not None:
                rendered = n
        i += 1
        if i % max(1, task.fps // STATE_HZ) == 0:
            state()
        if previews is not None and wrist is not None and i % max(1, task.fps // PREVIEW_HZ) == 0:
            write_preview(previews / "preview.png", {wrist.name: session.gen.renderer.render(wrist)[0]})
        next_t += dt
        lag = next_t - time.monotonic()
        if lag > 0:
            time.sleep(lag)
        elif lag < -0.5:
            next_t = time.monotonic()  # Fell far behind (a slow preview, a busy machine): don't race to catch up.
    jobs.put(None)
    while (n := done.get()) is not None:
        rendered = n
        emit({"teleop": {"seed": session.seed, "frames": 0, "success": False, "saved": saved, "rendered": rendered}})
    renderer.join()
    emit({"dataset": str(Path(out).resolve()), "episodes": rendered})
    return rendered
