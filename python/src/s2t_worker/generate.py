"""Demonstration generation: randomised episodes of a task, run by its scripted expert in MuJoCo, rendered
through the scene's cameras (MuJoCo composited over the splat) and written as a LeRobot dataset. Only
episodes that pass the task's success check are kept.

Progress goes to stdout as JSON lines (``{"episode": 3, "success": true, ...}``) for the studio's Jobs
panel; logs go to stderr."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import so101
from .bundle import Bundle
from .expert import PickPlaceExpert, ready_pose
from .render import PolicyRenderer
from .tasks import Episode, Task, sample

#: Physics steps per control frame are chosen so frames are exactly 1/fps apart, near this timestep.
TARGET_TIMESTEP = 0.002
#: The smallest frame (width, height) handed to the GPU's video encoder, with a margin over NVENC's limits.
NVENC_MIN = (160, 64)
#: A placed object counts as resting below this height above its half size.
REST_TOLERANCE = 0.01


@dataclass
class Result:
    success: bool
    frames: int
    instruction: str
    seed: int


def features(bundle: Bundle) -> dict:
    """The LeRobot features: joint state and action in LeRobot units, one video per camera."""
    out = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": so101.FEATURE_NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": so101.FEATURE_NAMES},
    }
    for cam in bundle.cameras:
        out[f"observation.images.{cam.name}"] = {
            "dtype": "video",
            "shape": (cam.height, cam.width, 3),
            "names": ["height", "width", "channels"],
        }
    return out


class Generator:
    """Runs episodes of one task on one scene."""

    def __init__(self, bundle: Bundle, task: Task, device: str = "cuda", render: bool = True):
        self.bundle, self.task = bundle, task
        self.renderer = PolicyRenderer(bundle, device=device) if render else None
        if self.renderer is not None:
            self.sim = self.renderer.sim
        else:
            from .sim import Sim

            self.sim = Sim(bundle.mjcf, None)
        m = self.sim.model
        self.substeps = max(1, round(1.0 / (task.fps * TARGET_TIMESTEP)))
        m.opt.timestep = 1.0 / (task.fps * self.substeps)
        try:
            self.body = m.body(task.object).id
        except KeyError:
            raise ValueError(f"the scene has no dynamic object called {task.object!r}") from None
        joint = m.body_jntadr[self.body]
        if joint < 0 or m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{task.object!r} must be a dynamic collider (a free body) to be picked")
        self.obj_qpos = m.jnt_qposadr[joint]
        self.geoms = np.flatnonzero(m.geom_bodyid == self.body)
        self.arm_qpos = np.array([m.jnt_qposadr[m.joint(j).id] for j in so101.JOINTS])
        self.actuators = np.array([m.actuator(j).id for j in so101.JOINTS])
        self.expert = PickPlaceExpert(m, task.object, place=task.expert == "pick_place")
        self.ready = ready_pose(m)

    def _reset(self, episode: Episode, rng: np.random.Generator):
        m, d = self.sim.model, self.sim.data
        mujoco.mj_resetData(m, d)
        q = np.append(self.ready + rng.normal(0, 0.03, 5), so101.GRIPPER_OPEN)
        d.qpos[self.arm_qpos] = q
        d.ctrl[self.actuators] = q
        z = self.expert.half_height + 0.001
        yaw = episode.object_yaw
        d.qpos[self.obj_qpos : self.obj_qpos + 7] = [*episode.object_xy, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        if episode.color is not None:
            m.geom_rgba[self.geoms, :3] = episode.color
        mujoco.mj_forward(m, d)
        # Let the object settle onto the table before the expert looks at it.
        for _ in range(int(0.2 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        self.start_z = float(d.xpos[self.body][2])
        self.expert.reset(d, episode)

    def succeeded(self, episode: Episode) -> bool:
        d = self.sim.data
        pos = d.xpos[self.body]
        if self.task.success == "lifted":
            return bool(pos[2] - self.start_z >= self.task.lift_height)
        resting = pos[2] <= self.expert.half_height + REST_TOLERANCE
        return bool(resting and episode.target.contains(pos[:2], margin=0.03))

    def run(self, seed: int, on_frame=None) -> Result:
        """Runs one episode. ``on_frame(frame_dict)`` gets each frame (state, action and images) as recorded."""
        rng = np.random.default_rng(seed)
        episode = sample(self.task, rng)
        self._reset(episode, rng)
        m, d = self.sim.model, self.sim.data
        dt = 1.0 / self.task.fps
        n = int(min(self.expert.duration, self.task.max_seconds) * self.task.fps)
        for i in range(n):
            action = self.expert.act(i * dt, dt)
            if on_frame is not None:
                frame = {
                    "observation.state": so101.to_lerobot(d.qpos[self.arm_qpos]),
                    "action": so101.to_lerobot(action),
                    "task": episode.instruction,
                }
                for cam in self.bundle.cameras:
                    rgb, _ = self.renderer.render(cam)
                    frame[f"observation.images.{cam.name}"] = rgb
                on_frame(frame)
            d.ctrl[self.actuators] = action
            for _ in range(self.substeps):
                mujoco.mj_step(m, d)
        return Result(self.succeeded(episode), n, episode.instruction, seed)


def generate(bundle: Bundle, task: Task, out: Path, episodes: int, repo_id: str, seed: int = 0, device: str = "cuda", max_attempts: int | None = None) -> int:
    """Writes ``episodes`` successful episodes to a LeRobot dataset at ``out``. Returns how many it kept."""
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    gen = Generator(bundle, task, device=device)
    # Frames are encoded as they arrive (no PNGs on disk in between), on the GPU's video encoder when there is
    # one ("auto" falls back to the software AV1 encoder). LeRobot keys every 2nd frame for fast random access
    # in training, which NVENC only accepts without B-frames.
    # NVENC also refuses frames smaller than about 145 x 49, so tiny cameras use the software encoder.
    small = any(c.width < NVENC_MIN[0] or c.height < NVENC_MIN[1] for c in bundle.cameras)
    encoder = RGBEncoderConfig(vcodec="libsvtav1" if small else "auto")
    if encoder.vcodec.endswith("_nvenc"):
        encoder.extra_options["bf"] = 0
    dataset = LeRobotDataset.create(
        repo_id=repo_id,
        fps=task.fps,
        features=features(bundle),
        root=out,
        robot_type="so_follower",
        use_videos=True,
        rgb_encoder=encoder,
        streaming_encoding=True,
    )
    kept, attempt = 0, 0
    max_attempts = max_attempts or episodes * 3
    try:
        while kept < episodes and attempt < max_attempts:
            frames: list[dict] = []
            result = gen.run(seed + attempt, on_frame=frames.append)
            attempt += 1
            if result.success:
                for f in frames:
                    dataset.add_frame(f)
                dataset.save_episode()
                kept += 1
            print(json.dumps({"episode": attempt - 1, "seed": result.seed, "success": result.success, "kept": kept, "target": episodes, "instruction": result.instruction}), flush=True)
    finally:
        dataset.finalize()
        if gen.renderer is not None:
            gen.renderer.close()
    if kept < episodes:
        print(f"s2t-worker: only {kept} of {attempt} episodes succeeded", file=sys.stderr)
    return kept
