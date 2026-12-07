"""Evaluation in simulation: a trained policy drives the arm in randomised episodes of a task, seeing every
camera exactly as the dataset showed it (MuJoCo over the splat) and the joint state in LeRobot's units; in a
shape task, the object's description instead of cameras. An
episode succeeds as soon as the task's success check passes, and fails if time runs out first.

Episodes use seeds from ``EVAL_SEED`` on by default, far from the ones generation uses, so the layouts are
new to the policy. Progress goes to stdout as JSON lines, one per episode, then the success rate; optional
videos show what the policy saw. The videos' folder also keeps the records (``episodes.jsonl``, and
``summary.json`` once every episode has run), so the studio can list the evaluation later. While it runs,
``preview.png`` there holds the latest frame (the cameras side by side) for the studio to show live."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import mujoco
import numpy as np

from . import so101
from .generate import Generator
from .objects.scene import LayoutError
from .tasks import Task, sample

#: How many seeds in a row may be passed over because their objects can't be placed.
MAX_SKIPPED = 20

#: The first evaluation seed; generation starts at 0, so this keeps evaluation layouts out of the data.
EVAL_SEED = 100_000


class Policy(Protocol):
    """Anything that turns observations into joint targets."""

    def reset(self) -> None: ...

    def act(self, observation: dict[str, np.ndarray], instruction: str) -> np.ndarray:
        """Six joint targets in MuJoCo radians, from LeRobot-style observations (``observation.state`` in
        LeRobot units, ``observation.images.<camera>`` as HxWx3 uint8, ``observation.environment_state`` for
        shape tasks)."""
        ...


class LeRobotPolicy:
    """A policy trained with LeRobot, loaded from its ``pretrained_model`` folder with the processors saved
    beside it (normalisation, tokenizer, and the camera renames used in training)."""

    def __init__(self, path: str | Path, device: str = "cuda"):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        path = Path(path)
        cfg = PreTrainedConfig.from_pretrained(path)
        cfg.device = device
        self.device = torch.device(device)
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.policy.to(self.device).eval()
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=path, preprocessor_overrides={"device_processor": {"device": device}}
        )

    def reset(self):
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def act(self, observation, instruction):
        from lerobot.common.control_utils import predict_action

        action = predict_action(
            observation, self.policy, self.device, self.pre, self.post, use_amp=False, task=instruction, robot_type="so_follower"
        )
        return so101.from_lerobot(action.float().cpu().numpy().reshape(-1))


#: How often the live preview is rewritten, in frames.
PREVIEW_EVERY = 5


def side_by_side(images: dict[str, np.ndarray]) -> np.ndarray:
    """The cameras next to each other, cropped to the shortest."""
    h = min(i.shape[0] for i in images.values())
    return np.concatenate([i[:h] for i in images.values()], axis=1)


def write_preview(path: Path, images: dict[str, np.ndarray]):
    """Replaces ``path`` with the frame in one step, so a reader never sees half a file."""
    from PIL import Image

    tmp = path.with_suffix(".tmp")
    Image.fromarray(side_by_side(images)).save(tmp, format="PNG", compress_level=1)
    tmp.replace(path)


@dataclass
class EpisodeResult:
    seed: int
    instruction: str
    success: bool
    seconds: float


def run_episode(gen: Generator, policy: Policy, seed: int, on_frame=None, on_second=None) -> EpisodeResult:
    """One episode of ``gen``'s task driven by ``policy``. ``on_frame(images)`` gets each frame's images, and
    ``on_second(frame, frames)`` is called once per simulated second, since an episode can take minutes."""
    task: Task = gen.task
    rng = np.random.default_rng(seed)
    episode = sample(task, rng)
    gen._reset(episode, rng)
    policy.reset()
    m, d = gen.sim.model, gen.sim.data
    steps = int(task.max_seconds * task.fps)
    for i in range(steps):
        obs = {"observation.state": so101.to_lerobot(d.qpos[gen.arm_qpos])}
        if gen.environment_state is not None and task.observation == "state":
            obs["observation.environment_state"] = gen.environment_state
        images = {}
        if gen.renderer is not None:
            for cam in gen.bundle.cameras:
                images[cam.name] = gen.renderer.render(cam)[0]
                obs[f"observation.images.{cam.name}"] = images[cam.name]
        if on_frame is not None:
            on_frame(images)
        d.ctrl[gen.actuators] = np.asarray(policy.act(obs, episode.instruction), dtype=np.float64)
        for _ in range(gen.substeps):
            mujoco.mj_step(m, d)
        if gen.succeeded(episode):
            return EpisodeResult(seed, episode.instruction, True, (i + 1) / task.fps)
        if on_second is not None and (i + 1) % task.fps == 0:
            on_second(i + 1, steps)
    return EpisodeResult(seed, episode.instruction, False, steps / task.fps)


def write_video(path: Path, frames: list[dict[str, np.ndarray]], fps: int):
    """The cameras side by side, as an H.264 MP4."""
    import av

    if not frames or not frames[0]:
        return
    first = np.concatenate(list(frames[0].values()), axis=1)
    h, w = first.shape[0] // 2 * 2, first.shape[1] // 2 * 2
    with av.open(str(path), "w") as out:
        stream = out.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for f in frames:
            image = np.ascontiguousarray(np.concatenate(list(f.values()), axis=1)[:h, :w])
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(stream.encode())


def evaluate(
    gen: Generator,
    policy: Policy,
    episodes: int,
    seed: int = EVAL_SEED,
    videos: Path | None = None,
    about: dict | None = None,
) -> float:
    """Runs ``episodes`` episodes of ``gen``'s task and scene and returns the success rate, reporting each
    episode as it ends. ``about`` (such as the policy and task paths) goes into the saved summary. Closes
    ``gen``'s renderer when done."""
    task = gen.task
    if videos is not None:
        videos.mkdir(parents=True, exist_ok=True)
    successes = 0
    next_seed = seed
    try:
        for n in range(episodes):
            frames: list[dict[str, np.ndarray]] = []
            def report(frame, total, n=n):
                print(json.dumps({"episode": n, "frame": frame, "frames": total}), flush=True)

            on_frame = None
            if videos is not None:

                def on_frame(images, frames=frames):
                    frames.append(images)
                    if images and len(frames) % PREVIEW_EVERY == 1:
                        write_preview(videos / "preview.png", images)

            # A seed whose objects can't be placed isn't the policy's failure: pass over it to the next one.
            for _ in range(MAX_SKIPPED):
                try:
                    result = run_episode(gen, policy, next_seed, on_frame=on_frame, on_second=report)
                    break
                except LayoutError:
                    next_seed += 1
            else:
                raise LayoutError(f"{MAX_SKIPPED} seeds in a row couldn't be laid out")
            next_seed += 1
            successes += result.success
            record = {
                "episode": n,
                "seed": result.seed,
                "success": result.success,
                "seconds": result.seconds,
                "instruction": result.instruction,
                "succeeded": successes,
                "target": episodes,
            }
            if videos is not None:
                video = videos / f"episode_{n:03d}_{'ok' if result.success else 'fail'}.mp4"
                write_video(video, frames, task.fps)
                record["video"] = str(video.resolve())
                with open(videos / "episodes.jsonl", "a") as log:
                    log.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
    finally:
        if gen.renderer is not None:
            gen.renderer.close()
        if videos is not None:
            (videos / "preview.png").unlink(missing_ok=True)
    rate = successes / max(episodes, 1)
    summary = {"success_rate": rate, "episodes": episodes}
    if videos is not None:
        (videos / "summary.json").write_text(json.dumps({**summary, **(about or {})}, indent=2))
    print(json.dumps(summary), flush=True)
    return rate
