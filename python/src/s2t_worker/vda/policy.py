"""A trained vda policy as the worker runs it: in sim evaluation (the ``evaluate.Policy`` protocol) and on the real
arm. Every ``EXECUTE`` frames it looks again (perception on the current images), samples a chunk of gripper
poses relative to where the gripper is then, and IK follows them frame by frame."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..render import PolicyRenderer
from .data import EXECUTE, TextEncoder, state_vector
from .kinematics import Kinematics, jaw_fraction
from .model import ModelConfig, Vda
from .perception import Encoders, Perception
from .scene import camera_views
from .train import CONFIG_FILE, WEIGHTS_FILE


def is_vda(path: str | Path) -> bool:
    """Whether ``path`` holds a vda policy (rather than a LeRobot one)."""
    return (Path(path) / CONFIG_FILE).is_file()


class VdaPolicy:
    """Joint targets from camera images and the arm's joints. ``renderer`` supplies the scene geometry perception
    needs (camera poses, the splat's depth, the robot drawn at the arm's joints); its state must be the arm's."""

    def __init__(self, path: str | Path, renderer: PolicyRenderer, device: str = "cuda", fps: int = 30, encoders: Encoders | None = None):
        import torch
        from safetensors.torch import load_file

        path = Path(path)
        about = json.loads((path / CONFIG_FILE).read_text())
        cfg = about["model"]
        cfg["frequencies"] = tuple(cfg["frequencies"])
        self.model = Vda(ModelConfig(**cfg))
        self.model.load_state_dict(load_file(path / WEIGHTS_FILE))
        self.device = torch.device(device)
        self.model.to(self.device).eval()
        self.mean, self.std = np.array(about["action_mean"]), np.array(about["action_std"])
        self.text = TextEncoder()
        self.text.cache.update({k: np.array(v, np.float32) for k, v in about["texts"].items()})
        self.renderer = renderer
        self.perception = Perception(encoders or Encoders(device))
        self.kin = Kinematics(renderer.sim.model)
        self.dt = 1.0 / fps
        self.reset()

    def reset(self):
        self.plan: list[tuple[np.ndarray, np.ndarray, float]] = []
        self.step = 0
        self.last_tokens = None

    def _decide(self, q: np.ndarray, images: dict[str, np.ndarray], instruction: str):
        import torch

        if self.kin.model is not self.renderer.sim.model:
            # Shape and library tasks compile a new model each episode.
            self.kin = Kinematics(self.renderer.sim.model)
        frame = self.perception(camera_views(self.renderer, images))
        self.last_tokens = frame
        t = frame.tokens
        p, r = self.kin.tip(q)
        offset = (t.position - p) @ r
        batch = {
            "offset": offset[None].astype(np.float32),
            "feature": t.feature[None].astype(np.float32),
            "score": t.score[None].astype(np.float32),
            "valid": t.valid[None],
            "context": frame.context[None].astype(np.float32),
            "state": state_vector(r, p[2], jaw_fraction(q[5]))[None],
            "text": self.text(instruction)[None],
        }
        b = {k: torch.from_numpy(v).to(self.device) for k, v in batch.items()}
        chunk = self.model.sample(b)[0].cpu().numpy() * self.std + self.mean
        self.plan = [self.kin.decode(q, a) for a in chunk[:EXECUTE]]
        self.kin.reset_ik(q)

    def act(self, observation: dict, instruction: str) -> np.ndarray:
        from .. import so101

        q = so101.from_lerobot(observation["observation.state"])
        if not self.plan:
            images = {k.removeprefix("observation.images."): v for k, v in observation.items() if k.startswith("observation.images.")}
            self._decide(q, images, instruction)
        position, rotation, gripper = self.plan.pop(0)
        return self.kin.solve(position, rotation, gripper, self.dt)
