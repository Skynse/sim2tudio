"""vda's training data: a sidecar beside a LeRobot dataset (``<dataset>/vda/``), one ``.npz`` per episode,
written while generation records the episode (the dataset itself is unchanged, so it still plays in the studio
and trains other policies).

Per episode, at every ``stride``-th frame: the object tokens (world positions, features, scores), the context
features, the gripper's pose and jaw opening, and the action chunk that follows, already in the gripper's frame.
``instruction.npy`` caches each instruction's text embedding. Token positions stay in the world here and are made
relative to the gripper when a sample is drawn, so augmentation can move them first."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import so101
from .kinematics import Kinematics, jaw_fraction
from .perception import FrameTokens

#: Action steps predicted per decision, and how many of them run before deciding again.
CHUNK = 16
EXECUTE = 8
#: Every this many frames gets tokens (decisions happen every ``EXECUTE`` frames, so this is plenty).
STRIDE = 2
SIDECAR = "vda"


def state_vector(gripper_rot: np.ndarray, gripper_z: float, jaw: float) -> np.ndarray:
    """What the policy knows about the gripper beyond the tokens' offsets: its jaw opening, its height above the
    desk and which way is up in its frame. None of it changes when the layout slides or turns on the desk."""
    up = gripper_rot.T @ np.array([0.0, 0.0, 1.0])
    return np.array([jaw, gripper_z, *up], np.float32)


STATE_DIM = 5


class EpisodeRecorder:
    """Collects one episode's tokens and joints as it is played, and writes its sidecar file."""

    def __init__(self, stride: int = STRIDE):
        self.stride = stride
        self.q: list[np.ndarray] = []
        self.targets: list[np.ndarray] = []
        self.tokens: dict[int, FrameTokens] = {}

    def wants_tokens(self, frame: int) -> bool:
        return frame % self.stride == 0

    def add(self, q: np.ndarray, target: np.ndarray, tokens: FrameTokens | None):
        """One frame: the joints (MuJoCo radians), the joint targets sent, and the tokens if this frame has them."""
        if tokens is not None:
            self.tokens[len(self.q)] = tokens
        self.q.append(np.asarray(q, np.float64))
        self.targets.append(np.asarray(target, np.float64))

    def write(self, path: Path, instruction: str, kin: Kinematics):
        """Writes the episode, with ``kin`` on the episode's own model (shape tasks compile one per episode)."""
        q, targets = np.array(self.q), np.array(self.targets)
        frames = sorted(self.tokens)
        n = len(q)
        chunks, states, grip_pos, grip_rot = [], [], [], []
        for t in frames:
            ahead = targets[np.minimum(np.arange(t, t + CHUNK), n - 1)]
            chunks.append(kin.encode(q[t], ahead))
            p, r = kin.tip(q[t])
            grip_pos.append(p)
            grip_rot.append(r)
            states.append(state_vector(r, p[2], jaw_fraction(q[t][5])))
        tok = [self.tokens[t] for t in frames]
        np.savez_compressed(
            path,
            frame=np.array(frames),
            position=np.stack([f.tokens.position for f in tok]).astype(np.float32),
            feature=np.stack([f.tokens.feature for f in tok]).astype(np.float16),
            score=np.stack([f.tokens.score for f in tok]).astype(np.float16),
            valid=np.stack([f.tokens.valid for f in tok]),
            context=np.stack([f.context for f in tok]).astype(np.float16),
            gripper_pos=np.array(grip_pos, np.float32),
            gripper_rot=np.array(grip_rot, np.float32),
            state=np.array(states, np.float32),
            chunk=np.array(chunks, np.float32),
            instruction=np.array(instruction),
        )


class TextEncoder:
    """EmbeddingGemma 2 sentence embeddings of instructions (768 numbers, unit length), cached per string."""

    MODEL = "google/embeddinggemma-2"
    DIM = 768

    def __init__(self, device: str = "cpu"):
        self.device = device
        self._model = None
        self.cache: dict[str, np.ndarray] = {}

    def __call__(self, text: str) -> np.ndarray:
        if text not in self.cache:
            if self._model is None:
                import torch
                from sentence_transformers import SentenceTransformer

                self._model = SentenceTransformer(self.MODEL, device=self.device, model_kwargs={"dtype": torch.float32})
            self.cache[text] = self._model.encode([text])[0].astype(np.float32)
        return self.cache[text]


@dataclass
class Episode:
    """One sidecar file loaded."""

    position: np.ndarray
    feature: np.ndarray
    score: np.ndarray
    valid: np.ndarray
    context: np.ndarray
    gripper_pos: np.ndarray
    gripper_rot: np.ndarray
    state: np.ndarray
    chunk: np.ndarray
    instruction: str


def load_episodes(dataset: Path) -> list[Episode]:
    """Every sidecar episode of a dataset, in order."""
    files = sorted((Path(dataset) / SIDECAR).glob("episode_*.npz"))
    if not files:
        raise FileNotFoundError(f"{dataset} has no vda sidecar; generate it with --vda")
    out = []
    for f in files:
        z = np.load(f)
        out.append(Episode(**{k: z[k] for k in Episode.__dataclass_fields__ if k != "instruction"}, instruction=str(z["instruction"])))
    return out


def sidecar_path(dataset: Path, episode: int) -> Path:
    d = Path(dataset) / SIDECAR
    d.mkdir(parents=True, exist_ok=True)
    return d / f"episode_{episode:06d}.npz"


def write_meta(dataset: Path, meta: dict):
    (Path(dataset) / SIDECAR / "meta.json").write_text(json.dumps(meta, indent=1))


def action_targets_from_frame(frame: dict) -> tuple[np.ndarray, np.ndarray]:
    """A recorded LeRobot frame's joints and joint targets, back in MuJoCo radians."""
    return so101.from_lerobot(frame["observation.state"]), so101.from_lerobot(frame["action"])

