"""Trains vda on a dataset's sidecar (``data``). Its own PyTorch loop, reporting like ``train.train``: JSON progress
lines (``{"step", "total", "loss"}``), ``s2t_train.json`` and ``s2t_progress.jsonl`` in the run folder, and the
finished policy (``{"policy": ...}``) where LeRobot's trainer would leave it, so the studio lists vda runs like the
others.

Samples are drawn per token frame. Augmentation is aimed at the real arm: each token's position gets a few
millimetres of noise, the whole frame's offsets a few percent of scale (monocular depth's error is mostly scale),
and some tokens are dropped (occlusion)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ..train import RunRecord, TrainSpec, policy_dir
from .data import TextEncoder, load_episodes
from .model import ModelConfig, Vda

#: Augmentation: per-token position noise (metres), frame scale range, and token drop probability.
POSITION_NOISE = 0.005
SCALE_RANGE = 0.06
TOKEN_DROP = 0.1
CONFIG_FILE = "vda.json"
WEIGHTS_FILE = "model.safetensors"


class Samples:
    """Every token frame of every episode, held in memory, drawn as training batches."""

    def __init__(self, dataset: Path, text: TextEncoder):
        eps = load_episodes(dataset)
        self.position = np.concatenate([e.position for e in eps])
        self.feature = np.concatenate([e.feature for e in eps])
        self.score = np.concatenate([e.score for e in eps]).astype(np.float32)
        self.valid = np.concatenate([e.valid for e in eps])
        self.context = np.concatenate([e.context for e in eps])
        self.gripper_pos = np.concatenate([e.gripper_pos for e in eps])
        self.gripper_rot = np.concatenate([e.gripper_rot for e in eps])
        self.state = np.concatenate([e.state for e in eps])
        self.chunk = np.concatenate([e.chunk for e in eps])
        instructions = sorted({e.instruction for e in eps})
        self.texts = {s: text(s) for s in instructions}
        self.text = np.stack([self.texts[e.instruction] for e in eps for _ in range(len(e.chunk))])
        flat = self.chunk.reshape(-1, self.chunk.shape[-1])
        self.mean, self.std = flat.mean(0), flat.std(0) + 1e-3
        self.episodes = len(eps)

    def __len__(self):
        return len(self.chunk)

    def batch(self, idx: np.ndarray, rng: np.random.Generator, augment: bool = True) -> dict[str, np.ndarray]:
        pos = self.position[idx].astype(np.float64)
        gp, gr = self.gripper_pos[idx], self.gripper_rot[idx]
        offset = np.einsum("bki,bij->bkj", pos - gp[:, None], gr)
        valid = self.valid[idx].copy()
        if augment:
            offset = offset * rng.uniform(1 - SCALE_RANGE, 1 + SCALE_RANGE, (len(idx), 1, 1))
            offset = offset + rng.normal(0, POSITION_NOISE, offset.shape)
            valid &= rng.random(valid.shape) > TOKEN_DROP
        return {
            "offset": offset.astype(np.float32),
            "feature": self.feature[idx].astype(np.float32),
            "score": self.score[idx],
            "valid": valid,
            "context": self.context[idx].astype(np.float32),
            "state": self.state[idx],
            "text": self.text[idx],
            "action": ((self.chunk[idx] - self.mean) / self.std).astype(np.float32),
        }


def to_torch(b: dict[str, np.ndarray], device):
    import torch

    return {k: torch.from_numpy(v).to(device, non_blocking=True) for k, v in b.items()}


def save(model, samples: Samples, folder: Path):
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, folder / WEIGHTS_FILE)
    about = {
        "type": "vda",
        "model": model.describe(),
        "action_mean": samples.mean.tolist(),
        "action_std": samples.std.tolist(),
        "texts": {k: v.tolist() for k, v in samples.texts.items()},
    }
    (folder / CONFIG_FILE).write_text(json.dumps(about))


def train(spec: TrainSpec, batch_size: int = 128, lr: float = 3e-4, seed: int = 0) -> int:
    import torch

    if spec.out.exists():
        print(f"s2t-worker: {spec.out} already exists; pick a new folder", file=sys.stderr)
        return 1
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    samples = Samples(spec.dataset, TextEncoder())
    print(f"s2t-worker: vda: {len(samples)} samples from {samples.episodes} episodes", file=sys.stderr)
    device = torch.device(spec.device)
    cameras = samples.context.shape[1]
    model = Vda(ModelConfig(cameras=cameras)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = min(500, spec.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, warmup)) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / max(1, spec.steps))))
    )
    spec.out.mkdir(parents=True)
    record = RunRecord(spec)
    record.add()
    model.train()
    running = []
    for step in range(1, spec.steps + 1):
        idx = rng.integers(0, len(samples), batch_size)
        loss = model.loss(to_torch(samples.batch(idx, rng), device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        if step % spec.log_freq == 0 or step == spec.steps:
            r = {"step": step, "total": spec.steps, "loss": float(np.mean(running))}
            running.clear()
            print(json.dumps(r), flush=True)
            record.add(r)
        if step % spec.save_freq == 0 and step != spec.steps:
            save(model, samples, spec.out / "checkpoints" / f"{step:06d}" / "pretrained_model")
    save(model, samples, policy_dir(spec.out))
    print(json.dumps({"policy": str(policy_dir(spec.out).resolve())}), flush=True)
    return 0
