"""In-context vda: a policy prompted with a demonstration instead of trained per task. It sees the current frame's
object tokens and a demonstration's keyframes (their tokens, and the move the gripper made from each one to the
next) and outputs the next chunk of gripper moves, relative to the gripper as everywhere in vda. Trained on
pseudo-tasks (``pseudo``): pairs of playings of one made-up task in different layouts, one shown as the
demonstration and the other to act in, so the weights learn to follow demonstrations rather than any one skill.

Data is packed from the generator's task files into memory-mapped arrays (``pack``) so training reads only the
frames it samples."""

from __future__ import annotations

import json
import math
import queue
import sys
import threading
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .data import CHUNK, STATE_DIM
from .kinematics import ACTION_DIM, rot6d

#: Keyframes kept from a demonstration, and demonstrations shown at most.
KEYFRAMES = 10
MAX_DEMOS = 2
#: Packed-frame lags (at 6 Hz: 0.5 s, 1.0 s, 2.0 s ago) and matching DemoPolicy decision lags (at ~3.75 Hz:
#: 0.53 s, 1.07 s, 2.13 s ago) used when short-term token history is enabled.
HISTORY_LAGS = (3, 6, 12)
POLICY_HISTORY_LAGS = (2, 4, 8)
#: A demonstration keyframe's move to the next one: translation and rotation in its gripper frame, jaw after,
#: jaw before, and how far through the demonstration it is.
STEP_DIM = ACTION_DIM + 2
FRAME_KEYS = ("position", "feature", "score", "valid", "context", "gripper_pos", "gripper_rot", "state", "chunk", "jaw")


# ---------------------------------------------------------------------------------------------------- data


def pack(sources: list[Path], out: Path) -> int:
    """Concatenates every ``task_*.npz`` under ``sources`` into ``out/*.npy`` (memory-mappable), with
    ``out/index.json`` saying where each task's playings start and end and which are clean."""
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(f for s in sources for f in Path(s).glob("task_*.npz"))
    writers, index, n = {}, [], 0
    for f in files:
        try:
            z = np.load(f)
            frames = len(z["step"])
            _ = z["clean"], z["family"]
        except Exception:  # still being written
            continue
        for k in FRAME_KEYS:
            a = z[k]
            if k not in writers:
                writers[k] = open(out / f"{k}.bin", "wb")
                (out / f"{k}.json").write_text(json.dumps({"dtype": str(a.dtype), "shape": list(a.shape[1:])}))
            writers[k].write(np.ascontiguousarray(a).tobytes())
        playing = z["playing"]
        spans = [[int(n + np.flatnonzero(playing == p)[0]), int(n + np.flatnonzero(playing == p)[-1] + 1)] for p in range(len(z["clean"]))]
        group = f"{f.parent}/{int(z['group'])}" if "group" in z.files else None
        index.append({"file": f.name, "family": str(z["family"]), "playings": spans, "clean": z["clean"].tolist(), "group": group})
        n += frames
    for w in writers.values():
        w.close()
    (out / "index.json").write_text(json.dumps({"frames": n, "tasks": index}))
    return n


#: Every this many-th task of a packed set is held out of training (``Packed(split="val")``).
VAL_EVERY = 20


class Packed:
    """A packed set of pseudo-tasks, memory-mapped. ``split`` keeps every task (None), the training tasks
    ("train") or the held-out ones ("val": every ``VAL_EVERY``-th)."""

    def __init__(self, folder: Path, families=None, split: str | None = None):
        meta = json.loads((folder / "index.json").read_text())
        self.frames = meta["frames"]
        keep = {None: lambda i: True, "train": lambda i: i % VAL_EVERY != 0, "val": lambda i: i % VAL_EVERY == 0}[split]
        # Siblings stay on the same side of the split: they share their objects and layouts.
        unit: dict = {}
        number = [unit.setdefault(t.get("group") or i, len(unit)) for i, t in enumerate(meta["tasks"])]
        self.tasks = [t for i, t in enumerate(meta["tasks"]) if keep(number[i]) and (families is None or t["family"] in families)]
        self.a = {}
        for k in FRAME_KEYS:
            info = json.loads((folder / f"{k}.json").read_text())
            self.a[k] = np.memmap(folder / f"{k}.bin", dtype=info["dtype"], mode="r", shape=(self.frames, *info["shape"]))
        self.cameras = self.a["context"].shape[1]
        self.feature_dim = self.a["feature"].shape[-1]


def keyframes(jaw: np.ndarray, n: int = KEYFRAMES) -> np.ndarray:
    """``n`` frame indices into a playing of ``len(jaw)`` frames: evenly spread, with the frames where the jaws
    open or close swapped in, since those are the moments a demonstration is about."""
    count = len(jaw)
    picks = np.linspace(0, count - 1, n).round().astype(int)
    changes = np.flatnonzero(np.abs(np.diff(jaw)) > 0.15)
    for c in changes:
        for idx in (c, c + 1):
            j = np.argmin(np.abs(picks - idx))
            picks[j] = idx
    return np.sort(picks)


def demo_steps(pos: np.ndarray, rot: np.ndarray, jaw: np.ndarray) -> np.ndarray:
    """The move from each keyframe to the next (the last stays put), in the keyframe's own gripper frame."""
    n = len(pos)
    out = np.zeros((n, STEP_DIM), np.float32)
    for i in range(n):
        j = min(i + 1, n - 1)
        out[i, :3] = rot[i].T @ (pos[j] - pos[i])
        out[i, 3:9] = rot6d(rot[i].T @ rot[j])
        out[i, 9] = jaw[j]
        out[i, 10] = jaw[i]
        out[i, 11] = i / max(n - 1, 1)
    return out


def frame_inputs(a: dict, idx: np.ndarray, local: bool = False) -> dict[str, np.ndarray]:
    """Model inputs for frames ``idx`` (any shape) of arrays ``a``: token offsets in each frame's gripper frame.
    When ``local`` is True, ``position`` is already in the wrist camera's gripper-local frame (e.g. from DA3)."""
    flat = np.asarray(idx).reshape(-1)
    order = np.argsort(flat)
    keys = ("position", "feature", "score", "valid", "context", "state") if local else ("position", "feature", "score", "valid", "context", "gripper_pos", "gripper_rot", "state")
    take = {k: np.asarray(a[k][flat[order]]) for k in keys}
    inv = np.empty_like(order)
    inv[order] = np.arange(len(order))
    take = {k: v[inv] for k, v in take.items()}
    offset = take["position"] if local else np.einsum("nki,nij->nkj", take["position"] - take["gripper_pos"][:, None], take["gripper_rot"])
    shape = np.shape(idx)
    return {
        "offset": offset.astype(np.float32).reshape(*shape, *offset.shape[1:]),
        "feature": take["feature"].astype(np.float32).reshape(*shape, *take["feature"].shape[1:]),
        "score": take["score"].astype(np.float32).reshape(*shape, -1),
        "valid": take["valid"].reshape(*shape, -1),
        "context": take["context"].astype(np.float32).reshape(*shape, *take["context"].shape[1:]),
        "state": take["state"].astype(np.float32).reshape(*shape, -1),
    }


class Sampler:
    """Training examples: a task, one or two clean playings as demonstrations, and a frame of another playing
    to act in, labelled with that frame's chunk."""

    def __init__(self, data: Packed, rng: np.random.Generator, history_lags: tuple[int, ...] = (), local_positions: bool = False):
        self.d, self.rng = data, rng
        self.history_lags = tuple(history_lags)
        self.local_positions = local_positions
        self.tasks = [t for t in data.tasks if len(t["playings"]) >= 2 and any(t["clean"])]
        chunk = np.asarray(data.a["chunk"][:: max(1, data.frames // 20000)]).reshape(-1, ACTION_DIM)
        self.mean, self.std = chunk.mean(0), chunk.std(0) + 1e-3
        self.groups: dict[str, list[dict]] = {}
        for t in self.tasks:
            if t.get("group") is not None:
                self.groups.setdefault(t["group"], []).append(t)
        #: The last batch's rows: (task, demonstration playings).
        self.rows: list[tuple[dict, list[int]]] = []

    def demo(self, span) -> tuple[np.ndarray, np.ndarray]:
        a = self.d.a
        frames = np.arange(*span)
        jaw = np.asarray(a["jaw"][span[0] : span[1]])
        keys = frames[keyframes(jaw)]
        steps = demo_steps(np.asarray(a["gripper_pos"][keys]), np.asarray(a["gripper_rot"][keys]), np.asarray(a["jaw"][keys]))
        return keys, steps

    def sibling_demos(self) -> dict[str, np.ndarray] | None:
        """The last batch's demonstrations swapped for a sibling task's playings in the same settings (same
        objects, layouts and cameras; only the task differs), or None when no row has a sibling."""
        n = len(self.rows)
        demo_idx = np.zeros((n, MAX_DEMOS, KEYFRAMES), np.int64)
        steps = np.zeros((n, MAX_DEMOS, KEYFRAMES, STEP_DIM), np.float32)
        present = np.zeros((n, MAX_DEMOS), bool)
        found = np.zeros(n, bool)
        for b, (t, demos) in enumerate(self.rows):
            others = [o for o in self.groups.get(t.get("group"), []) if o is not t and len(o["playings"]) == len(t["playings"])]
            if not others:
                continue
            o = others[int(self.rng.integers(len(others)))]
            found[b] = True
            for j, p in enumerate(demos):
                demo_idx[b, j], steps[b, j] = self.demo(o["playings"][p])
                present[b, j] = True
        if not found.any():
            return None
        dem = frame_inputs(self.d.a, demo_idx, local=self.local_positions)
        out = {f"demo_{k}": v for k, v in dem.items()}
        out.update({"demo_step": steps, "demo_present": present, "found": found})
        return out

    def batch(self, n: int, augment: bool = True) -> dict[str, np.ndarray]:
        rng, a = self.rng, self.d.a
        self.rows = []
        demo_idx = np.zeros((n, MAX_DEMOS, KEYFRAMES), np.int64)
        steps = np.zeros((n, MAX_DEMOS, KEYFRAMES, STEP_DIM), np.float32)
        demo_present = np.zeros((n, MAX_DEMOS), bool)
        query = np.zeros(n, np.int64)
        q_start = np.zeros(n, np.int64)
        for b in range(n):
            t = self.tasks[rng.integers(len(self.tasks))]
            clean = [i for i, c in enumerate(t["clean"]) if c]
            k = 1 if len(clean) < 2 or len(t["playings"]) < 3 or rng.random() < 0.5 else 2
            demos = list(rng.choice(clean, size=k, replace=False))
            rest = [i for i in range(len(t["playings"])) if i not in demos]
            q = t["playings"][int(rng.choice(rest))]
            q_start[b] = q[0]
            query[b] = rng.integers(q[0], q[1])
            self.rows.append((t, [int(p) for p in demos]))
            for j, p in enumerate(demos):
                demo_idx[b, j], steps[b, j] = self.demo(t["playings"][p])
                demo_present[b, j] = True
        cur = frame_inputs(a, query, local=self.local_positions)
        dem = frame_inputs(a, demo_idx, local=self.local_positions)
        hist = None
        if self.history_lags:
            lags = np.asarray(self.history_lags, np.int64)[None, :]
            raw = query[:, None] - lags
            hist_present = raw >= q_start[:, None]
            hist_idx = np.maximum(raw, q_start[:, None])
            flat_h = hist_idx.reshape(-1)
            order = np.argsort(flat_h)
            inv = np.empty_like(order)
            inv[order] = np.arange(len(order))
            take_h = {k: np.asarray(a[k][flat_h[order]])[inv] for k in ("position", "feature", "score", "valid")}
            hshape = hist_idx.shape
            hpos = take_h["position"].reshape(*hshape, *take_h["position"].shape[1:])
            if self.local_positions:
                hoff = hpos.astype(np.float32)
            else:
                q_ord = np.argsort(query)
                q_inv = np.empty_like(q_ord)
                q_inv[q_ord] = np.arange(len(q_ord))
                gpos = np.asarray(a["gripper_pos"][query[q_ord]])[q_inv]
                grot = np.asarray(a["gripper_rot"][query[q_ord]])[q_inv]
                # Past tokens transformed into the CURRENT gripper frame (exact 3D offset for static objects).
                hoff = np.einsum("nhki,nij->nhkj", hpos - gpos[:, None, None], grot).astype(np.float32)
            hist = {
                "offset": hoff,
                "feature": take_h["feature"].astype(np.float32).reshape(*hshape, *take_h["feature"].shape[1:]),
                "score": take_h["score"].astype(np.float32).reshape(*hshape, -1),
                "valid": take_h["valid"].reshape(*hshape, -1) & hist_present[:, :, None],
                "present": hist_present,
            }
        if augment:
            for x in (cur, dem, *((hist,) if hist is not None else ())):
                x["offset"] = x["offset"] * rng.uniform(0.98, 1.02, (*x["offset"].shape[:-2], 1, 1)).astype(np.float32)
                x["offset"] = x["offset"] + rng.normal(0, 0.005, x["offset"].shape).astype(np.float32)
                x["valid"] = x["valid"] & (rng.random(x["valid"].shape) > 0.1)
        chunk = (np.asarray(a["chunk"][np.sort(query)])[np.argsort(np.argsort(query))] - self.mean) / self.std
        out = {f"cur_{k}": v for k, v in cur.items()}
        out.update({f"demo_{k}": v for k, v in dem.items()})
        if hist is not None:
            out.update({f"hist_{k}": v for k, v in hist.items()})
        out.update({"demo_step": steps, "demo_present": demo_present, "action": chunk.astype(np.float32)})
        return out


# --------------------------------------------------------------------------------------------------- model


@dataclass(frozen=True)
class IclConfig:
    feature_dim: int = 384
    cameras: int = 2
    width: int = 256
    frame_layers: int = 2
    layers: int = 6
    heads: int = 8
    latents: int = 6
    frequencies: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
    chunk: int = CHUNK
    action_dim: int = ACTION_DIM
    flow_steps: int = 10
    #: The main transformer sees every token of the current frame, not just its pooled latents: the pooled
    #: summary lost the exact offsets of the object to act on.
    direct_current: bool = False
    #: How many output tokens of the main transformer feed the action head.
    readouts: int = 1
    #: Each demonstration keyframe also hands this many of its tokens, the ones nearest the gripper, straight to
    #: the main transformer, so it can match the object the demonstration handled with one in the current frame.
    demo_tokens: int = 0
    #: What the head predicts: "velocity" (flow matching, noise to chunk), "action" (flow matching towards the
    #: predicted clean chunk) or "regression" (the chunk straight from the observation and demonstration, one
    #: answer, no noise). On 20 training tasks neither flow form beat standing still; regression fitted them.
    #: "residual" keeps the regression head and adds a flow head that generates the rest of the chunk (truth minus
    #: the regression's answer): it can't ignore the observation and demonstration, because the regression
    #: answer it builds on already carries them, and it starts as good as the regression alone.
    predict: str = "velocity"
    #: Action head architecture: "mlp" (4-layer concat MLP, used by older checkpoints and regression) or "adaln"
    #: (AdaLN-Zero ResMLP with a direct conditioning residual so the encoder gets full gradient from step 1).
    head: str = "mlp"
    #: Width and residual-block depth of the AdaLN action head.
    head_width: int = 512
    head_blocks: int = 3
    #: Stratified flow-matching (t, noise) samples drawn per encoded batch item.
    flow_samples: int = 1
    #: Beta(1, time_beta) exponent for flow time t: 1.0 is uniform, 1.5 shifts weight toward noisy t=0.
    time_beta: float = 1.0
    #: Minimum relative token score (share of each frame's strongest valid token) to keep a token valid;
    #: 0 keeps all tokens. Filters low-score bare-desk noise from already-packed datasets.
    min_token_score: float = 0.0
    #: Number of past-frame token snapshots (transformed into the current gripper frame) fed to the main
    #: transformer so the policy remembers objects that slip out of the wrist camera's FOV during descent.
    history: int = 0
    #: Nearest valid tokens kept per history snapshot.
    history_tokens: int = 16
    #: Perception backend that produced the tokens: "splat" (DINOv2 + Depth Anything V2 + splat depth) or "da3"
    #: (uncalibrated multi-view DA3-SMALL lifted to metric world coordinates via FK desk-plane scaling).
    perception: str = "splat"
    #: True only for legacy unscaled local-frame DA3 checkpoints (v10_pilot); metric DA3 ("perception='da3'")
    #: outputs true world metres and keeps local_positions=False so cur, demo, and history all use exact FK.
    local_positions: bool = False


def build(config: IclConfig):
    import torch
    from torch import nn

    def fourier(x, freqs):
        a = x[..., None] * freqs
        return torch.cat([x, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], -1)

    def block(w, heads, layers):
        layer = nn.TransformerEncoderLayer(w, heads, 4 * w, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        return nn.TransformerEncoder(layer, layers)

    class FrameEncoder(nn.Module):
        """A frame's tokens, state and context, pooled into a few latents by learned queries."""

        def __init__(self, c: IclConfig):
            super().__init__()
            w = c.width
            self.register_buffer("freqs", torch.tensor(c.frequencies))
            self.feature = nn.Linear(c.feature_dim, w)
            self.position = nn.Sequential(nn.Linear(3 + 6 * len(c.frequencies), w), nn.GELU(), nn.Linear(w, w))
            self.score = nn.Linear(1, w)
            self.context = nn.Linear(c.feature_dim, w)
            self.camera = nn.Parameter(torch.zeros(c.cameras, w))
            self.state = nn.Sequential(nn.Linear(STATE_DIM, w), nn.GELU(), nn.Linear(w, w))
            self.kind = nn.Parameter(torch.randn(3, w) * 0.02)
            self.encoder = block(w, c.heads, c.frame_layers)
            self.queries = nn.Parameter(torch.randn(c.latents, w) * 0.02)
            self.pool = nn.MultiheadAttention(w, c.heads, batch_first=True)
            self.norm = nn.LayerNorm(w)

        def forward(self, f, tokens: bool = False):
            k = self.kind
            obj = self.feature(f["feature"]) + self.position(fourier(f["offset"], self.freqs)) + self.score(torch.log1p(f["score"])[..., None]) + k[0]
            ctx = self.context(f["context"]) + self.camera + k[1]
            st = (self.state(f["state"]) + k[2])[:, None]
            seq = torch.cat([st, ctx, obj], 1)
            n = seq.shape[0]
            pad = torch.cat([torch.zeros(n, 1 + ctx.shape[1], dtype=torch.bool, device=seq.device), ~f["valid"]], 1)
            h = self.encoder(seq, src_key_padding_mask=pad)
            q = self.queries.expand(n, -1, -1)
            pooled, _ = self.pool(q, h, h, key_padding_mask=pad)
            pooled = self.norm(pooled + q)
            return (pooled, h, pad) if tokens else pooled

    class AdaLNBlock(nn.Module):
        """A residual MLP block modulated by conditioning and flow time via zero-initialized AdaLN."""

        def __init__(self, d: int):
            super().__init__()
            self.norm = nn.LayerNorm(d, elementwise_affine=False)
            self.mlp = nn.Sequential(nn.Linear(d, d * 2), nn.SiLU(), nn.Linear(d * 2, d))
            self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, d * 3))
            nn.init.zeros_(self.ada[-1].weight)
            nn.init.zeros_(self.ada[-1].bias)

        def forward(self, h, c):
            shift, scale, gate = self.ada(c).chunk(3, dim=-1)
            return h + gate * self.mlp(self.norm(h) * (1 + scale) + shift)

    class AdaLNHead(nn.Module):
        """Flow action head with a direct conditioning residual (h = x_in(x) + c_in(cond)) so the encoder
        receives full-strength gradient from step 1, followed by AdaLN-Zero residual blocks."""

        def __init__(self, cond_dim: int, flat: int, d: int = 512, blocks: int = 3):
            super().__init__()
            self.x_in = nn.Linear(flat, d)
            self.c_in = nn.Sequential(nn.Linear(cond_dim, d), nn.SiLU(), nn.Linear(d, d))
            self.t_in = nn.Sequential(nn.Linear(64, d), nn.SiLU(), nn.Linear(d, d))
            self.blocks = nn.ModuleList([AdaLNBlock(d) for _ in range(blocks)])
            self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
            self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, d * 2))
            self.out = nn.Linear(d, flat)
            nn.init.zeros_(self.final_ada[-1].weight)
            nn.init.zeros_(self.final_ada[-1].bias)

        def forward(self, x, t_emb, cond):
            c_feat = self.c_in(cond)
            h = self.x_in(x.flatten(1)) + c_feat
            c = c_feat + self.t_in(t_emb)
            for b in self.blocks:
                h = b(h, c)
            shift, scale = self.final_ada(c).chunk(2, dim=-1)
            return self.out(self.final_norm(h) * (1 + scale) + shift).view_as(x)

    class DemoVda(nn.Module):
        def __init__(self, c: IclConfig):
            super().__init__()
            self.config = c
            w = c.width
            self.frames = FrameEncoder(c)
            self.step = nn.Sequential(nn.Linear(STEP_DIM, w), nn.GELU(), nn.Linear(w, w))
            self.keyframe = nn.Parameter(torch.randn(KEYFRAMES, w) * 0.02)
            self.demo = nn.Parameter(torch.randn(MAX_DEMOS, w) * 0.02)
            self.role = nn.Parameter(torch.randn(3, w) * 0.02)  # query, current, demonstration
            self.query = nn.Parameter(torch.randn(1, c.readouts, w) * 0.02)
            if c.history > 0:
                self.history_age = nn.Parameter(torch.randn(c.history, w) * 0.02)
            self.encoder = block(w, c.heads, c.layers)
            self.norm = nn.LayerNorm(w)
            flat = c.chunk * c.action_dim
            if c.head == "adaln":
                self.head = AdaLNHead(c.readouts * w, flat, d=c.head_width, blocks=c.head_blocks)
            else:
                self.head = nn.Sequential(nn.Linear(flat + c.readouts * w + 64, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, flat))
            if c.predict == "residual":
                # Sees the noisy residual, the conditioning, the time and the regression's answer. Its last layer
                # starts at zero, so a model warm-started from a regression one samples exactly that answer.
                self.flow = nn.Sequential(nn.Linear(2 * flat + c.readouts * w + 64, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, flat))
                nn.init.zeros_(self.flow[-1].weight)
                nn.init.zeros_(self.flow[-1].bias)

        def _filter_valid(self, f: dict):
            thr = self.config.min_token_score
            if thr <= 0.0:
                return f
            s = f["score"].masked_fill(~f["valid"], 0.0)
            mx = s.amax(dim=-1, keepdim=True)
            keep = f["valid"] & (s >= thr * mx) & (mx > 0)
            return {**f, "valid": keep}

        def encode(self, b):
            n = b["cur_state"].shape[0]
            cur_f = self._filter_valid({k[4:]: v for k, v in b.items() if k.startswith("cur_")})
            cur, cur_tokens, cur_pad = self.frames(cur_f, tokens=True)
            cur = cur + self.role[1]
            cur_mask = torch.zeros(n, cur.shape[1], dtype=torch.bool, device=cur.device)
            if self.config.direct_current:
                cur = torch.cat([cur, cur_tokens + self.role[1]], 1)
                cur_mask = torch.cat([cur_mask, cur_pad], 1)
            if self.config.history > 0 and "hist_offset" in b:
                hf = self._filter_valid({k[5:]: v for k, v in b.items() if k.startswith("hist_") and k != "hist_present"})
                h_n = self.config.history
                hk = self.config.history_tokens
                # Pick the hk valid tokens nearest the current gripper per history snapshot.
                hdist = torch.linalg.norm(hf["offset"], dim=-1).masked_fill(~hf["valid"], float("inf"))
                hnear = torch.topk(hdist, min(hk, hdist.shape[-1]), dim=-1, largest=False)
                idx = hnear.indices
                h_off = hf["offset"].gather(2, idx[..., None].expand(-1, -1, -1, 3))
                h_feat = hf["feature"].gather(2, idx[..., None].expand(-1, -1, -1, hf["feature"].shape[-1]))
                h_sc = hf["score"].gather(2, idx)
                h_emb = (
                    self.frames.feature(h_feat)
                    + self.frames.position(fourier(h_off, self.frames.freqs))
                    + self.frames.score(torch.log1p(h_sc)[..., None])
                    + self.frames.kind[0]
                    + self.history_age[None, :h_n, None]
                    + self.role[1]
                ).flatten(1, 2)
                h_miss = (torch.isinf(hnear.values) | (~b["hist_present"][:, :h_n, None])).flatten(1)
                cur = torch.cat([cur, h_emb], 1)
                cur_mask = torch.cat([cur_mask, h_miss], 1)
            demo = {k[5:]: v for k, v in b.items() if k.startswith("demo_") and k not in ("demo_step", "demo_present")}
            flat = self._filter_valid({k: v.flatten(0, 2) for k, v in demo.items()})
            w = cur.shape[-1]
            pooled, h, hpad = self.frames(flat, tokens=True)
            lat = pooled.view(n, MAX_DEMOS, KEYFRAMES, -1, w)
            absent = (~b["demo_present"])[:, :, None, None].expand(-1, -1, KEYFRAMES, lat.shape[3])
            k = self.config.demo_tokens
            if k:
                # The k valid tokens nearest the gripper in each keyframe (object tokens follow the state and context).
                first = h.shape[1] - flat["offset"].shape[1]
                dist = torch.linalg.norm(flat["offset"], dim=-1).masked_fill(~flat["valid"], float("inf"))
                near = torch.topk(dist, min(k, dist.shape[1]), dim=1, largest=False)
                pick = h[:, first:].gather(1, near.indices[..., None].expand(-1, -1, w))
                lat = torch.cat([lat, pick.view(n, MAX_DEMOS, KEYFRAMES, -1, w)], 3)
                missing = torch.isinf(near.values).view(n, MAX_DEMOS, KEYFRAMES, -1)
                absent = torch.cat([absent, missing | (~b["demo_present"])[:, :, None, None]], 3)
            lat = lat + (self.step(b["demo_step"]) + self.keyframe[None, None])[..., None, :] + self.demo[None, :, None, None] + self.role[2]
            lat = lat.flatten(1, 3)
            seq = torch.cat([self.query.expand(n, -1, -1) + self.role[0], cur, lat], 1)
            demo_pad = absent.flatten(1)
            r = self.config.readouts
            pad = torch.cat([torch.zeros(n, r, dtype=torch.bool, device=seq.device), cur_mask, demo_pad], 1)
            return self.norm(self.encoder(seq, src_key_padding_mask=pad)[:, :r]).flatten(1)

        def _time(self, t):
            half = torch.exp(torch.arange(32, device=t.device) * (-math.log(1000.0) / 32))
            a = t[:, None] * 1000.0 * half
            return torch.cat([torch.sin(a), torch.cos(a)], -1)

        def velocity(self, x, t, cond):
            if self.config.head == "adaln":
                return self.head(x, self._time(t), cond)
            return self.head(torch.cat([x.flatten(1), cond, self._time(t)], -1)).view_as(x)

        def residual(self, x, t, cond, base):
            """The flow head's clean residual from a noisy one ``x`` at time ``t`` (``predict="residual"``)."""
            return self.flow(torch.cat([x.flatten(1), cond, self._time(t), base.flatten(1)], -1)).view_as(x)

        def loss(self, b):
            a = b["action"]
            cond = self.encode(b)
            if self.config.predict in ("regression", "residual"):
                t = torch.rand(a.shape[0], device=a.device)
                noise = torch.randn_like(a)
                base = self.velocity(torch.zeros_like(a), torch.zeros_like(t), cond)
                reg = ((base - a) ** 2).mean()
                if self.config.predict == "regression":
                    return reg
                # The flow head predicts the clean residual from a noisy one (the "action" form), on a detached
                # base so the regression keeps its own target.
                r = a - base.detach()
                x = t[:, None, None] * r + (1 - t[:, None, None]) * noise
                return reg + ((self.residual(x, t, cond, base.detach()) - r) ** 2).mean()
            n, k = a.shape[0], self.config.flow_samples
            u = (torch.arange(k, device=a.device) + torch.rand(n, k, device=a.device)) / k
            t = (1.0 - (1.0 - u).pow(1.0 / self.config.time_beta)).reshape(-1)
            a_k = a.repeat_interleave(k, dim=0) if k > 1 else a
            c_k = cond.repeat_interleave(k, dim=0) if k > 1 else cond
            noise = torch.randn_like(a_k)
            x = t[:, None, None] * a_k + (1 - t[:, None, None]) * noise
            if self.config.predict == "action":
                return ((self.velocity(x, t, c_k) - a_k) ** 2).mean()
            return ((self.velocity(x, t, c_k) - (a_k - noise)) ** 2).mean()

        @torch.no_grad()
        def sample(self, b, cond=None, sigma: float = 0.2):
            cond = self.encode(b) if cond is None else cond
            n = cond.shape[0]
            x = torch.randn(n, self.config.chunk, self.config.action_dim, device=cond.device) * sigma
            if self.config.predict in ("regression", "residual"):
                base = self.velocity(torch.zeros_like(x), torch.zeros(n, device=cond.device), cond)
                if self.config.predict == "regression":
                    return base
                steps = self.config.flow_steps
                for i in range(steps):
                    t = torch.full((n,), i / steps, device=cond.device)
                    # Straight towards the predicted residual; the last step lands on it exactly.
                    x = x + (self.residual(x, t, cond, base) - x) / (steps - i)
                return base + x
            steps = self.config.flow_steps
            for i in range(steps):
                t = torch.full((n,), i / steps, device=cond.device)
                out = self.velocity(x, t, cond)
                if self.config.predict == "action":
                    # Straight towards the predicted chunk: the velocity it implies is (chunk - x) / (1 - t).
                    out = (out - x) / (1 - i / steps)
                x = x + out / steps
            return x

    return DemoVda(config)


# ------------------------------------------------------------------------------------------------ training

CONFIG_FILE = "vda_icl.json"
WEIGHTS_FILE = "model.safetensors"


def to_torch(b, device):
    import torch

    return {k: torch.from_numpy(np.ascontiguousarray(v)).to(device, non_blocking=True) for k, v in b.items()}


def save(model, sampler: Sampler, folder: Path):
    from safetensors.torch import save_file

    folder.mkdir(parents=True, exist_ok=True)
    save_file({k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}, folder / WEIGHTS_FILE)
    (folder / CONFIG_FILE).write_text(json.dumps({"type": "vda_icl", "model": asdict(model.config), "action_mean": sampler.mean.tolist(), "action_std": sampler.std.tolist()}))


def load(folder: Path, device: str = "cuda"):
    import torch
    from safetensors.torch import load_file

    about = json.loads((Path(folder) / CONFIG_FILE).read_text())
    cfg = about["model"]
    cfg["frequencies"] = tuple(cfg["frequencies"])
    model = build(IclConfig(**cfg))
    model.load_state_dict(load_file(Path(folder) / WEIGHTS_FILE))
    return model.to(torch.device(device)).eval(), np.array(about["action_mean"]), np.array(about["action_std"])


def _prefetch(packed: Packed, mean: np.ndarray, std: np.ndarray, batch_size: int, seed: int, workers: int, steps: int, history_lags: tuple[int, ...] = (), local_positions: bool = False):
    """Yields ``steps`` batches from ``workers`` background sampler threads so CPU memmap reads overlap GPU work."""
    q: queue.Queue = queue.Queue(maxsize=max(4, workers * 2))
    stop = threading.Event()

    def run(worker_id: int):
        s = Sampler(packed, np.random.default_rng(seed + 1000 * worker_id), history_lags=history_lags, local_positions=local_positions)
        s.mean, s.std = mean, std
        while not stop.is_set():
            b = s.batch(batch_size)
            while not stop.is_set():
                try:
                    q.put(b, timeout=0.1)
                    break
                except queue.Full:
                    continue

    threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(workers)]
    for th in threads:
        th.start()
    try:
        for _ in range(steps):
            yield q.get()
    finally:
        stop.set()
        for th in threads:
            th.join(timeout=1.0)


def train(data: Path, out: Path, steps: int, families=None, batch_size: int = 48, lr: float = 3e-4, device: str = "cuda", seed: int = 0, log_every: int = 100, save_every: int = 5000, eval_every: int = 1000, held_out: Path | None = None, config: IclConfig | None = None, init: Path | None = None, workers: int = 2, amp: bool = True) -> int:
    """Trains in-context vda on packed pseudo-tasks, with JSON progress lines like the other trainers. Every
    ``eval_every`` steps it measures the in-context gap (``open_loop``) on the held-out tasks of ``data`` and on
    ``held_out`` (another packed set, such as a family training never sees), logs it, and keeps the checkpoint
    with the lowest held-out error under ``best/``. ``init`` is a trained model folder to start from: weights it
    has are loaded, and parts it lacks (a residual flow head added to a regression model) start fresh."""
    import torch

    from ..train import policy_dir

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    base = config or IclConfig()
    history_lags = HISTORY_LAGS[: base.history] if base.history > 0 else ()
    packed = Packed(data, families, split="train")
    sampler = Sampler(packed, rng, history_lags=history_lags, local_positions=base.local_positions)
    checks = {"val": Packed(data, families, split="val")}
    if held_out is not None:
        checks["held_out"] = Packed(held_out)
    checks = {k: v for k, v in checks.items() if v.tasks}
    print(f"s2t-worker: vda icl: {len(sampler.tasks)} tasks, {packed.frames} frames, checks {[(k, len(v.tasks)) for k, v in checks.items()]}", file=sys.stderr)
    model = build(replace(base, feature_dim=packed.feature_dim, cameras=packed.cameras)).to(device)
    if init is not None:
        from safetensors.torch import load_file

        missing, unexpected = model.load_state_dict(load_file(Path(init) / WEIGHTS_FILE), strict=False)
        if unexpected:
            raise ValueError(f"{init} has weights this model doesn't: {unexpected[:5]}")
        print(f"s2t-worker: vda icl: started from {init}; new: {sorted({k.split('.')[0] for k in missing})}", file=sys.stderr)
    best = np.inf
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    warmup = min(1000, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, warmup)) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / max(1, steps)))))
    out.mkdir(parents=True, exist_ok=True)
    model.train()
    running = []
    use_amp = amp and str(device).startswith("cuda")
    ctx = (lambda: torch.amp.autocast("cuda", dtype=torch.bfloat16)) if use_amp else nullcontext
    batches = _prefetch(packed, sampler.mean, sampler.std, batch_size, seed, workers, steps, history_lags, base.local_positions) if workers > 0 else (sampler.batch(batch_size) for _ in range(steps))
    for step, batch in enumerate(batches, 1):
        with ctx():
            loss = model.loss(to_torch(batch, device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        running.append(loss.item())
        if step % log_every == 0 or step == steps:
            r = {"step": step, "total": steps, "loss": float(np.mean(running))}
            running.clear()
            print(json.dumps(r), flush=True)
            with open(out / "s2t_progress.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
        # Every evaluation scores the same rows (seed 0), so checkpoints compare with each other.
        if checks and (step % eval_every == 0 or step == steps):
            model.eval()
            with ctx():
                r = {"step": step, "eval": {k: open_loop(model, sampler.mean, sampler.std, v, 16, seed=0, device=device) for k, v in checks.items()}}
            model.train()
            print(json.dumps(r), flush=True)
            with open(out / "s2t_progress.jsonl", "a") as f:
                f.write(json.dumps(r) + "\n")
            err = np.mean([v["right demo"]["position_m"] for v in r["eval"].values()])
            if err < best:
                best = err
                save(model, sampler, out / "best" / "pretrained_model")
        if step % save_every == 0 and step != steps:
            save(model, sampler, out / "checkpoints" / f"{step:06d}" / "pretrained_model")
    save(model, sampler, policy_dir(out))
    print(json.dumps({"policy": str(policy_dir(out).resolve())}), flush=True)
    return 0


# ---------------------------------------------------------------------------------------------- evaluation


def open_loop(model, mean, std, data: Packed, tasks: int, seed: int = 0, device: str = "cuda", samples: int = 4) -> dict:
    """How well the model predicts held-out playings' chunks with the right demonstration, against a
    demonstration of a different task and against none: the in-context gap. Errors are mean tip-position error
    over the chunk (metres) and jaw error."""
    import torch

    rng = np.random.default_rng(seed)
    history_lags = HISTORY_LAGS[: model.config.history] if model.config.history > 0 else ()
    s = Sampler(data, rng, history_lags=history_lags, local_positions=model.config.local_positions)
    s.mean, s.std = mean, std
    errs = {"right demo": [], "other task's demo": [], "no demo": [], "stand still": []}
    if s.groups:
        errs["sibling's demo"] = []
        errs["right demo (rows with a sibling)"] = []
    for _ in range(tasks):
        b = s.batch(32, augment=False)
        truth = b["action"] * std + mean
        variants = {"right demo": b}
        other = dict(b)
        perm = np.roll(np.arange(32), 1)
        for k in list(b):
            if k.startswith("demo_"):
                other[k] = b[k][perm]
        variants["other task's demo"] = other
        none = dict(b)
        none["demo_present"] = np.zeros_like(b["demo_present"])
        variants["no demo"] = none
        sib = s.sibling_demos() if s.groups else None
        if sib is not None:
            rows = sib.pop("found")
            pick = lambda v: {k: x[rows] for k, x in v.items()}  # noqa: E731
            variants["sibling's demo"] = pick({**b, **sib})
            variants["right demo (rows with a sibling)"] = pick(b)
        still = np.zeros_like(truth)
        still[..., 9] = b["cur_state"][:, None, 0]
        errs["stand still"].append([np.linalg.norm(truth[..., :3], axis=-1).mean(), np.abs(still[..., 9] - truth[..., 9]).mean()])
        for name, v in variants.items():
            # Scored against each variant's own rows (the sibling variants keep only rows that have a sibling).
            t_ = v["action"] * std + mean
            with torch.no_grad():
                tv = to_torch(v, device)
                cond = model.encode(tv)
                pred = np.mean([model.sample(tv, cond).cpu().numpy() for _ in range(samples)], 0) * std + mean
            errs[name].append([np.linalg.norm(pred[..., :3] - t_[..., :3], axis=-1).mean(), np.abs(pred[..., 9] - t_[..., 9]).mean()])
    return {k: {"position_m": float(np.mean([e[0] for e in v])), "jaw": float(np.mean([e[1] for e in v]))} for k, v in errs.items() if v}


# ------------------------------------------------------------------------------------------------- running


def is_icl(path: str | Path) -> bool:
    """Whether ``path`` holds an in-context vda policy."""
    return (Path(path) / CONFIG_FILE).is_file()


def demo_from_frames(frames: dict[str, np.ndarray], local: bool = False) -> dict[str, np.ndarray]:
    """A demonstration's model inputs from one recorded episode's per-frame arrays (``position``, ``feature``,
    ``score``, ``valid``, ``context``, ``gripper_pos``, ``gripper_rot``, ``state``; jaw is ``state[:, 0]``)."""
    jaw = frames["state"][:, 0]
    keys = keyframes(jaw)
    inputs = frame_inputs({k: frames[k] for k in ("position", "feature", "score", "valid", "context", "gripper_pos", "gripper_rot", "state")}, keys, local=local)
    inputs["step"] = demo_steps(frames["gripper_pos"][keys], frames["gripper_rot"][keys], jaw[keys])
    return inputs


def demos_from_dataset(dataset: Path, count: int = 1, first: int = 0, local: bool = False) -> list[dict[str, np.ndarray]]:
    """Demonstrations from a dataset generated with ``--vda`` (its sidecar episodes ``first`` onward)."""
    from .data import load_episodes

    out = []
    for ep in load_episodes(dataset)[first : first + count]:
        out.append(demo_from_frames({k: getattr(ep, k) for k in ("position", "feature", "score", "valid", "context", "gripper_pos", "gripper_rot", "state")}, local=local))
    return out


class DemoPolicy:
    """Joint targets from camera images, the arm's joints and one or two demonstrations. Every ``EXECUTE``
    frames it looks again, samples a chunk of gripper moves and IK follows them, as ``policy.VdaPolicy``."""

    def __init__(self, path: str | Path, renderer, demos: list[dict[str, np.ndarray]], device: str = "cuda", fps: int = 30, encoders=None, perception=None, kin=None):
        import torch

        from .kinematics import Kinematics
        from .perception import Encoders, Perception

        self.model, self.mean, self.std = load(Path(path), device)
        self.device = torch.device(device)
        self.renderer = renderer
        if perception is not None:
            self.perception = perception
        elif self.model.config.perception == "da3" or self.model.config.local_positions:
            from .da3 import DA3Perception

            self.perception = DA3Perception(device=device)
        else:
            self.perception = Perception(encoders or Encoders(device))
        self.kin = kin or Kinematics(renderer.sim.model)
        self.dt = 1.0 / fps
        self.set_demos(demos)
        self.reset()

    def set_demos(self, demos: list[dict[str, np.ndarray]]):
        if not 1 <= len(demos) <= MAX_DEMOS:
            raise ValueError(f"give 1 to {MAX_DEMOS} demonstrations")
        pad = {k: np.zeros_like(v) for k, v in demos[0].items()}
        full = demos + [pad] * (MAX_DEMOS - len(demos))
        self.demo = {f"demo_{k}": np.stack([d[k] for d in full])[None] for k in demos[0] if k != "step"}
        self.demo["demo_step"] = np.stack([d["step"] for d in full])[None]
        self.demo["demo_present"] = (np.arange(MAX_DEMOS) < len(demos))[None]

    def reset(self):
        self.plan = []
        self.last_tokens = None
        self.history = []

    def _decide(self, q, images):
        from .data import EXECUTE, state_vector
        from .kinematics import Kinematics, jaw_fraction
        from .scene import camera_views

        if self.renderer is not None and self.kin.model is not self.renderer.sim.model:
            self.kin = Kinematics(self.renderer.sim.model)
        local = self.model.config.local_positions
        use_da3 = self.model.config.perception == "da3" or local
        if use_da3:
            order = sorted(images, key=lambda n: (0 if n == "wrist" else 1, n))
            cam_pose = None if local else self.kin.wrist_camera_pose(q)
            frame = self.perception.observe([images[n] for n in order], cam_pose=cam_pose)
        else:
            frame = self.perception(camera_views(self.renderer, images))
        self.last_tokens = frame
        t = frame.tokens
        p, r = self.kin.tip(q)
        cur = {
            "cur_offset": (t.position if local else (t.position - p) @ r)[None].astype(np.float32),
            "cur_feature": t.feature[None].astype(np.float32),
            "cur_score": t.score[None].astype(np.float32),
            "cur_valid": t.valid[None],
            "cur_context": frame.context[None].astype(np.float32),
            "cur_state": state_vector(r, p[2], jaw_fraction(q[5]))[None],
        }
        h_n = self.model.config.history
        if h_n > 0:
            lags = POLICY_HISTORY_LAGS[:h_n]
            offs, feats, scores, valids, presents = [], [], [], [], []
            for lag in lags:
                if len(self.history) >= lag:
                    ht = self.history[-lag]
                    offs.append((ht.position if local else (ht.position - p) @ r).astype(np.float32))
                    feats.append(ht.feature.astype(np.float32))
                    scores.append(ht.score.astype(np.float32))
                    valids.append(ht.valid)
                    presents.append(True)
                else:
                    offs.append(np.zeros_like(t.position, np.float32))
                    feats.append(np.zeros_like(t.feature, np.float32))
                    scores.append(np.zeros_like(t.score, np.float32))
                    valids.append(np.zeros_like(t.valid, bool))
                    presents.append(False)
            cur.update({
                "hist_offset": np.stack(offs)[None],
                "hist_feature": np.stack(feats)[None],
                "hist_score": np.stack(scores)[None],
                "hist_valid": np.stack(valids)[None],
                "hist_present": np.array([presents], bool),
            })
            self.history.append(t)
            if len(self.history) > max(lags):
                self.history.pop(0)
        chunk = self.model.sample(to_torch({**cur, **self.demo}, self.device))[0].cpu().numpy() * self.std + self.mean
        self.plan = [self.kin.decode(q, a) for a in chunk[:EXECUTE]]
        self.kin.reset_ik(q)

    def act(self, observation: dict, instruction: str = "") -> np.ndarray:
        from .. import so101

        q = so101.from_lerobot(observation["observation.state"])
        if not self.plan:
            images = {k.removeprefix("observation.images."): v for k, v in observation.items() if k.startswith("observation.images.")}
            self._decide(q, images)
        position, rotation, gripper = self.plan.pop(0)
        return self.kin.solve(position, rotation, gripper, self.dt)
