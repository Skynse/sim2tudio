"""vda's network: a small transformer over the instruction, the gripper's state, the object tokens (features plus
their offsets in the gripper's frame) and the per-camera context, with a flow-matching head that samples a chunk
of actions in the gripper's frame. Nothing it sees is in world coordinates, so a layout moved anywhere on the
desk looks the same to it from the same relative grip."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .data import CHUNK, STATE_DIM
from .kinematics import ACTION_DIM


@dataclass(frozen=True)
class ModelConfig:
    feature_dim: int = 384
    text_dim: int = 768
    cameras: int = 2
    width: int = 256
    layers: int = 6
    heads: int = 8
    #: Fourier frequencies for token offsets, radians per metre: wavelengths from about 6 m down to 2 cm.
    frequencies: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)
    chunk: int = CHUNK
    action_dim: int = ACTION_DIM
    flow_steps: int = 10


def fourier(x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    a = x[..., None] * freqs
    return torch.cat([x, torch.sin(a).flatten(-2), torch.cos(a).flatten(-2)], -1)


class Vda(nn.Module):
    """Tokens in, an action chunk (normalised) out, by flow matching."""

    def __init__(self, config: ModelConfig = ModelConfig()):
        super().__init__()
        c = self.config = config
        w = c.width
        self.register_buffer("freqs", torch.tensor(c.frequencies))
        pos_dim = 3 + 6 * len(c.frequencies)
        self.token_feature = nn.Linear(c.feature_dim, w)
        self.token_position = nn.Sequential(nn.Linear(pos_dim, w), nn.GELU(), nn.Linear(w, w))
        self.token_score = nn.Linear(1, w)
        self.context = nn.Linear(c.feature_dim, w)
        self.camera = nn.Parameter(torch.zeros(c.cameras, w))
        self.state = nn.Sequential(nn.Linear(STATE_DIM, w), nn.GELU(), nn.Linear(w, w))
        self.text = nn.Linear(c.text_dim, w)
        self.query = nn.Parameter(torch.zeros(1, 1, w))
        self.kind = nn.Parameter(torch.zeros(5, w))  # query, text, state, context, object
        layer = nn.TransformerEncoderLayer(w, c.heads, 4 * w, dropout=0.1, batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, c.layers)
        self.norm = nn.LayerNorm(w)
        flat = c.chunk * c.action_dim
        self.head = nn.Sequential(
            nn.Linear(flat + w + 64, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, 1024), nn.GELU(), nn.Linear(1024, flat)
        )
        nn.init.normal_(self.query, std=0.02)
        nn.init.normal_(self.kind, std=0.02)

    def encode(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """The conditioning vector for a batch: ``offset`` (B, K, 3) in the gripper frame, ``feature`` (B, K, C),
        ``score`` (B, K), ``valid`` (B, K), ``context`` (B, cams, C), ``state`` (B, 5), ``text`` (B, 768)."""
        k = self.kind
        objects = self.token_feature(b["feature"]) + self.token_position(fourier(b["offset"], self.freqs))
        objects = objects + self.token_score(torch.log1p(b["score"])[..., None]) + k[4]
        context = self.context(b["context"]) + self.camera + k[3]
        n = b["feature"].shape[0]
        seq = torch.cat(
            [self.query.expand(n, -1, -1) + k[0], (self.text(b["text"]) + k[1])[:, None], (self.state(b["state"]) + k[2])[:, None], context, objects], 1
        )
        pad = torch.cat([torch.zeros(n, 3 + context.shape[1], dtype=torch.bool, device=seq.device), ~b["valid"]], 1)
        return self.norm(self.encoder(seq, src_key_padding_mask=pad)[:, 0])

    def _time(self, t: torch.Tensor) -> torch.Tensor:
        half = torch.exp(torch.arange(32, device=t.device) * (-math.log(1000.0) / 32))
        a = t[:, None] * 1000.0 * half
        return torch.cat([torch.sin(a), torch.cos(a)], -1)

    def velocity(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([x.flatten(1), cond, self._time(t)], -1)).view_as(x)

    def loss(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        """Flow matching from noise to the (normalised) action chunk ``b["action"]`` (B, chunk, action_dim)."""
        a = b["action"]
        cond = self.encode(b)
        t = torch.rand(a.shape[0], device=a.device)
        noise = torch.randn_like(a)
        x = t[:, None, None] * a + (1 - t[:, None, None]) * noise
        return ((self.velocity(x, t, cond) - (a - noise)) ** 2).mean()

    @torch.no_grad()
    def sample(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        cond = self.encode(b)
        n = cond.shape[0]
        x = torch.randn(n, self.config.chunk, self.config.action_dim, device=cond.device)
        steps = self.config.flow_steps
        for i in range(steps):
            t = torch.full((n,), i / steps, device=cond.device)
            x = x + self.velocity(x, t, cond) / steps
        return x

    def describe(self) -> dict:
        return asdict(self.config)
