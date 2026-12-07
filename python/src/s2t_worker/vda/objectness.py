"""Which image patches show a movable object (not the desk, the room or the arm): a small probe on the frozen DINOv2
features. Depth alone can't tell: a monocular estimate makes a 3 cm block only a few percent closer than the desk
behind it, about the size of its own error across the desk. DINO's features tell objects from surfaces easily, so
the probe learns that from sim renders, with segmentation masks as its labels (never as inputs), and runs the same
on real frames.

``python -m s2t_worker.vda.objectness <bundle.json> <frames>`` renders pseudo-task frames (``pseudo``), trains
the probe and saves it beside this module (``objectness.safetensors``)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("objectness.safetensors")
HIDDEN = 128


def make_probe(feature_dim: int = 384):
    import torch

    return torch.nn.Sequential(torch.nn.Linear(feature_dim, HIDDEN), torch.nn.GELU(), torch.nn.Linear(HIDDEN, 1))


class Objectness:
    """The trained probe: per-patch object probability from unit DINO features (..., C)."""

    def __init__(self, device: str = "cuda", path: Path = WEIGHTS):
        import torch
        from safetensors.torch import load_file

        self.torch = torch
        self.device = torch.device(device)
        self.net = make_probe().to(self.device).eval()
        self.net.load_state_dict(load_file(path))

    def __call__(self, features: np.ndarray) -> np.ndarray:
        with self.torch.no_grad():
            x = self.torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32)).to(self.device)
            return self.torch.sigmoid(self.net(x)[..., 0]).cpu().numpy()


def available(path: Path = WEIGHTS) -> bool:
    return path.is_file()


def object_mask(renderer, camera, prefix: str = "p") -> np.ndarray:
    """Where the scene's movable objects (bodies named ``prefix``…) are drawn from ``camera`` (H, W bool)."""
    import mujoco

    m, d = renderer.sim.model, renderer.sim.data
    # Library models hang under their free body, so the free body (the root) says what the geom belongs to.
    movable = np.array([m.body(m.body_rootid[m.geom_bodyid[g]]).name.startswith(prefix) for g in range(m.ngeom)])
    r = renderer.sim._renderer(camera.width, camera.height)
    option = mujoco.MjvOption()  # drawn groups only, as the cameras see them (not the collision pieces)
    r.update_scene(d, camera=camera.name, scene_option=option)
    r.enable_segmentation_rendering()
    seg = r.render()
    r.disable_segmentation_rendering()
    ids, kinds = seg[..., 0], seg[..., 1]
    is_geom = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
    return is_geom & movable[np.clip(ids, 0, m.ngeom - 1)]


def collect(bundle, frames: int, seed: int = 0, device: str = "cuda", engine: str = "mujoco"):
    """Patch features and object coverage (share of each patch on an object) from pseudo-task frames, rendered
    by ``engine`` ("mujoco", or "rt" for the path tracer)."""
    from . import pseudo
    from .perception import INPUT_H, INPUT_W, PATCH, _pool

    gen = pseudo.PseudoGenerator(bundle, device=device, engine=engine)
    rng = np.random.default_rng(seed)
    feats, cover = [], []
    while len(feats) < frames:
        task = pseudo.sample_task(rng)
        from ..expert import ready_pose

        m = gen._compile(task)
        gen._set_model(m)
        gen.kin_ready = ready_pose(m)
        shots = []

        def views(orig=gen._views):
            v = orig()
            for cam, view in zip(gen.bundle.cameras, v):
                shots.append((view.rgb, object_mask(gen.renderer, cam)))
            return v

        gen._views = views
        gen.perception = _NoPerception()
        if gen.play(task, rng, clean=bool(rng.random() < 0.5)) is None:
            continue
        for rgb, mask in shots:
            f = gen_features(gen, rgb)
            feats.append(f.reshape(-1, f.shape[-1]).astype(np.float16))
            cover.append(_pool(mask.astype(np.float32), INPUT_H // PATCH, INPUT_W // PATCH).reshape(-1))
        print(f"s2t-worker: objectness: {len(feats)} frames", file=sys.stderr, flush=True)
    return np.concatenate(feats), np.concatenate(cover)


_encoders = None


def gen_features(gen, rgb):
    global _encoders
    if _encoders is None:
        from .perception import Encoders

        _encoders = Encoders()
    return _encoders.features([rgb])[0]


class _NoPerception:
    """Stands in for perception while collecting: only the images are wanted."""

    def __call__(self, views):
        from .geometry import Tokens
        from .perception import FrameTokens

        k = 1
        return FrameTokens(Tokens(np.zeros((k, 3)), np.zeros((k, 1), np.float32), np.zeros(k), np.zeros(k, bool)), np.zeros((len(views), 1), np.float32))


def train(features: np.ndarray, cover: np.ndarray, steps: int = 4000, device: str = "cuda", seed: int = 0):
    """Fits the probe to patch coverage (soft labels), holding out a tenth to report accuracy."""
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(features)
    order = rng.permutation(n)
    test, fit = order[: n // 10], order[n // 10 :]
    # Features stay in host memory (millions of patches); each batch goes to the device.
    x = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float16))
    y = torch.from_numpy(cover.astype(np.float32))
    net = make_probe(features.shape[1]).to(device)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4)
    # Objects cover few patches: weight them up so the probe doesn't learn "never".
    pos = float((cover[fit] > 0.5).mean())
    weight = (1 - pos) / max(pos, 1e-3)
    fit_t = torch.from_numpy(fit)
    for step in range(steps):
        idx = fit_t[torch.randint(len(fit_t), (4096,))]
        xb, yb = x[idx].to(device).float(), y[idx].to(device)
        logit = net(xb)[:, 0]
        w = 1 + (weight - 1) * yb
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, yb, weight=w)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = np.concatenate([torch.sigmoid(net(x[torch.from_numpy(c)].to(device).float())[:, 0]).cpu().numpy() for c in np.array_split(test, 20)])
    t = cover[test] > 0.5
    pred = p > 0.5
    precision = (pred & t).sum() / max(pred.sum(), 1)
    recall = (pred & t).sum() / max(t.sum(), 1)
    return net, {"precision": float(precision), "recall": float(recall), "object_patches": float(t.mean())}


if __name__ == "__main__":
    from safetensors.torch import save_file

    from .. import bundle as B

    # bundle.json frames [engine,engine,...]: the frames are split evenly between the engines.
    engines = sys.argv[3].split(",") if len(sys.argv) > 3 else ["mujoco"]
    cache = Path(sys.argv[4]) if len(sys.argv) > 4 else None
    parts = []
    for i, e in enumerate(engines):
        part = cache / f"objectness_{e}.npz" if cache else None
        if part is not None and part.exists():
            z = np.load(part)
            parts.append((z["f"], z["c"]))
            continue
        f, c = collect(B.load(sys.argv[1]), int(sys.argv[2]) // len(engines), seed=i, engine=e)
        if part is not None:
            np.savez(part, f=f, c=c)
        parts.append((f, c))
        import gc

        import torch

        gc.collect()
        torch.cuda.empty_cache()
    f, c = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    net, report = train(f, c)
    save_file({k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, WEIGHTS)
    print(report)
