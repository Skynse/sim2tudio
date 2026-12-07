"""The splat half of a policy view: the real desk rendered with gsplat (CUDA) from a scene camera, with
expected depth and accumulated opacity for compositing. The splat is rendered in its own frame (see
``cameras.view_in_splat_frame``), so its Gaussians are used exactly as captured, minus any the scene's eraser
volumes hide."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass

import numpy as np
from plyfile import PlyData

from .bundle import SplatRef
from .cameras import view_in_splat_frame
from .erasers import hidden_mask


@dataclass
class SplatFrame:
    """A splat render, as torch tensors left on the device that rendered it."""

    rgb: "torch.Tensor"  # (H, W, 3) float in 0..1, over black
    depth: "torch.Tensor"  # (H, W) metres in the world
    alpha: "torch.Tensor"  # (H, W) accumulated opacity


#: The newest gcc that nvcc (CUDA 13.2) accepts as its host compiler.
NEWEST_NVCC_GCC = 15


def pick_nvcc_host_compiler() -> None:
    """gsplat compiles its CUDA kernels on first use. When the system gcc is newer than nvcc accepts (Fedora
    ships gcc 16), point nvcc at an older installed g++ unless ``NVCC_PREPEND_FLAGS`` is already set."""
    if "NVCC_PREPEND_FLAGS" in os.environ:
        return
    try:
        major = int(subprocess.run(["gcc", "-dumpversion"], capture_output=True, text=True).stdout.split(".")[0])
    except (OSError, ValueError):
        return
    if major <= NEWEST_NVCC_GCC:
        return
    for version in range(NEWEST_NVCC_GCC, 10, -1):
        gxx = shutil.which(f"g++-{version}")
        if gxx:
            os.environ["NVCC_PREPEND_FLAGS"] = f"-ccbin {gxx}"
            return


def load_ply(path) -> dict[str, np.ndarray]:
    """Reads a standard 3DGS PLY into activated-ready arrays: means, wxyz quats, log scales, opacity logits
    and spherical-harmonic colours (N, K, 3)."""
    v = PlyData.read(str(path))["vertex"]
    names = v.data.dtype.names
    col = lambda n: np.asarray(v[n], dtype=np.float32)  # noqa: E731
    rest = sorted((n for n in names if n.startswith("f_rest_")), key=lambda n: int(n[7:]))
    dc = np.stack([col(f"f_dc_{i}") for i in range(3)], axis=1)[:, None, :]
    if rest:
        r = np.stack([col(n) for n in rest], axis=1).reshape(len(dc), 3, -1).transpose(0, 2, 1)
        sh = np.concatenate([dc, r], axis=1)
    else:
        sh = dc
    return {
        "means": np.stack([col("x"), col("y"), col("z")], axis=1),
        "quats": np.stack([col(f"rot_{i}") for i in range(4)], axis=1),
        "log_scales": np.stack([col(f"scale_{i}") for i in range(3)], axis=1),
        "opacity_logits": col("opacity"),
        "sh": sh,
    }


class SplatRenderer:
    """One splat on the GPU, ready to render from any camera."""

    def __init__(self, ref: SplatRef, device: str = "cuda", gaussians: dict[str, np.ndarray] | None = None):
        import torch

        self.ref = ref
        self.device = device
        g = gaussians if gaussians is not None else load_ply(ref.path)
        if ref.erasers:
            keep = ~hidden_mask(g["means"], list(ref.erasers))
            g = {k: v[keep] for k, v in g.items()}
        self.count = len(g["means"])
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=device)  # noqa: E731
        self.means = t(g["means"])
        quats = t(g["quats"])
        self.quats = quats / quats.norm(dim=1, keepdim=True)
        self.scales = torch.exp(t(g["log_scales"]))
        self.opacities = torch.sigmoid(t(g["opacity_logits"]))
        self.sh = t(g["sh"])
        self.sh_degree = int(round(np.sqrt(self.sh.shape[1]))) - 1

    def render(self, view_world: np.ndarray, k: np.ndarray, width: int, height: int) -> SplatFrame:
        import torch

        pick_nvcc_host_compiler()
        from gsplat import rasterization

        s = self.ref.scale
        view = view_in_splat_frame(view_world, self.ref.rotation_xyzw, self.ref.translation, s)
        with torch.no_grad():
            colors, alphas, _ = rasterization(
                self.means,
                self.quats,
                self.scales,
                self.opacities,
                self.sh,
                viewmats=torch.as_tensor(view, dtype=torch.float32, device=self.device)[None],
                Ks=torch.as_tensor(k, dtype=torch.float32, device=self.device)[None],
                width=width,
                height=height,
                sh_degree=self.sh_degree,
                render_mode="RGB+ED",
                near_plane=0.01 / s,
                far_plane=1e4,
            )
        out = colors[0].float()
        return SplatFrame(rgb=out[..., :3].clamp(0.0, 1.0), depth=out[..., 3] * s, alpha=alphas[0, ..., 0].float())
