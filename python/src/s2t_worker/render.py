"""Policy views: each camera's MuJoCo render composited by depth over its splat render. This is what goes
into datasets, and what the studio's Policy View shows.

With a splat, the per-pixel work runs on the splat's device (the GPU): MuJoCo's images go up once, and only
the finished image and depth come back. The static colliders' view of each camera, used to snap the splat
onto the surfaces they model, is cached until that camera moves (so only link-mounted cameras redo it)."""

from __future__ import annotations

import numpy as np

from .bundle import Bundle, CameraRef
from .cameras import intrinsics
from .composite import Surfaces, composite, snap, splat_surface, surfaces
from .sim import Sim


class PolicyRenderer:
    """Renders a bundle's cameras. The splat is uploaded once and reused across cameras and states."""

    def __init__(self, bundle: Bundle, device: str = "cuda"):
        self.bundle = bundle
        self.sim = Sim(bundle.mjcf, bundle.qpos)
        self.splat = None
        # Per camera: the view it was last seen from, and the static colliders from there (None: there are none).
        self._surfaces: dict[str, tuple[bytes, Surfaces | None]] = {}
        if bundle.splat is not None:
            from .splat import SplatRenderer

            self.splat = SplatRenderer(bundle.splat, device=device)

    def _surfaces_for(self, camera: CameraRef, view: np.ndarray, k: np.ndarray, device) -> Surfaces | None:
        key = np.round(view, 6).tobytes()
        cached = self._surfaces.get(camera.name)
        if cached is None or cached[0] != key:
            import torch

            depth = self.sim.surface_depth(camera.name, camera.width, camera.height)
            s = None if depth is None else surfaces(torch.from_numpy(depth).to(device), k)
            self._surfaces[camera.name] = (key, s)
        return self._surfaces[camera.name][1]

    def render(self, camera: CameraRef) -> tuple[np.ndarray, np.ndarray]:
        """The composited image (H, W, 3, uint8) and its depth in metres."""
        import torch

        w, h = camera.width, camera.height
        frame = self.sim.render(camera.name, w, h)
        if self.splat is None:
            sim_rgb, sim_depth, sim_hit = (torch.from_numpy(a) for a in (frame.rgb, frame.depth, frame.hit))
            rgb = composite(sim_rgb, sim_depth, sim_hit, None, None, None)
            depth = torch.where(sim_hit, sim_depth, torch.full_like(sim_depth, torch.inf))
        else:
            view = self.sim.view(camera.name)
            k = intrinsics(self.sim.fovy(camera.name), w, h)
            s = self.splat.render(view, k, w, h)
            dev = s.depth.device
            sim_rgb, sim_depth, sim_hit = (torch.from_numpy(a).to(dev, non_blocking=True) for a in (frame.rgb, frame.depth, frame.hit))
            splat_depth = s.depth
            fitted = self._surfaces_for(camera, view, k, dev)
            if fitted is not None:
                splat_depth = snap(splat_depth, fitted)
            rgb = composite(sim_rgb, sim_depth, sim_hit, s.rgb, splat_depth, s.alpha)
            sim_wins = sim_hit & (sim_depth < splat_surface(splat_depth, s.alpha))
            depth = torch.where(sim_wins, sim_depth, splat_depth)
        image = (rgb.clamp(0, 1) * 255).round().to(torch.uint8)
        return image.cpu().numpy(), depth.float().cpu().numpy()

    def close(self):
        self.sim.close()
