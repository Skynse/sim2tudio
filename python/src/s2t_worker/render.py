"""Policy views: each camera's render of the simulated things composited by depth over its splat render. This
is what goes into datasets, and what the studio's Policy View shows. The simulated things are drawn by MuJoCo,
or with ``engine = "rt"`` by the ray tracer (``raytrace``), lit by the room the splat shows: its shadows on the
static colliders then darken the splat there, and its exposure is matched to the splat's per camera.

With a splat, the per-pixel work runs on the splat's device (the GPU): MuJoCo's images go up once, and only
the finished image and depth come back. The static colliders' view of each camera, used to snap the splat
onto the surfaces they model, is cached until that camera moves (so only link-mounted cameras redo it)."""

from __future__ import annotations

import numpy as np

from .bundle import Bundle, CameraRef
from .cameras import intrinsics
from .composite import Surfaces, composite, snap, splat_surface, surfaces
from .raytrace import RenderOptions
from .sim import Sim

#: Fewer collider pixels than this in a camera's first view leave its exposure unmatched until a later one.
MIN_EXPOSURE_PIXELS = 500


class PolicyRenderer:
    """Renders a bundle's cameras. The splat is uploaded once and reused across cameras and states."""

    def __init__(self, bundle: Bundle, device: str = "cuda", options: RenderOptions = RenderOptions()):
        self.bundle = bundle
        self.sim = Sim(bundle.mjcf, bundle.qpos)
        self.splat = None
        # Per camera: the view it was last seen from, and the static colliders from there (None: there are none).
        self._surfaces: dict[str, tuple[bytes, Surfaces | None]] = {}
        if bundle.splat is not None:
            from .splat import SplatRenderer

            self.splat = SplatRenderer(bundle.splat, device=device)
        self.tracer = None
        #: Per camera: the gain that matches the ray tracer's brightness to the splat's.
        self._gain: dict[str, float] = {}
        if options.engine == "rt":
            from .raytrace import RayTracer, cube_faces, env_point

            faces = cube_faces(self.splat, env_point(self.sim.model, self.sim.data)) if self.splat is not None else None
            self.tracer = RayTracer(options, faces)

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
        if self.tracer is not None:
            return self._render_traced(camera)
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
                splat_depth = snap(splat_depth, fitted, self.bundle.splat.surface_snap)
            rgb = composite(sim_rgb, sim_depth, sim_hit, s.rgb, splat_depth, s.alpha)
            sim_wins = sim_hit & (sim_depth < splat_surface(splat_depth, s.alpha))
            depth = torch.where(sim_wins, sim_depth, splat_depth)
        image = (rgb.clamp(0, 1) * 255).round().to(torch.uint8)
        return image.cpu().numpy(), depth.float().cpu().numpy()

    def _render_traced(self, camera: CameraRef) -> tuple[np.ndarray, np.ndarray]:
        import torch

        w, h = camera.width, camera.height
        f = self.tracer.render(self.sim.model, self.sim.data, camera.name, w, h)
        if self.splat is None:
            drawn = f.hit | f.surface
            rgb = np.where(drawn[..., None], f.rgb, 0.0)
            image = (np.clip(rgb, 0, 1) * 255).round().astype(np.uint8)
            return image, f.depth
        view = self.sim.view(camera.name)
        k = intrinsics(self.sim.fovy(camera.name), w, h)
        s = self.splat.render(view, k, w, h)
        dev = s.depth.device
        splat_depth = s.depth
        fitted = self._surfaces_for(camera, view, k, dev)
        if fitted is not None:
            splat_depth = snap(splat_depth, fitted, self.bundle.splat.surface_snap)
        if camera.name not in self._gain and f.bare_surface.sum() >= MIN_EXPOSURE_PIXELS:
            # Match brightness, not colour: the grey catcher under the room's light against the scanned surface.
            luma = torch.tensor([0.2126, 0.7152, 0.0722], device=dev)
            mask = torch.from_numpy(f.bare_surface).to(dev)
            scanned = (s.rgb[mask] @ luma).median()
            traced = (torch.from_numpy(f.bare).to(dev)[mask] @ luma).median()
            self._gain[camera.name] = float(scanned / traced.clamp_min(1e-4))
        gain = self._gain.get(camera.name, 1.0)
        rgb_t, depth_t, hit_t, shade_t = (torch.from_numpy(a).to(dev, non_blocking=True) for a in (f.rgb, f.depth, f.hit, f.shade))
        wins = hit_t & (depth_t < splat_surface(splat_depth, s.alpha))
        shaded = s.rgb * shade_t[..., None]
        rgb = torch.where(wins[..., None], (rgb_t * gain).clamp(0, 1), shaded)
        depth = torch.where(wins, depth_t, splat_depth)
        image = (rgb.clamp(0, 1) * 255).round().to(torch.uint8)
        return image.cpu().numpy(), depth.float().cpu().numpy()

    def background(self, camera: CameraRef) -> tuple[np.ndarray, np.ndarray]:
        """The empty scene from the camera's current pose: the splat alone (snapped onto the static colliders as
        in ``render``) and its depth in metres. Without a splat, black and empty."""
        import torch

        w, h = camera.width, camera.height
        if self.splat is None:
            return np.zeros((h, w, 3), np.uint8), np.full((h, w), np.inf, np.float32)
        view = self.sim.view(camera.name)
        k = intrinsics(self.sim.fovy(camera.name), w, h)
        s = self.splat.render(view, k, w, h)
        depth = s.depth
        fitted = self._surfaces_for(camera, view, k, depth.device)
        if fitted is not None:
            depth = snap(depth, fitted, self.bundle.splat.surface_snap)
        depth = splat_surface(depth, s.alpha)
        image = (s.rgb.clamp(0, 1) * 255).round().to(torch.uint8)
        return image.cpu().numpy(), depth.float().cpu().numpy()

    def robot_view(self, camera: CameraRef) -> tuple[np.ndarray, np.ndarray]:
        """Where the robot model is drawn from the camera in the current state (H, W bool), and the depth there
        (metres; meaningful where the mask is set)."""
        import mujoco

        m, d = self.sim.model, self.sim.data
        root = m.body_rootid[m.jnt_bodyid[m.joint("shoulder_pan").id]]
        robot = m.body_rootid[m.geom_bodyid] == root
        r = self.sim._renderer(camera.width, camera.height)
        r.update_scene(d, camera=camera.name)
        r.enable_segmentation_rendering()
        seg = r.render()
        r.disable_segmentation_rendering()
        r.enable_depth_rendering()
        depth = r.render().astype(np.float32)
        r.disable_depth_rendering()
        ids, kinds = seg[..., 0], seg[..., 1]
        # A plain int: comparing an array with the enum object goes element by element in Python (150 ms).
        is_geom = (kinds == int(mujoco.mjtObj.mjOBJ_GEOM)) & (ids >= 0)
        return is_geom & robot[np.clip(ids, 0, m.ngeom - 1)], depth

    def close(self):
        self.sim.close()
