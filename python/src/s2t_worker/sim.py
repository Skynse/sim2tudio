"""The MuJoCo half of a policy view: the robot and dynamic objects rendered from a scene camera, with depth
and a mask of where a geom was drawn. Static colliders sit in a hidden geom group (the splat shows the real
surfaces), so they never appear in images, though they still collide."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Headless by default; set MUJOCO_GL yourself to override.
os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from .cameras import view_from_mujoco  # noqa: E402


#: The geom group static colliders are in (the studio's s2t_sim::HIDDEN_GROUP); cameras never draw it.
HIDDEN_GROUP = 4


@dataclass
class SimFrame:
    rgb: np.ndarray  # (H, W, 3) float in 0..1
    depth: np.ndarray  # (H, W) metres along the optical axis
    hit: np.ndarray  # (H, W) bool, where a geom was drawn


#: Where cameras start and stop seeing, metres. The wrist camera sits a few centimetres from the jaws.
NEAR_M = 0.002
FAR_M = 30.0


def fix_clipping(model: mujoco.MjModel) -> None:
    """Sets the clipping planes in metres. MuJoCo gives them as shares of the scene's extent, and a desk scene's
    room-sized colliders make that 20 m, putting the near plane 20 cm from every lens: the wrist camera then
    never draws the jaws or the object between them."""
    extent = max(float(model.stat.extent), 1e-6)
    model.vis.map.znear = NEAR_M / extent
    model.vis.map.zfar = FAR_M / extent


class Sim:
    """A compiled scene in some state, ready to render from its cameras."""

    def __init__(self, mjcf: str | Path, qpos=None, *, xml: str | None = None):
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}
        self.model = mujoco.MjModel.from_xml_string(xml) if xml is not None else mujoco.MjModel.from_xml_path(str(mjcf))
        self.data = mujoco.MjData(self.model)
        if qpos is not None:
            if len(qpos) != self.model.nq:
                raise ValueError(f"qpos has {len(qpos)} values; the model has {self.model.nq}")
            self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)

    @property
    def model(self) -> mujoco.MjModel:
        return self._model

    @model.setter
    def model(self, model: mujoco.MjModel) -> None:
        # A renderer draws the model it was made with, so a new model (scene tasks compile one every episode)
        # needs new renderers.
        self.close()
        fix_clipping(model)
        self._model = model

    def camera_id(self, name: str) -> int:
        cid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, name)
        if cid < 0:
            raise KeyError(f"no camera called {name!r} in the scene")
        return cid

    def fovy(self, name: str) -> float:
        return float(self.model.cam_fovy[self.camera_id(name)])

    def view(self, name: str) -> np.ndarray:
        """The camera's OpenCV world-to-camera matrix in the current state."""
        cid = self.camera_id(name)
        return view_from_mujoco(self.data.cam_xpos[cid], self.data.cam_xmat[cid])

    def _renderer(self, width: int, height: int) -> mujoco.Renderer:
        key = (width, height)
        if key not in self._renderers:
            g = self.model.vis.global_
            g.offwidth, g.offheight = max(g.offwidth, width), max(g.offheight, height)
            self._renderers[key] = mujoco.Renderer(self.model, height=height, width=width)
        return self._renderers[key]

    def render(self, name: str, width: int, height: int) -> SimFrame:
        r = self._renderer(width, height)
        r.update_scene(self.data, camera=name)
        rgb = r.render().astype(np.float32) / 255.0
        r.enable_depth_rendering()
        depth = r.render().astype(np.float32)
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        hit = r.render()[..., 0] >= 0
        r.disable_segmentation_rendering()
        return SimFrame(rgb=rgb, depth=depth, hit=hit)

    def surface_depth(self, name: str, width: int, height: int) -> np.ndarray | None:
        """Depth (metres along the optical axis, inf where empty) of the static colliders alone, which are
        fitted to the real surfaces the splat shows. None when the scene has none."""
        if not np.any(self.model.geom_group == HIDDEN_GROUP):
            return None
        option = mujoco.MjvOption()
        option.geomgroup[:] = 0
        option.geomgroup[HIDDEN_GROUP] = 1
        r = self._renderer(width, height)
        r.update_scene(self.data, camera=name, scene_option=option)
        r.enable_depth_rendering()
        depth = r.render().astype(np.float32)
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        hit = r.render()[..., 0] >= 0
        r.disable_segmentation_rendering()
        return np.where(hit, depth, np.inf)

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._renderers.clear()
