"""What vda's perception needs besides the camera images, from the scene model: each camera's pose and pinhole,
the splat's depth of the empty scene, and the robot model drawn at the arm's joints. In sim the model is in the
episode's state; on the real arm its joints are set to the measured ones and its own objects moved out of the
way first (``hide_objects``), so both paths make the same views."""

from __future__ import annotations

import mujoco
import numpy as np

from ..cameras import intrinsics
from ..render import PolicyRenderer
from .perception import CameraView

#: Where hidden objects go: far below the desk, out of every camera's view.
AWAY = np.array([0.0, 0.0, -50.0])


def camera_views(renderer: PolicyRenderer, images: dict[str, np.ndarray]) -> list[CameraView]:
    """The views of the bundle's cameras in the renderer's current state, around ``images`` (one per camera)."""
    sim = renderer.sim
    out = []
    for cam in renderer.bundle.cameras:
        _, background = renderer.background(cam)
        arm, arm_depth = renderer.robot_view(cam)
        out.append(
            CameraView(
                name=cam.name,
                rgb=images[cam.name],
                k=intrinsics(sim.fovy(cam.name), cam.width, cam.height),
                view=sim.view(cam.name),
                background_depth=background,
                arm=arm,
                arm_depth=arm_depth,
            )
        )
    return out


def hide_objects(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """Moves every free body (the scene's own objects) out of view, for drawing the robot alone."""
    for j in range(model.njnt):
        if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            a = model.jnt_qposadr[j]
            data.qpos[a : a + 3] = AWAY
    mujoco.mj_forward(model, data)
