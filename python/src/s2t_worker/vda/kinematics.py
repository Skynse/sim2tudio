"""vda's action space: gripper poses relative to the gripper's current frame, and the conversions to and from
joint targets. Actions in this frame don't change when the whole layout moves, which is what lets one skill work
anywhere; joint angles do change, so IK (the same ``expert.Ik`` in sim and on the real arm) supplies them."""

from __future__ import annotations

import mujoco
import numpy as np

from .. import so101
from ..expert import Ik

#: Values per action step: translation (3), rotation as two matrix columns (6), jaw opening 0..1 (1).
ACTION_DIM = 10


def rot6d(r: np.ndarray) -> np.ndarray:
    """A rotation's first two columns, flattened (a continuous rotation encoding)."""
    return np.concatenate([r[..., :, 0], r[..., :, 1]], -1)


def from_rot6d(v: np.ndarray) -> np.ndarray:
    """The rotation nearest a 6D encoding (Gram-Schmidt)."""
    a, b = v[..., :3], v[..., 3:]
    x = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b - (x * b).sum(-1, keepdims=True) * x
    y = b / np.linalg.norm(b, axis=-1, keepdims=True)
    return np.stack([x, y, np.cross(x, y)], -1)


def jaw_fraction(gripper_rad: float) -> float:
    """The gripper joint as 0 (closed) to 1 (fully open)."""
    lo, hi = so101.GRIPPER_RANGE
    return float((gripper_rad - lo) / (hi - lo))


def jaw_radians(fraction: float) -> float:
    lo, hi = so101.GRIPPER_RANGE
    return float(lo + np.clip(fraction, 0.0, 1.0) * (hi - lo))


#: Nominal CAD wrist-camera pose in the tip (``gripperframe``) frame, OpenCV convention (+X right, +Y down, +Z forward).
#: Used when a model has no ``wrist`` camera (e.g. running uncalibrated on bare ``so101.xml``).
NOMINAL_TIP_CAM_POS = np.array([-0.08268, -0.06609, 0.00525], np.float64)
NOMINAL_TIP_CAM_ROT_CV = np.array(
    [
        [0.01399, -0.43248, 0.90154],
        [-0.02828, 0.90109, 0.43270],
        [-0.99950, -0.03154, 0.00038],
    ],
    np.float64,
)


class Kinematics:
    """Forward kinematics of the tip site for any joint vector, and IK back to joints, on a scene's model."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.data = mujoco.MjData(model)
        self.site = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, so101.TIP_SITE)
        self.wrist_cam = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist")
        self.arm_qpos = np.array([model.jnt_qposadr[model.joint(j).id] for j in so101.JOINTS])
        self.ik = Ik(model)

    def tip(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The tip site's position and rotation for six joint values (MuJoCo radians)."""
        self.data.qpos[self.arm_qpos] = q
        mujoco.mj_kinematics(self.model, self.data)
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def wrist_camera_pose(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World position and OpenCV rotation (+X right, +Y down, +Z forward) of the wrist camera at joints ``q``.
        Uses the model's ``wrist`` camera when present, or the nominal CAD offset from ``tip(q)`` otherwise."""
        if self.wrist_cam >= 0:
            self.data.qpos[self.arm_qpos] = q
            mujoco.mj_kinematics(self.model, self.data)
            mujoco.mj_camlight(self.model, self.data)
            p_cam = self.data.cam_xpos[self.wrist_cam].copy()
            r_cam_cv = self.data.cam_xmat[self.wrist_cam].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])
            return p_cam, r_cam_cv
        p_tip, r_tip = self.tip(q)
        return p_tip + r_tip @ NOMINAL_TIP_CAM_POS, r_tip @ NOMINAL_TIP_CAM_ROT_CV

    def encode(self, q_now: np.ndarray, targets: np.ndarray) -> np.ndarray:
        """Joint targets (T, 6) as actions (T, ``ACTION_DIM``) in the tip frame at ``q_now``."""
        p0, r0 = self.tip(q_now)
        out = np.zeros((len(targets), ACTION_DIM), np.float32)
        for i, q in enumerate(targets):
            p, r = self.tip(q)
            out[i, :3] = r0.T @ (p - p0)
            out[i, 3:9] = rot6d(r0.T @ r)
            out[i, 9] = jaw_fraction(q[5])
        return out

    def decode(self, q_now: np.ndarray, action: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """One action step as a world tip position, rotation and gripper joint value."""
        p0, r0 = self.tip(q_now)
        return p0 + r0 @ action[:3], r0 @ from_rot6d(action[3:9]), jaw_radians(action[9])

    def reset_ik(self, q: np.ndarray):
        """Warm-starts IK from the arm's actual joints (the rest of the model at its defaults)."""
        qpos = self.model.qpos0.copy()
        qpos[self.arm_qpos] = q
        self.ik.reset(qpos)

    def solve(self, position: np.ndarray, rotation: np.ndarray, gripper: float, dt: float, iterations: int = 3) -> np.ndarray:
        """Six joint targets reaching towards the tip pose, warm-started from the last solve."""
        arm = self.ik.solve(position, rotation, free_roll=False, dt=dt, iterations=iterations)
        return np.append(arm, gripper)
