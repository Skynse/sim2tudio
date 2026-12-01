"""Camera maths shared by the MuJoCo and splat renders, so both see through exactly the same pinhole.

MuJoCo cameras look down their local -Z with +Y up. gsplat wants OpenCV view matrices (looking down +Z with
+Y down) and pixel intrinsics."""

from __future__ import annotations

import numpy as np

# MuJoCo/OpenGL camera axes to OpenCV's: flip Y and Z.
GL_TO_CV = np.diag([1.0, -1.0, -1.0])


def intrinsics(fovy_deg: float, width: int, height: int) -> np.ndarray:
    """The 3x3 pinhole matrix for a vertical field of view and image size, square pixels, centred."""
    f = 0.5 * height / np.tan(np.radians(fovy_deg) / 2)
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)


def view_from_mujoco(pos: np.ndarray, xmat: np.ndarray) -> np.ndarray:
    """The OpenCV world-to-camera matrix for a MuJoCo camera at ``pos`` with orientation ``xmat`` (3x3, or
    MuJoCo's flat row-major 9)."""
    r = np.asarray(xmat, dtype=np.float64).reshape(3, 3) @ GL_TO_CV
    view = np.eye(4)
    view[:3, :3] = r.T
    view[:3, 3] = -r.T @ np.asarray(pos, dtype=np.float64)
    return view


def quat_xyzw_to_matrix(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def view_in_splat_frame(view: np.ndarray, rotation_xyzw, translation, scale: float) -> np.ndarray:
    """Re-expresses a world view matrix in the splat's own frame.

    The splat sits in the world by a similarity (``world = s R p + t``). Rendering it in its own frame, with
    the camera moved there, keeps the Gaussians and their view-dependent colour untouched. A uniform scale
    doesn't change the image, only depth: depths from this view are the splat's, and multiply by ``scale``
    to get metres in the world.
    """
    r = quat_xyzw_to_matrix(rotation_xyzw)
    t = np.asarray(translation, dtype=np.float64)
    local = np.eye(4)
    local[:3, :3] = view[:3, :3] @ r
    local[:3, 3] = (view[:3, :3] @ t + view[:3, 3]) / scale
    return local


def project(view: np.ndarray, k: np.ndarray, point) -> tuple[np.ndarray, float]:
    """Pixel coordinates and depth of a world point, for tests and debugging."""
    p = view[:3, :3] @ np.asarray(point, dtype=np.float64) + view[:3, 3]
    uv = (k @ p)[:2] / p[2]
    return uv, float(p[2])
