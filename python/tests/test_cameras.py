import numpy as np

from s2t_worker.cameras import intrinsics, project, quat_xyzw_to_matrix, view_from_mujoco, view_in_splat_frame


def looking_down(height=1.0):
    # A MuJoCo camera above the origin with identity orientation looks down -Z, with +Y up in the image.
    return view_from_mujoco([0, 0, height], np.eye(3))


def test_a_point_ahead_lands_in_the_centre_at_its_distance():
    k = intrinsics(60, 640, 480)
    uv, depth = project(looking_down(), k, [0, 0, 0])
    assert np.allclose(uv, [320, 240])
    assert np.isclose(depth, 1.0)


def test_image_axes_follow_opencv():
    k = intrinsics(60, 640, 480)
    right, _ = project(looking_down(), k, [0.1, 0, 0])
    up, _ = project(looking_down(), k, [0, 0.1, 0])
    assert right[0] > 320  # world +X is image right
    assert up[1] < 240  # camera +Y (up) is image up, i.e. smaller rows


def test_vertical_fov_spans_the_image_height():
    k = intrinsics(90, 100, 100)
    edge, _ = project(looking_down(), k, [0, 1.0, 0])  # 45 degrees off axis at 1 m
    assert np.isclose(edge[1], 0.0)


def test_the_splat_frame_view_sees_the_same_pixels_at_scaled_depth():
    rot = [0.1, -0.2, 0.3, 0.9]
    rot = np.array(rot) / np.linalg.norm(rot)
    t, s = np.array([0.2, -0.1, 0.05]), 2.5
    view = view_from_mujoco([0.4, 0.3, 0.6], quat_xyzw_to_matrix([0.3, 0.1, 0.2, 0.9]))
    local_view = view_in_splat_frame(view, rot, t, s)
    k = intrinsics(50, 320, 240)
    p_local = np.array([0.05, 0.02, -0.03])
    p_world = s * quat_xyzw_to_matrix(rot) @ p_local + t
    uv_world, d_world = project(view, k, p_world)
    uv_local, d_local = project(local_view, k, p_local)
    assert np.allclose(uv_world, uv_local)
    assert np.isclose(d_world, d_local * s)
