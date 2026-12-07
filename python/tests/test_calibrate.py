"""Calibration from a ChArUco board: each fit checked on synthetic data whose answer is known (board views
drawn through a known camera, gripper poses from a known mount), and the frame conventions checked against
MuJoCo's own camera."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from s2t_worker import calibrate as C

SQUARE_MM = 35.0
W, H = 640, 480
K = np.array([[500.0, 0, 330.0], [0, 505.0, 236.0], [0, 0, 1]])


def view(board_in_cam: np.ndarray, k: np.ndarray = K) -> np.ndarray:
    """The printed board as a pinhole camera ``k`` sees it at ``board_in_cam`` (grey, white elsewhere)."""
    import cv2

    dpi = 200
    img = C.board_image(SQUARE_MM, dpi)
    px = round(SQUARE_MM / 25.4 * dpi)
    margin = px // 2
    s = SQUARE_MM / 1000
    # Board metres to printed pixels, and board metres to camera pixels (a plane's homography).
    to_print = np.array([[px / s, 0, margin], [0, px / s, margin], [0, 0, 1]])
    r, t = board_in_cam[:3, :3], board_in_cam[:3, 3]
    to_cam = k @ np.column_stack([r[:, 0], r[:, 1], t])
    return cv2.warpPerspective(img, to_cam @ np.linalg.inv(to_print), (W, H), borderValue=255)


def looking_at(target: np.ndarray, eye: np.ndarray, up=(0, -1, 0)) -> np.ndarray:
    """The board's pose in an OpenCV camera at ``eye`` looking at ``target`` (both in board coordinates)."""
    z = (target - eye) / np.linalg.norm(target - eye)
    x = np.cross(np.asarray(up, float), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    cam_in_board = C.pose(np.column_stack([x, y, z]), eye)
    return C.invert(cam_in_board)


CENTRE = np.array([0.1225, 0.0875, 0.0])  # the middle of a 7 x 5 board of 35 mm squares


def test_the_board_s_pose_is_recovered_from_one_view():
    truth = looking_at(CENTRE, CENTRE + [0.05, -0.08, -0.35])
    d = C.detect(C.board(SQUARE_MM), view(truth))
    assert d is not None and len(d.ids) >= 20
    found = C.board_in_camera(d, C.Lens(K, np.zeros(5), (W, H), 0.0))
    assert np.linalg.norm(found[:3, 3] - truth[:3, 3]) < 0.003
    assert Rotation.from_matrix(found[:3, :3].T @ truth[:3, :3]).magnitude() < np.radians(0.5)


def test_the_lens_is_recovered_from_views_at_several_angles():
    rng = np.random.default_rng(0)
    b = C.board(SQUARE_MM)
    found = []
    for _ in range(10):
        # Strongly tilted views (up to about 35 degrees), as the capture asks for: near-frontal views can't
        # tell the focal length from the distance.
        eye = CENTRE + [rng.choice([-1, 1]) * rng.uniform(0.1, 0.22), rng.uniform(-0.15, 0.15), -rng.uniform(0.28, 0.4)]
        d = C.detect(b, view(looking_at(CENTRE + [*rng.uniform(-0.02, 0.02, 2), 0], eye)))
        if d is not None:
            found.append(d)
    lens = C.fit_lens(found, (W, H))
    assert lens.rms < 1.0
    assert abs(lens.k[1, 1] - K[1, 1]) / K[1, 1] < 0.02
    assert abs(lens.fovy_deg - np.degrees(2 * np.arctan(H / 2 / K[1, 1]))) < 0.5


def random_pose(rng, spread_m: float, spread_rad: float) -> np.ndarray:
    return C.pose(Rotation.from_rotvec(rng.normal(0, spread_rad, 3)).as_matrix(), rng.normal(0, spread_m, 3))


def test_hand_eye_finds_the_camera_on_the_gripper_and_the_board_on_the_desk():
    rng = np.random.default_rng(1)
    cam_on_gripper = C.pose(Rotation.from_euler("xyz", [170, 5, -20], degrees=True).as_matrix(), [0.01, -0.07, 0.02])
    board_in_base = C.pose(np.eye(3), [0.25, -0.05, 0.0])
    grippers = [C.pose(Rotation.from_euler("xyz", [180, 0, 0], degrees=True).as_matrix(), [0.25, -0.05, 0.3]) @ random_pose(rng, 0.05, 0.3) for _ in range(12)]
    seen = [C.invert(cam_on_gripper) @ C.invert(g) @ board_in_base for g in grippers]
    x, b = C.hand_eye(grippers, seen)
    np.testing.assert_allclose(x, cam_on_gripper, atol=1e-6)
    np.testing.assert_allclose(b, board_in_base, atol=1e-6)


def test_a_calibrated_camera_projects_like_opencv_in_mujoco(scene):
    import mujoco

    rng = np.random.default_rng(2)
    cv_on_gripper = C.pose(Rotation.from_euler("xyz", [160, 10, -30], degrees=True).as_matrix(), [0.01, -0.08, 0.03])
    pos, quat = C.mujoco_camera(cv_on_gripper)
    lens = C.Lens(K, np.zeros(5), (W, H), 0.0)
    spec = mujoco.MjSpec.from_file(str(scene))
    spec.body("gripper").add_camera(name="wrist", pos=pos, quat=quat, fovy=lens.fovy_deg)
    m = spec.compile()
    d = mujoco.MjData(m)
    q = np.array([0.3, -0.5, 0.8, 0.6, -0.4, 0.2])
    g = C.gripper_pose(m, d, q)
    mujoco.mj_forward(m, d)
    c = m.camera("wrist").id
    k = lens.ideal()
    for _ in range(5):
        cam_cv = C.pose(d.cam_xmat[c].reshape(3, 3) @ C.CV_TO_MJ, d.cam_xpos[c])
        np.testing.assert_allclose(cam_cv, g @ cv_on_gripper, atol=1e-9)
        point = cam_cv[:3, 3] + cam_cv[:3, :3] @ np.array([*rng.uniform(-0.05, 0.05, 2), 0.3])
        # MuJoCo's own projection: camera axes from cam_xmat (looking down -Z), the focal length from fovy.
        local = d.cam_xmat[c].reshape(3, 3).T @ (point - d.cam_xpos[c])
        f = H / 2 / np.tan(np.radians(m.cam_fovy[c]) / 2)
        mj = np.array([W / 2 + f * local[0] / -local[2], H / 2 - f * local[1] / -local[2]])
        p = C.invert(cam_cv) @ np.append(point, 1)
        cv = (k @ p[:3])[:2] / p[2]
        np.testing.assert_allclose(mj, cv, atol=1e-6)


def test_applying_writes_the_cameras_and_keeps_the_old_model(scene):
    old = scene.read_text()
    calib = C.Calibration({"front": {"mount": "world", "pos": [0.8, 0.1, 0.2], "quat": [1.0, 0.0, 0.0, 0.0], "lens": {"fovy_deg": 52.5}}}, np.eye(4))
    kept = C.apply_to_mjcf(scene, calib)
    assert kept.read_text() == old
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(scene))
    c = m.camera("front")
    np.testing.assert_allclose(m.cam_pos[c.id], [0.8, 0.1, 0.2])
    assert m.cam_fovy[c.id] == pytest.approx(52.5)
    assert C.apply_to_mjcf(scene, calib) != kept  # a second run never overwrites the first copy


def test_undistorting_an_ideal_frame_changes_nothing():
    img = view(looking_at(CENTRE, CENTRE + [0, 0, -0.35]))
    lens = C.Lens(np.array([[505.0, 0, W / 2], [0, 505.0, H / 2], [0, 0, 1]]), np.zeros(5), (W, H), 0.0)
    out = C.undistort(img, lens)
    assert np.abs(out.astype(int) - img.astype(int)).mean() < 1.0


def test_shots_that_disagree_are_dropped_and_the_rest_recover_the_mount():
    rng = np.random.default_rng(3)
    cam_on_gripper = C.pose(Rotation.from_euler("xyz", [170, 5, -20], degrees=True).as_matrix(), [0.01, -0.07, 0.02])
    board_in_base = C.pose(np.eye(3), [0.25, -0.05, 0.0])
    grippers = [C.pose(Rotation.from_euler("xyz", [180, 0, 0], degrees=True).as_matrix(), [0.25, -0.05, 0.3]) @ random_pose(rng, 0.05, 0.3) for _ in range(14)]
    seen = [C.invert(cam_on_gripper) @ C.invert(g) @ board_in_base for g in grippers]
    # Three shots whose joint reads are stale: the gripper had turned 30 degrees before the frame was taken.
    bad = [2, 7, 11]
    for i in bad:
        seen[i] = C.invert(cam_on_gripper) @ C.invert(grippers[i] @ C.pose(Rotation.from_rotvec([0, 0, np.radians(30)]).as_matrix(), np.zeros(3))) @ board_in_base
    lens = C.Lens(K, np.zeros(5), (W, H), 0.0)
    corners = C.board(SQUARE_MM).getChessboardCorners()

    def error(i, x, b):
        predicted = C.invert(x) @ C.invert(grippers[i]) @ b
        a = (predicted[:3, :3] @ corners.T).T + predicted[:3, 3]
        o = (seen[i][:3, :3] @ corners.T).T + seen[i][:3, 3]
        pa, po = (K @ a.T).T, (K @ o.T).T
        return float(np.linalg.norm(pa[:, :2] / pa[:, 2:] - po[:, :2] / po[:, 2:], axis=1).mean())

    x, b, kept = C.robust_hand_eye(grippers, seen, error)
    assert sorted(np.flatnonzero(~kept).tolist()) == bad
    np.testing.assert_allclose(x, cam_on_gripper, atol=1e-6)
    np.testing.assert_allclose(b, board_in_base, atol=1e-6)
    assert lens.fovy_deg > 0


def test_a_shot_waits_until_the_joints_have_held_still():
    steady = C.Steady(degrees=0.3, seconds=0.5)
    q = np.zeros(6)
    assert not steady(q, 0.0)
    assert not steady(q + 0.1, 0.3)  # within the tolerance: still counting from 0
    assert steady(q + 0.2, 0.6)
    assert not steady(q + 2.0, 0.7)  # moved: starts again
    assert not steady(q + 2.0, 1.0)
    assert steady(q + 2.1, 1.25)
