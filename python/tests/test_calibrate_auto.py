"""Planning automatic calibration shots on the twin: every pose sees the board well and keeps clear of the desk
and itself, moves go in small steps, and a pose into the table is refused."""

import mujoco
import numpy as np
import pytest

from s2t_worker import calibrate_auto as A


@pytest.fixture
def planner(scene):
    spec = mujoco.MjSpec.from_file(str(scene))
    # The real wrist camera's rough mount (as the studio's bundle has it): under the gripper, looking past the jaws.
    spec.body("gripper").add_camera(name="wrist", pos=[0.0441, -0.1042, 0.0267], quat=[-0.0995, 0.0906, -0.3055, 0.9427], fovy=41.1, resolution=[640, 480])
    return A.Planner(spec.compile(), np.array([0.22, 0.0]))


def test_planned_poses_see_the_board_and_keep_clear(planner):
    poses = A.plan_poses(planner, 8, np.random.default_rng(0), samples=20000)
    assert len(poses) == 8
    for q in poses:
        assert planner.good_view(q)
        assert planner.safe(q)
    # Spread out: the views lean by different amounts.
    leans = [planner.view(q)[1] for q in poses]
    assert max(leans) - min(leans) > 15


def test_poses_putting_the_jaws_into_the_table_are_refused(planner):
    rng = np.random.default_rng(1)
    tip = planner.model.site("gripperframe").id
    below = 0
    for _ in range(3000):
        q = rng.uniform(planner.lo, planner.hi)
        planner._set(q)
        if planner.data.site_xpos[tip][2] < 0.0:
            below += 1
            assert not planner.safe(q)
    assert below > 20
    assert planner.safe(planner.model.qpos0[planner.qadr][:5])  # standing upright is fine


def test_moves_go_in_small_steps():
    a, b = np.zeros(5), np.radians([10.0, -30.0, 5.0, 0.0, 90.0])
    path = A.steps(a, b, step_deg=0.6)
    np.testing.assert_allclose(path[-1], b)
    jumps = np.degrees(np.abs(np.diff(np.vstack([a] + path), axis=0)))
    assert jumps.max() <= 0.6 + 1e-9


def test_the_folded_rest_pose_may_start_but_not_fold_further(planner):
    rest = np.radians([3.4, -105.1, 74.3, 75.6, 92.6])  # the real arm at rest: links a centimetre or two apart
    assert not planner.safe(rest)
    planner.tolerate(rest)
    assert planner.safe(rest)
    # Folding further brings the close parts closer: refused. Unfolding is fine.
    assert not planner.safe(rest + np.radians([0, -4, 6, 0, 0]))
    assert planner.safe(rest + np.radians([0, 10, -10, 0, 0]))
