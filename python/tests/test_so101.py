import numpy as np

from s2t_worker import so101


def test_lerobot_units_round_trip():
    q = np.array([0.1, -0.5, 1.2, -1.0, 2.0, 0.7])
    v = so101.to_lerobot(q)
    assert np.isclose(v[1], -28.6479, atol=1e-3)  # degrees
    assert np.allclose(so101.from_lerobot(v), q, atol=1e-5)


def test_the_gripper_spans_zero_to_a_hundred():
    lo, hi = so101.GRIPPER_RANGE
    assert np.isclose(so101.to_lerobot([0, 0, 0, 0, 0, lo])[5], 0, atol=1e-3)
    assert np.isclose(so101.to_lerobot([0, 0, 0, 0, 0, hi])[5], 100, atol=1e-3)
