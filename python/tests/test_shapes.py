import mujoco
import numpy as np
import pytest

from s2t_worker import shapes

SCENE = """<mujoco><worldbody>
  <geom type="plane" size="1 1 0.1"/>
  <body name="thing" pos="0 0 0.05"><freejoint/><geom name="thing" type="box" size="0.02 0.02 0.02" mass="0.05"/></body>
</worldbody></mujoco>"""


def settle(shape: shapes.Shape, seconds=1.0):
    spec = mujoco.MjSpec.from_string(SCENE)
    shapes.apply(spec, "thing", shape)
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[2] = shape.height / 2 + 0.002
    for _ in range(int(seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    return m, d


def test_random_shapes_stay_in_their_ranges_and_fit_the_gripper():
    ranges = shapes.ShapeRanges(max_grip=0.04)
    rng = np.random.default_rng(0)
    drawn = [shapes.random_shape(ranges, rng) for _ in range(300)]
    assert {s.kind for s in drawn} == set(shapes.KINDS)
    for s in drawn:
        assert s.length >= s.width and s.grip <= 0.04
        assert ranges.mass_kg[0] <= s.mass_kg <= ranges.mass_kg[1]
        if s.kind == "cylinder":
            assert s.length == s.width
        if s.kind == "lying_cylinder":
            assert s.height == s.width


@pytest.mark.parametrize("kind", shapes.KINDS)
def test_each_kind_rests_at_its_described_height_with_its_long_side_along_x(kind):
    shape = shapes.Shape(kind, 0.08 if kind != "cylinder" else 0.03, 0.03, 0.03 if kind == "lying_cylinder" else 0.05, 0.05, 1.0, (1, 0, 0, 1))
    m, d = settle(shape)
    assert d.qpos[2] == pytest.approx(shape.height / 2, abs=0.002)
    g = m.geom("thing").id
    # The geom's world-axis extent along x and y, from its bounding box corners.
    centre, half = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half + centre
    world = corners @ d.geom_xmat[g].reshape(3, 3).T
    lo, hi = world.min(0), world.max(0)
    assert hi[0] - lo[0] == pytest.approx(shape.length, abs=0.002)
    assert hi[1] - lo[1] == pytest.approx(shape.width, abs=0.002)
    assert m.body_mass[m.body("thing").id] == pytest.approx(0.05)


def test_the_description_is_the_same_for_a_footprint_turned_half_a_turn():
    s = shapes.Shape("box", 0.06, 0.02, 0.03, 0.05, 1.0, (1, 0, 0, 1))
    a = shapes.describe(s, (0.2, 0.05), 0.3, (0.25, -0.1))
    b = shapes.describe(s, (0.2, 0.05), 0.3 + np.pi, (0.25, -0.1))
    assert a == pytest.approx(b, abs=1e-6)
    assert len(a) == len(shapes.STATE_NAMES)
    assert a[[0, 1, 2, 3, 4, 7, 8]] == pytest.approx([0.2, 0.05, 0.06, 0.02, 0.03, 0.25, -0.1])


def test_bad_ranges_are_refused():
    with pytest.raises(ValueError):
        shapes.ShapeRanges(kinds=("sphere",))
    with pytest.raises(ValueError):
        shapes.ShapeRanges(height=(0.05, 0.01))


def test_a_rotation_description_adds_the_target_direction_and_ignores_half_turns():
    s = shapes.Shape("box", 0.08, 0.03, 0.03, 0.05, 1.0, (1, 0, 0, 1))
    a = shapes.describe(s, (0.2, 0.05), 0.3, (0.2, 0.05), target_yaw=1.1)
    b = shapes.describe(s, (0.2, 0.05), 0.3, (0.2, 0.05), target_yaw=1.1 + np.pi)
    assert len(a) == len(shapes.ROTATE_STATE_NAMES) == len(shapes.STATE_NAMES) + 2
    assert np.allclose(a, b) and np.allclose(a[-2:], [np.cos(2.2), np.sin(2.2)])


def test_min_aspect_keeps_every_object_clearly_longer_than_wide():
    ranges = shapes.ShapeRanges(kinds=("box", "lying_cylinder"), min_aspect=1.6)
    rng = np.random.default_rng(0)
    assert all(s.length >= 1.6 * s.width for s in (shapes.random_shape(ranges, rng) for _ in range(300)))
