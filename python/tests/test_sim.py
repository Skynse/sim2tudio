import numpy as np
import pytest


SCENE = """
<mujoco>
  <worldbody>
    <camera name="top" pos="0 0 1" fovy="60" resolution="64 48"/>
    <geom name="cube" type="box" size="0.05 0.05 0.05" pos="0 0 0.05" rgba="1 0 0 1"/>
    <geom name="desk" type="box" size="1 1 0.01" pos="0 0 -0.01" group="4" rgba="0 0 1 1"/>
    <body name="ball" pos="0.3 0 0.5"><freejoint/><geom type="sphere" size="0.02"/></body>
  </worldbody>
</mujoco>
"""


@pytest.fixture
def sim():
    from s2t_worker.sim import Sim

    try:
        s = Sim(None, xml=SCENE)
        s.render("top", 64, 48)
    except Exception as e:  # no EGL/OSMesa on this machine
        pytest.skip(f"MuJoCo can't render here: {e}")
    yield s
    s.close()


def test_visible_geoms_render_with_metric_depth_and_hidden_ones_dont(sim):
    f = sim.render("top", 64, 48)
    centre, corner = (24, 32), (2, 2)
    assert f.hit[centre] and f.rgb[centre][0] > 0.3
    assert np.isclose(f.depth[centre], 0.9, atol=0.01)  # camera at 1 m, cube top at 0.1 m
    # The desk is in the hidden group: nothing is drawn at the corner.
    assert not f.hit[corner]


def test_a_state_can_be_rendered_instead_of_the_initial_one():
    from s2t_worker.sim import Sim

    qpos = [0.0, 0.0, 0.5, 1, 0, 0, 0]  # the ball moved over the cube
    try:
        s = Sim(None, qpos=qpos, xml=SCENE)
    except Exception as e:
        pytest.skip(str(e))
    assert np.allclose(s.data.xpos[1], [0, 0, 0.5])
    with pytest.raises(ValueError):
        Sim(None, qpos=[0.0], xml=SCENE)


def test_camera_view_matches_mujocos_projection(sim):
    from s2t_worker.cameras import intrinsics, project

    k = intrinsics(sim.fovy("top"), 64, 48)
    uv, depth = project(sim.view("top"), k, [0, 0, 0.1])
    assert np.allclose(uv, [32, 24]) and np.isclose(depth, 0.9)
