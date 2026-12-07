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


def test_a_new_model_renders_as_itself_not_as_the_one_before(sim):
    import mujoco

    # Scene tasks compile a new model every episode and set it on the same Sim, after rendering the last one.
    before = sim.render("top", 64, 48)
    sim.model = mujoco.MjModel.from_xml_string(SCENE.replace('rgba="1 0 0 1"', 'rgba="0 1 0 1"'))
    sim.data = mujoco.MjData(sim.model)
    mujoco.mj_forward(sim.model, sim.data)
    after = sim.render("top", 64, 48)
    centre = (24, 32)
    r, g, _ = before.rgb[centre]
    assert r > g + 0.3
    r, g, _ = after.rgb[centre]
    assert g > r + 0.3, after.rgb[centre]


def test_the_near_plane_stays_millimetres_from_the_lens_in_a_big_scene(scene):
    """MuJoCo sets its clipping planes as a share of the scene's extent: with a room-sized collider the near plane
    was 20 cm out, so the wrist camera never saw the jaws or an object between them."""
    import mujoco

    from s2t_worker.sim import Sim

    spec = mujoco.MjSpec.from_file(str(scene))
    spec.worldbody.add_geom(name="room", type=mujoco.mjtGeom.mjGEOM_BOX, size=[10, 10, 0.01], pos=[0, 0, -3], group=4)
    xml = spec.to_xml()
    sim = Sim(scene, xml=xml)
    m = sim.model
    assert m.stat.extent > 5
    assert m.vis.map.znear * m.stat.extent <= 0.005
    assert m.vis.map.zfar * m.stat.extent >= 20
