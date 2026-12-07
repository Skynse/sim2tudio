import numpy as np
import pytest

from s2t_worker import tasks


SCENE = """
<mujoco>
  <worldbody>
    <camera name="top" pos="0 0 1" fovy="60"/>
    <geom name="cube" type="box" size="0.1 0.1 0.1" pos="0 0 0.1" rgba="1 0 0 1"/>
    <geom name="desk" type="box" size="1 1 0.01" pos="0 0 -0.01" group="4" rgba="0 0 1 1"/>
  </worldbody>
</mujoco>
"""


def test_render_options_default_to_mujoco_and_parse():
    base = {"name": "t", "instruction": "pick", "object": {"name": "cube", "x": [0, 0], "y": [0, 0]}}
    assert tasks.parse(base).render.engine == "mujoco"
    t = tasks.parse({**base, "render": {"engine": "rt", "spp": 8, "denoiser": "oidn"}})
    assert (t.render.engine, t.render.spp, t.render.denoiser) == ("rt", 8, "oidn")
    with pytest.raises(ValueError):
        tasks.parse({**base, "render": {"engine": "povray"}})
    with pytest.raises(ValueError):
        tasks.parse({**base, "render": {"spp": 0}})


def test_cube_faces_go_into_sapiens_slots_the_right_way_round():
    from s2t_worker.raytrace import sapien_cube_slots

    # A face image per world direction, with a marked top-left pixel, as rendered (OpenCV, +Z up on side faces).
    faces = {k: np.zeros((4, 4, 3), np.uint8) for k in ("px", "nx", "py", "ny", "pz", "nz")}
    for i, f in enumerate(faces.values()):
        f[...] = i
        f[0, 0] = 255
    slots = sapien_cube_slots(faces)
    # SAPIEN takes world +Y in its "pz" slot and +Z in "py"; the up and down faces are turned half a turn.
    assert slots["px"][0, 0, 0] == 255 and slots["px"][1, 1, 0] == 0
    assert slots["pz"][1, 1, 0] == 2 and slots["pz"][0, 0, 0] == 255
    assert slots["py"][1, 1, 0] == 4 and slots["py"][-1, -1, 0] == 255
    assert slots["ny"][1, 1, 0] == 5 and slots["ny"][-1, -1, 0] == 255


@pytest.fixture
def traced():
    import mujoco

    from s2t_worker.raytrace import RayTracer, RenderOptions

    m = mujoco.MjModel.from_xml_string(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    try:
        rt = RayTracer(RenderOptions(engine="rt", spp=4, denoiser="none"), env_faces=None)
        rt.render(m, d, "top", 32, 24)
    except Exception as e:  # no Vulkan ray tracing here
        pytest.skip(f"SAPIEN can't ray-trace here: {e}")
    return rt, m, d


def test_ray_traced_objects_have_metric_depth_and_colliders_are_surfaces(traced):
    rt, m, d = traced
    f = rt.render(m, d, "top", 64, 48)
    # The cube's top is 0.8 m below the camera, in the middle; the desk collider shows around it.
    assert f.hit[24, 32] and not f.surface[24, 32]
    assert f.depth[24, 32] == pytest.approx(0.8, abs=0.01)
    assert f.surface[2, 2] and not f.hit[2, 2]
    r, g, b = f.rgb[24, 32]
    assert r > 2 * max(g, b)


def test_objects_darken_the_surfaces_they_shade(traced):
    rt, m, d = traced
    f = rt.render(m, d, "top", 64, 48)
    # Somewhere around the cube the desk gets clearly less light than with the cube gone (its shadow); in the
    # corners it gets the same.
    yy, xx = np.mgrid[:48, :64]
    r = np.hypot(yy - 24, xx - 32)
    ring = (r > 7) & (r < 14) & f.surface
    assert f.shade[ring].min() < 0.8
    assert np.median(f.shade[:4, :4]) == pytest.approx(1.0, abs=0.08)


def test_a_new_model_is_picked_up(traced):
    import mujoco

    rt, m, d = traced
    m2 = mujoco.MjModel.from_xml_string(SCENE.replace('pos="0 0 0.1"', 'pos="0.35 0 0.1"'))
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)
    f = rt.render(m2, d2, "top", 64, 48)
    assert not f.hit[24, 32]
