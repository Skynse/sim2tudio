"""Shared fixtures: a small SO-101 scene built the way the studio compiles one (the vendored robot, a static
table in the hidden group, a free cube, a camera, and the studio's grasp-friendly solver options)."""

from pathlib import Path

import pytest

ROBOT = Path(__file__).resolve().parents[2] / "assets/robots/so101/so101.xml"


def so101_scene(path: Path, with_camera: bool = True) -> Path:
    import mujoco

    spec = mujoco.MjSpec.from_file(str(ROBOT))
    spec.meshdir = str(ROBOT.parent / spec.meshdir)
    # Matches s2t_sim::build::grasp_physics.
    spec.option.timestep = 0.002
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.noslip_iterations = 3
    world = spec.worldbody
    world.add_geom(name="Table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.4, 0.6, 0.02], pos=[0.3, 0, -0.02], group=4)
    cube = world.add_body(name="cube", pos=[0.25, 0, 0.02])
    cube.add_freejoint()
    cube.add_geom(name="cube", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.02] * 3, mass=0.05, rgba=[0.8, 0.3, 0.2, 1])
    if with_camera:
        world.add_camera(name="front", pos=[0.6, 0, 0.35], xyaxes=[0, 1, 0, -0.5, 0, 0.87], fovy=60)
    spec.compile()
    path.write_text(spec.to_xml())
    return path


@pytest.fixture
def scene(tmp_path):
    return so101_scene(tmp_path / "scene.xml")
