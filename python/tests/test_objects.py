"""The object library: survey measurements, the catalog, and library objects in tasks. The models are built
here, in the fetched models' layout (a visual mesh in group 2, convex collision pieces in group 3), so the
tests don't need the downloaded bank."""

from pathlib import Path

import numpy as np
import pytest

from s2t_worker.objects import catalog, survey


def box_obj(path: Path, lo, hi):
    """Writes an axis-aligned box as an OBJ mesh."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    corners = [[(lo, hi)[i >> k & 1][k] for k in range(3)] for i in range(8)]
    faces = [(1, 3, 4, 2), (5, 6, 8, 7), (1, 2, 6, 5), (3, 7, 8, 4), (1, 5, 7, 3), (2, 4, 8, 6)]
    lines = [f"v {x} {y} {z}" for x, y, z in corners] + [f"f {' '.join(map(str, f))}" for f in faces]
    path.write_text("\n".join(lines) + "\n")


def model(folder: Path, pieces) -> Path:
    """A library model whose collision is ``pieces`` (boxes as (lo, hi)) and whose visual mesh is the first."""
    folder.mkdir(parents=True)
    meshes, geoms = [], []
    for i, (lo, hi) in enumerate(pieces):
        box_obj(folder / f"c{i}.obj", lo, hi)
        meshes.append(f'<mesh name="c{i}" file="c{i}.obj"/>')
        geoms.append(f'<geom mesh="c{i}" type="mesh" group="3"/>')
    box_obj(folder / "visual.obj", *pieces[0])
    folder.joinpath("model.xml").write_text(
        f"""<mujoco model="model"><asset><mesh name="visual" file="visual.obj"/>{''.join(meshes)}</asset>
        <worldbody><body name="model">
          <geom mesh="visual" type="mesh" contype="0" conaffinity="0" group="2"/>{''.join(geoms)}
        </body></worldbody></mujoco>"""
    )
    return folder / "model.xml"


def block(folder: Path) -> Path:
    """A 6 x 3 x 4 cm block, scanned off-centre and turned 30 degrees, as scans are."""
    c, s = np.cos(np.radians(30)), np.sin(np.radians(30))
    folder.mkdir(parents=True)
    pts = np.array([[x, y, z] for x in (-0.03, 0.03) for y in (-0.015, 0.015) for z in (0.0, 0.04)])
    pts = pts @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]).T + [0.05, -0.02, 0.0]
    obj = "\n".join(f"v {x} {y} {z}" for x, y, z in pts) + "\n"
    # Faces of the convex hull, by corner index (x, y, z bits as above).
    faces = [(1, 2, 4, 3), (5, 7, 8, 6), (1, 5, 6, 2), (3, 4, 8, 7), (1, 3, 7, 5), (2, 6, 8, 4)]
    obj += "\n".join(f"f {' '.join(map(str, f))}" for f in faces) + "\n"
    for name in ("visual.obj", "c0.obj"):
        folder.joinpath(name).write_text(obj)
    folder.joinpath("model.xml").write_text(
        """<mujoco model="model"><asset><mesh name="visual" file="visual.obj"/><mesh name="c0" file="c0.obj"/></asset>
        <worldbody><body name="model">
          <geom mesh="visual" type="mesh" contype="0" conaffinity="0" group="2"/>
          <geom mesh="c0" type="mesh" group="3"/>
        </body></worldbody></mujoco>"""
    )
    return folder / "model.xml"


def tray(folder: Path) -> Path:
    """An open tray, 12 x 8 cm outside, 3 cm tall, with 5 mm walls and floor."""
    w, t = 0.005, 0.005
    return model(
        folder,
        [
            ((-0.06, -0.04, 0.0), (0.06, 0.04, t)),  # floor
            ((-0.06, -0.04, 0.0), (-0.06 + w, 0.04, 0.03)),
            ((0.06 - w, -0.04, 0.0), (0.06, 0.04, 0.03)),
            ((-0.06, -0.04, 0.0), (0.06, -0.04 + w, 0.03)),
            ((-0.06, 0.04 - w, 0.0), (0.06, 0.04, 0.03)),
        ],
    )


def ring(inner: float, outer: float, z0: float, z1: float) -> list:
    """Four boxes framing a square hole: a step of a terraced bowl."""
    return [
        ((-outer, -outer, z0), (outer, -inner, z1)),
        ((-outer, inner, z0), (outer, outer, z1)),
        ((-outer, -inner, z0), (-inner, inner, z1)),
        ((inner, -inner, z0), (outer, inner, z1)),
    ]


def sloped_bowl(folder: Path) -> Path:
    """A bowl whose sides slope: a 4 x 4 cm floor 5 mm up, terraces rising to 3 cm, a 5 cm rim; 14 cm across."""
    return model(
        folder,
        [((-0.07, -0.07, 0.0), (0.07, 0.07, 0.005))]
        + ring(0.02, 0.045, 0.0, 0.015)
        + ring(0.045, 0.065, 0.0, 0.03)
        + ring(0.065, 0.07, 0.0, 0.05),
    )


def test_survey_measures_a_block_in_its_own_frame(tmp_path):
    s = survey.survey(block(tmp_path / "block"))
    assert s.size == pytest.approx((0.06, 0.03, 0.04), abs=2e-3)
    assert s.upright and not s.rolls and s.interior is None
    assert survey.MASS_RANGE[0] <= s.mass_kg <= survey.MASS_RANGE[1]
    # In its canonical frame the block's centre is the origin: the scan's offset and turn are undone.
    obj = catalog.LibraryObject("block", tmp_path / "block" / "model.xml", "block", ("item",), s.size, s.mass_kg, 350.0, s.inner_pos, s.inner_quat)
    import mujoco

    spec = mujoco.MjSpec()
    b = spec.worldbody.add_body(name="thing")
    b.add_freejoint()
    catalog.apply(spec, "thing", obj)
    m = spec.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    pts = survey.collision_points(m, d)
    assert np.ptp(pts, 0) == pytest.approx((0.06, 0.03, 0.04), abs=2e-3)
    assert (pts.max(0) + pts.min(0)) / 2 == pytest.approx((0, 0, 0), abs=2e-3)


def test_survey_finds_a_trays_interior_and_not_a_blocks(tmp_path):
    s = survey.survey(tray(tmp_path / "tray"))
    assert s.interior is not None
    assert s.interior["floor"] == pytest.approx(0.005, abs=0.004)
    assert s.interior["rim"] == pytest.approx(0.03, abs=0.004)
    # The opening is the inside of the walls, about 11 x 7 cm, in the frame whose x is the long side.
    assert 2 * s.interior["half"][0] == pytest.approx(0.11, abs=0.01)
    assert 2 * s.interior["half"][1] == pytest.approx(0.07, abs=0.01)
    assert survey.survey(block(tmp_path / "block")).interior is None


def test_a_sloped_bowls_floor_is_its_bottom_where_things_come_to_rest(tmp_path):
    s = survey.survey(sloped_bowl(tmp_path / "bowl"))
    assert s.interior is not None
    assert s.interior["floor"] == pytest.approx(0.005, abs=0.004)


def test_apply_swaps_objects_without_keeping_the_old_ones_assets(tmp_path):
    import mujoco

    s1, s2 = survey.survey(block(tmp_path / "a")), survey.survey(tray(tmp_path / "b"))
    a = catalog.LibraryObject("a", tmp_path / "a" / "model.xml", "a", ("item",), s1.size, s1.mass_kg, 350.0, s1.inner_pos, s1.inner_quat)
    b = catalog.LibraryObject("b", tmp_path / "b" / "model.xml", "b", ("bin",), s2.size, s2.mass_kg, 350.0, s2.inner_pos, s2.inner_quat)
    spec = mujoco.MjSpec()
    body = spec.worldbody.add_body(name="thing")
    body.add_freejoint()
    body.add_geom(size=[0.01, 0, 0])  # the scene's own object, replaced
    counts = []
    for obj in (a, b, a):
        catalog.apply(spec, "thing", obj)
        m = spec.compile()
        counts.append(m.nmesh)
    assert counts == [2, 6, 2]
    assert m.ngeom == 2


def test_catalog_parses_selects_and_rejects_bad_entries(tmp_path):
    row = {
        "id": "mug",
        "model": "gso/models/mug/model.xml",
        "name": "red mug",
        "tags": ["container", "cup"],
        "size": [0.12, 0.09, 0.13],
        "mass_kg": 0.1,
        "density": 300.0,
        "inner_pos": [0, 0, 0],
        "inner_quat": [1, 0, 0, 0],
        "interior": {"centre": [0, 0], "half": [0.03, 0.03], "floor": 0.01, "rim": 0.13},
    }
    item = {**row, "id": "pen", "name": "pen", "tags": ["item"], "interior": None, "size": [0.14, 0.01, 0.01]}
    item.pop("interior")
    cat = catalog.parse({"object": [row, item]}, tmp_path)
    assert cat.objects["mug"].container and not cat.objects["pen"].container
    assert cat.objects["mug"].model == tmp_path / "gso/models/mug/model.xml"
    assert [o.id for o in cat.select(["cup", "item"])] == ["mug", "pen"]
    assert [o.id for o in cat.select(["item", "cup"], exclude=["container"])] == ["pen"]
    # An id selects its one object, so a task can name exactly what it uses.
    assert [o.id for o in cat.select(["mug"])] == ["mug"]
    assert [o.id for o in cat.select(["cup"], exclude=["mug"])] == []
    with pytest.raises(ValueError, match="twice"):
        catalog.parse({"object": [row, row]}, tmp_path)
    with pytest.raises(ValueError, match="long >= short"):
        catalog.parse({"object": [{**row, "size": [0.05, 0.09, 0.1]}]}, tmp_path)
    with pytest.raises(ValueError, match="lacks"):
        catalog.parse({"object": [{k: v for k, v in row.items() if k != "density"}]}, tmp_path)


def library_task(tmp_path, scene_task: dict, obj_folder) -> tuple:
    """A task drawing ``obj_folder``'s model from a one-object catalog written next to it."""
    import tomllib  # noqa: F401  (the catalog is TOML)

    from s2t_worker import tasks
    from s2t_worker.objects.grasps import from_survey

    s = survey.survey(obj_folder)
    obj = from_survey({**s.__dict__}, obj_folder)
    toml = f"""[[object]]
id = "thing"
model = "{obj_folder}"
name = "green block"
tags = ["item"]
size = {list(obj.size)}
mass_kg = {obj.mass_kg}
density = {obj.density}
inner_pos = {list(obj.inner_pos)}
inner_quat = {list(obj.inner_quat)}
grasp_rate = 1.0
"""
    (tmp_path / "catalog.toml").write_text(toml)
    raw = {**scene_task, "library": {"catalog": str(tmp_path / "catalog.toml"), "tags": ["item"]}}
    return tasks.parse(raw), obj


PICK = {
    "name": "pick_thing",
    "instruction": "pick up the {object}",
    "expert": "pick",
    "object": {"name": "cube", "x": [0.2, 0.24], "y": [-0.05, 0.05], "yaw_deg": [-30, 30]},
}


def test_a_library_object_starts_resting_on_the_desk_at_its_own_height(scene, tmp_path):
    import numpy as np

    from s2t_worker import tasks
    from s2t_worker.bundle import Bundle
    from s2t_worker.generate import Generator

    task, obj = library_task(tmp_path, PICK, block(tmp_path / "block"))
    gen = Generator(Bundle(scene, None, [], None), task, render=False)
    rng = np.random.default_rng(0)
    episode = tasks.sample(task, rng)
    assert episode.instruction == "pick up the green block" and episode.library_object.id == "thing"
    gen._reset(episode, rng)
    # Standing as surveyed: centre at half its height, upright, not knocked over by being placed inside the desk.
    assert gen.sim.data.xpos[gen.body][2] == pytest.approx(obj.size[2] / 2, abs=0.003)
    assert gen.sim.data.xmat[gen.body].reshape(3, 3)[2, 2] > 0.99


def test_the_pick_expert_picks_a_library_object(scene, tmp_path):
    from s2t_worker.bundle import Bundle
    from s2t_worker.generate import Generator

    task, _ = library_task(tmp_path, PICK, block(tmp_path / "block"))
    gen = Generator(Bundle(scene, None, [], None), task, render=False)
    assert sum(gen.run(seed).success for seed in range(4)) >= 3


def test_an_objects_frame_has_its_longer_side_along_x_however_its_vertices_bunch(tmp_path):
    # A prism 5.4 cm along x and 5.5 cm along y whose vertices crowd its x ends (as scan pieces' do on round
    # objects): the vertex spread says x is the main direction, but y is the longer side and must become x.
    folder = tmp_path / "squarish"
    folder.mkdir()
    ys = np.linspace(-0.0275, 0.0275, 12)
    ring = [(0.027, y) for y in ys] + [(-0.027, y) for y in ys[::-1]]
    n = len(ring)
    verts = [(x, y, z) for z in (0.0, 0.09) for x, y in ring]
    faces = [list(range(n, 0, -1)), list(range(n + 1, 2 * n + 1))] + [[i + 1, (i + 1) % n + 1, (i + 1) % n + n + 1, i + n + 1] for i in range(n)]
    obj = "".join(f"v {x} {y} {z}\n" for x, y, z in verts) + "".join(f"f {' '.join(map(str, f))}\n" for f in faces)
    for name in ("visual.obj", "c0.obj"):
        folder.joinpath(name).write_text(obj)
    folder.joinpath("model.xml").write_text(
        """<mujoco model="model"><asset><mesh name="visual" file="visual.obj"/><mesh name="c0" file="c0.obj"/></asset>
        <worldbody><body name="model"><geom mesh="visual" type="mesh" contype="0" conaffinity="0" group="2"/>
        <geom mesh="c0" type="mesh" group="3"/></body></worldbody></mujoco>"""
    )
    s = survey.survey(folder / "model.xml")
    assert s.size[0] >= s.size[1]
    assert s.size[:2] == pytest.approx((0.055, 0.054), abs=1e-3)


def test_tall_items_only_fit_containers_deep_and_wide_enough_to_keep_them_standing():
    from s2t_worker.objects import scene

    def obj(name, size, interior=None):
        return catalog.LibraryObject(name, Path("x.xml"), name, ("item",), size, 0.1, 350.0, (0, 0, 0), (1, 0, 0, 0), interior=interior)

    saucer = obj("saucer", (0.14, 0.14, 0.02), {"centre": [0, 0], "half": [0.05, 0.05], "floor": 0.004, "rim": 0.02})
    bowl = obj("bowl", (0.14, 0.14, 0.07), {"centre": [0, 0], "half": [0.05, 0.05], "floor": 0.006, "rim": 0.07})
    snug = obj("snug", (0.07, 0.07, 0.08), {"centre": [0, 0], "half": [0.031, 0.031], "floor": 0.006, "rim": 0.08})
    bottle = obj("bottle", (0.05, 0.05, 0.10))
    block = obj("block", (0.05, 0.05, 0.03))
    assert scene.fits(block, saucer) is not None
    assert scene.fits(bottle, saucer) is None  # it would tip over in a shallow dish
    assert scene.fits(bottle, bowl) is not None
    # A tall item swings as it's carried, so it needs room to spare that a short one doesn't.
    assert scene.fits(block, snug) is not None
    assert scene.fits(bottle, snug) is None
