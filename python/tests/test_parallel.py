"""Parallel episodes: screening on several processes gives what playing the seeds one by one does, and a
screened seed played again (as generation records it) is the same episode."""

from pathlib import Path

import numpy as np

from s2t_worker import parallel
from s2t_worker.bundle import Bundle
from s2t_worker.generate import Generator

from test_generate import shape_task


def test_screening_in_parallel_matches_playing_seeds_one_by_one(scene):
    bundle, task = Bundle(scene, None, [], None), shape_task()
    seeds = list(range(4))
    serial = Generator(bundle, task, render=False)
    expected = [(r.seed, r.success, r.instruction) for r in map(serial.run, seeds)]
    got = [(r.seed, r.success, r.instruction) for r in parallel.screen(bundle, task, seeds, processes=2)]
    assert got == expected


def test_a_seed_played_again_is_the_same_episode(scene):
    gen = Generator(Bundle(scene, None, [], None), shape_task(), render=False)
    first: list[dict] = []
    gen.run(3, on_frame=first.append)
    gen.run(1)  # Another episode in between must not leak into the replay.
    again: list[dict] = []
    gen.run(3, on_frame=again.append)
    assert len(first) == len(again)
    assert all(np.array_equal(a["action"], b["action"]) and np.array_equal(a["observation.state"], b["observation.state"]) for a, b in zip(first, again))


def _live(out: str) -> list[dict]:
    import json

    return [json.loads(x)["live"] for x in out.splitlines() if x.startswith('{"live"')]


def test_live_screening_streams_each_episodes_geometry_and_poses(scene, tmp_path, capsys):
    import time

    import numpy as np

    bundle, task = Bundle(scene, None, [], None), shape_task()
    live = tmp_path / "live"
    lines: list[dict] = []

    def read(until):
        # The relay prints from its own thread, so wait a moment for what's been sent.
        for _ in range(100):
            lines.extend(_live(capsys.readouterr().out))
            if until():
                return
            time.sleep(0.02)

    screened = parallel.screen(bundle, task, [0, 1, 2], processes=1, live=live)
    first = next(screened)
    read(lambda: any("success" in m for m in lines))
    start = next(m for m in lines if "geoms" in m)
    poses = [m["poses"] for m in lines if "poses" in m]
    nbody = len(poses[0])
    assert poses and all(len(p) == nbody and all(len(b) == 7 for b in p) for p in poses)
    geoms = start["geoms"]
    assert all(0 <= g["body"] < nbody for g in geoms)
    # The arm's visual meshes, written out while the episode shows, and the shape task's box.
    meshes = [g["mesh"] for g in geoms if "mesh" in g]
    assert len(meshes) >= 10 and all(Path(p).exists() for p in meshes)
    nv, nf, nuv = np.frombuffer(Path(meshes[0]).read_bytes()[:12], dtype="<u4")
    assert Path(meshes[0]).stat().st_size == 12 + 12 * nv + 12 * nf + 8 * nuv
    assert any(g.get("shape") == "box" for g in geoms)
    rest = list(screened)
    read(lambda: sum("success" in m for m in lines) == 3)
    starts = [m for m in lines if "geoms" in m]
    assert [m["seed"] for m in starts] == [0, 1, 2]
    # Later episodes reuse the same mesh files: one per distinct mesh, however many episodes.
    assert {g["mesh"] for g in starts[2]["geoms"] if "mesh" in g} == set(meshes)
    assert {m["seed"]: m["success"] for m in lines if "success" in m} == {r.seed: r.success for r in [first, *rest]}
    # Nothing is left behind once screening ends.
    assert not list(live.glob("*.mesh")) and not list(live.glob("*.tex"))


def test_live_screening_on_several_processes_gives_each_its_own_slot(scene, tmp_path, capsys):
    list(parallel.screen(Bundle(scene, None, [], None), shape_task(), range(4), processes=2, live=tmp_path / "live"))
    starts = [m for m in _live(capsys.readouterr().out) if "geoms" in m]
    assert sorted(m["seed"] for m in starts) == [0, 1, 2, 3]
    assert {m["slot"] for m in starts} == {0, 1}


def test_a_textured_mesh_streams_its_texture_and_uvs(tmp_path):
    import mujoco

    # A scanned object's texture is an atlas: mostly black, with the object's colours in islands its UVs cover.
    spec = mujoco.MjSpec.from_string("""
    <mujoco><asset>
      <mesh name="m" vertex="0 0 0  0.1 0 0  0 0.1 0  0 0 0.1" face="0 2 1  0 1 3  0 3 2  1 2 3"
            texcoord="0.8 0.8  0.9 0.8  0.8 0.9  0.9 0.9"/>
      <material name="paint" texture="atlas"/>
    </asset><worldbody><body name="b"><freejoint/>
      <geom type="mesh" mesh="m" material="paint" group="2"/></body></worldbody></mujoco>""")
    tex = spec.add_texture(name="atlas", type=mujoco.mjtTexture.mjTEXTURE_2D, width=10, height=10, nchannel=3)
    pixels = np.zeros((10, 10, 3), np.uint8)
    pixels[7:, 7:] = (0, 200, 0)
    tex.data = pixels.tobytes()
    geoms = parallel.scene_geoms(spec.compile(), tmp_path)
    # It's drawn with its texture, the mesh carrying each triangle corner's UV.
    w, h = np.frombuffer(Path(geoms[0]["texture"]).read_bytes()[:8], dtype="<u4")
    texels = np.frombuffer(Path(geoms[0]["texture"]).read_bytes()[8:], np.uint8).reshape(h, w, 4)
    assert (w, h) == (10, 10) and tuple(texels[8, 8]) == (0, 200, 0, 255) and tuple(texels[0, 0]) == (0, 0, 0, 255)
    body = Path(geoms[0]["mesh"]).read_bytes()
    nv, nf, nuv = np.frombuffer(body[:12], dtype="<u4")
    assert (nv, nf, nuv) == (4, 4, 12)
    uv = np.frombuffer(body[12 + 12 * nv + 12 * nf :], dtype="<f4").reshape(-1, 2)
    assert uv.min() >= 0.8 - 1e-6 and uv.max() <= 0.9 + 1e-6
    # Its averaged colour (for whatever can't draw textures) comes from the texels the UVs land on.
    r, g, b, _ = parallel.geom_colour(spec.compile(), 0)
    green = ((200 / 255 + 0.055) / 1.055) ** 2.4  # The linear value of sRGB 200.
    assert abs(g - green) < 0.02 and r < 0.01 and b < 0.01
