"""Runs episodes on several CPU cores at once. MuJoCo steps one episode per core, so a pool of processes, each
with its own ``Generator``, plays many episodes in parallel; the GPU stays with the main process.

Generation uses this to *screen* seeds: the workers play episodes without rendering, and only the seeds that
succeed are played again, rendered, by the main process. Episodes are deterministic given their seed, and
rendering doesn't touch the physics or the random draws, so a screened seed succeeds again (``generate`` checks).
Rendered frames are too big to pass between processes, so they are never sent.

With a ``live`` folder, the episodes can be watched as they run (the studio draws them side by side). Each
worker describes its episode's scene once, as the geoms worth drawing on each body, and then sends where every
body is a few times a second. Meshes and textures go in the folder as files named by their content (so the arm's
links are written once however many episodes use them), all little-endian:

- ``<hash>.mesh``: ``u32`` vertex, triangle and UV counts, the vertices as ``f32`` x, y, z, the triangles as
  ``u32`` indices, then (when the UV count isn't 0, it is three per triangle) each triangle corner's ``f32`` u, v;
- ``<hash>.tex``: ``u32`` width and height, then the texels as sRGB RGBA bytes, row by row from v = 0.

The main process prints the reports as JSON lines, beside the progress lines:

- ``{"live": {"slot": k, "seed": s, "geoms": [...]}}`` when slot ``k`` starts an episode. Each geom has its
  ``body`` (an index into the poses), ``pos`` and ``quat`` (w, x, y, z) on that body, ``rgba`` (linear), and
  either ``mesh`` (a mesh file's path) or ``shape`` (``box``, ``cylinder``, ``sphere`` or ``ellipsoid``) with
  ``size`` (MuJoCo's half-sizes). A textured mesh also has ``texture`` (a texture file's path), and its ``rgba``
  is then the tint the texture is multiplied by. ``surface`` marks static colliders (the desk), drawn plain.
- ``{"live": {"slot": k, "poses": [[x, y, z, qw, qx, qy, qz], ...]}}`` as it plays, one per body;
- ``{"live": {"slot": k, "seed": s, "success": bool}}`` when it ends."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

from .bundle import Bundle
from .tasks import Task

#: The worker process's generator, made once per process by ``_init``.
_GEN = None
#: Live watching, in a worker process: (queue to the main process, folder for models, this worker's slot).
_LIVE: tuple | None = None
#: How often a live slot sends its joint positions, per second of wall time (episodes run faster than real time).
LIVE_HZ = 20.0
#: Printing to stdout from the relay thread and the main loop: one line at a time.
PRINT_LOCK = threading.Lock()


def emit(line: dict) -> None:
    """Prints one JSON line to stdout (safe beside the live relay)."""
    with PRINT_LOCK:
        print(json.dumps(line), flush=True)


def workers(requested: int | None = None) -> int:
    """How many processes to use: ``requested``, or all cores but two (one for the main process, one spare)."""
    if requested is not None:
        return max(1, requested)
    return max(1, (os.cpu_count() or 2) - 2)


def _context() -> mp.context.BaseContext:
    # Spawned, not forked: the parent may hold CUDA and an EGL context, which don't survive a fork.
    return mp.get_context("spawn")


def _init(bundle: Bundle, task: Task, live=None) -> None:
    global _GEN, _LIVE
    from .generate import Generator

    # Below the main process, which records the episodes these screen: it mustn't wait for a core.
    try:
        os.nice(10)
    except OSError:
        pass
    _GEN = Generator(bundle, task, render=False)
    if live is not None:
        queue, folder, counter = live
        with counter.get_lock():
            slot = counter.value
            counter.value += 1
        _LIVE = (queue, Path(folder), slot)


#: Geom groups drawn: MuJoCo's default visible groups (the robot's and objects' visual meshes are in 2), plus
#: the static colliders' group (the desk), drawn as plain surfaces.
VISIBLE_GROUPS = (0, 1, 2)
STATIC_GROUP = 4
SHAPES = {"mjGEOM_BOX": "box", "mjGEOM_CYLINDER": "cylinder", "mjGEOM_CAPSULE": "cylinder", "mjGEOM_SPHERE": "sphere", "mjGEOM_ELLIPSOID": "ellipsoid"}


def _srgb_to_linear(c):
    import numpy as np

    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _write(folder: Path, suffix: str, body: bytes) -> Path:
    """Writes ``body`` into ``folder`` named by its content, unless it's already there."""
    import hashlib

    path = folder / f"{hashlib.sha1(body).hexdigest()[:20]}{suffix}"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(body)
        tmp.replace(path)  # Whole files only: the studio may read it at any moment.
    return path


def write_mesh(m, mesh: int, folder: Path, uvs: bool = False) -> Path:
    """Writes mesh ``mesh`` of model ``m`` into ``folder`` (see the module docs), with its triangle corners'
    texture coordinates if ``uvs`` and it has them."""
    import numpy as np

    v0, nv = int(m.mesh_vertadr[mesh]), int(m.mesh_vertnum[mesh])
    f0, nf = int(m.mesh_faceadr[mesh]), int(m.mesh_facenum[mesh])
    verts = np.ascontiguousarray(m.mesh_vert[v0 : v0 + nv], dtype="<f4")
    faces = np.ascontiguousarray(m.mesh_face[f0 : f0 + nf], dtype="<u4")
    corners = b""
    if uvs and m.mesh_texcoordnum[mesh] > 0:
        t0 = int(m.mesh_texcoordadr[mesh])
        texcoords = np.asarray(m.mesh_texcoord[t0 : t0 + int(m.mesh_texcoordnum[mesh])])
        corners = np.ascontiguousarray(texcoords[m.mesh_facetexcoord[f0 : f0 + nf].reshape(-1)], dtype="<f4").tobytes()
    header = np.array([nv, nf, 3 * nf if corners else 0], dtype="<u4").tobytes()
    return _write(folder, ".mesh", header + verts.tobytes() + faces.tobytes() + corners)


def write_texture(m, tex: int, folder: Path) -> Path:
    """Writes texture ``tex`` of model ``m`` into ``folder`` as RGBA (see the module docs)."""
    import numpy as np

    h, w, c = int(m.tex_height[tex]), int(m.tex_width[tex]), int(m.tex_nchannel[tex])
    start = int(m.tex_adr[tex])
    texels = np.asarray(m.tex_data[start : start + h * w * c], dtype=np.uint8).reshape(h * w, c)
    rgba = np.full((h * w, 4), 255, np.uint8)
    rgba[:, : min(c, 3)] = texels[:, : min(c, 3)]
    if c == 1:
        rgba[:, 1:3] = texels[:, :1]
    elif c == 4:
        rgba[:, 3] = texels[:, 3]
    return _write(folder, ".tex", np.array([w, h], dtype="<u4").tobytes() + rgba.tobytes())


def texture_of(m, g: int) -> int:
    """The RGB texture geom ``g`` is drawn with, if it's a mesh with texture coordinates, else -1."""
    import mujoco

    mat = int(m.geom_matid[g])
    if mat < 0 or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or m.mesh_texcoordnum[int(m.geom_dataid[g])] == 0:
        return -1
    return int(m.mat_texid[mat, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])


def geom_colour(m, g: int) -> list[float]:
    """Geom ``g``'s colour as one linear RGBA. A textured mesh takes the average of the texels its texture
    coordinates land on: a scanned object's texture is an atlas, mostly black between the islands it uses, so
    averaging the whole image would draw it nearly black."""
    import mujoco
    import numpy as np

    mat = int(m.geom_matid[g])
    if mat < 0:
        return [float(x) for x in m.geom_rgba[g]]
    colour = np.array(m.mat_rgba[mat], dtype=float)
    tex = int(m.mat_texid[mat, int(mujoco.mjtTextureRole.mjTEXROLE_RGB)])
    if tex >= 0:
        h, w, c = int(m.tex_height[tex]), int(m.tex_width[tex]), int(m.tex_nchannel[tex])
        start = int(m.tex_adr[tex])
        image = np.asarray(m.tex_data[start : start + h * w * c]).reshape(h, w, c)[..., :3]
        mesh = int(m.geom_dataid[g]) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH else -1
        n = int(m.mesh_texcoordnum[mesh]) if mesh >= 0 else 0
        if n > 0:
            a = int(m.mesh_texcoordadr[mesh])
            uv = np.asarray(m.mesh_texcoord[a : a + n])
            x = np.clip((uv[:, 0] * w).astype(int), 0, w - 1)
            y = np.clip((uv[:, 1] * h).astype(int), 0, h - 1)
            texels = image[y, x]
        else:
            texels = image.reshape(-1, 3)[::7]
        colour[:3] *= _srgb_to_linear(texels.mean(0) / 255.0)
    return colour.tolist()


def scene_geoms(m, folder: Path) -> list[dict]:
    """What the studio draws of model ``m``: see the module docs."""
    import mujoco
    import numpy as np

    meshes: dict[tuple[int, bool], str] = {}
    textures: dict[int, str] = {}
    out = []
    for g in range(m.ngeom):
        group = int(m.geom_group[g])
        if group not in VISIBLE_GROUPS and group != STATIC_GROUP:
            continue
        kind = mujoco.mjtGeom(int(m.geom_type[g])).name
        rgba = geom_colour(m, g)
        if rgba[3] <= 0:
            continue
        geom = {
            "body": int(m.geom_bodyid[g]),
            "pos": [round(float(x), 6) for x in m.geom_pos[g]],
            "quat": [round(float(x), 6) for x in m.geom_quat[g]],
            "rgba": [round(float(x), 4) for x in rgba],
        }
        if group == STATIC_GROUP:
            if kind != "mjGEOM_BOX":
                continue  # Planes are endless; the desk is a box.
            geom["surface"] = True
        if kind == "mjGEOM_MESH" and group != STATIC_GROUP:
            tex = texture_of(m, g)
            key = (int(m.geom_dataid[g]), tex >= 0)
            if key not in meshes:
                meshes[key] = str(write_mesh(m, key[0], folder, uvs=key[1]))
            geom["mesh"] = meshes[key]
            if tex >= 0:
                if tex not in textures:
                    textures[tex] = str(write_texture(m, tex, folder))
                geom["texture"] = textures[tex]
                geom["rgba"] = [round(float(x), 4) for x in m.mat_rgba[int(m.geom_matid[g])]]
        elif kind in SHAPES:
            geom["shape"] = SHAPES[kind]
            geom["size"] = [round(float(x), 6) for x in m.geom_size[g]]
        else:
            continue
        out.append(geom)
    return out


def body_poses(d) -> list[list[float]]:
    """Every body's world pose now, as [x, y, z, qw, qx, qy, qz]."""
    import numpy as np

    return np.round(np.hstack([d.xpos, d.xquat]), 5).tolist()


def _run(seed: int):
    if _LIVE is None:
        return _GEN.run(seed)
    queue, folder, slot = _LIVE
    state = {"started": False, "last": 0.0}

    def on_frame(_frame):
        m, d = _GEN.sim.model, _GEN.sim.data
        if not state["started"]:
            # Scene tasks rebuild the model every episode, so it's described every episode.
            queue.put({"slot": slot, "seed": seed, "geoms": scene_geoms(m, folder)})
            state["started"] = True
        now = time.monotonic()
        if now - state["last"] >= 1.0 / LIVE_HZ:
            state["last"] = now
            queue.put({"slot": slot, "poses": body_poses(d)})

    result = _GEN.run(seed, on_frame=on_frame)
    queue.put({"slot": slot, "seed": seed, "success": bool(result.success)})
    return result


def _relay(queue) -> None:
    """Prints live messages from the workers until it gets None."""
    while (msg := queue.get()) is not None:
        emit({"live": msg})


def screen(bundle: Bundle, task: Task, seeds: Iterable[int], processes: int | None = None, live: Path | None = None) -> Iterator:
    """Plays an episode per seed without rendering, on ``processes`` cores, yielding each ``Result`` in seed
    order as soon as it and every seed before it are done. Stop iterating to cancel the rest. With ``live``
    (a folder), the episodes stream out to be watched (see the module docs)."""
    n = workers(processes)
    ctx = _context()
    relay = None
    live_args = None
    if live is not None:
        live.mkdir(parents=True, exist_ok=True)
        queue = ctx.Queue()
        live_args = (queue, str(live), ctx.Value("i", 0))
        relay = threading.Thread(target=_relay, args=(queue,), daemon=True)
        relay.start()
    try:
        if n == 1:
            _init(bundle, task, live_args)
            for seed in seeds:
                yield _run(seed)
            return
        with ctx.Pool(n, initializer=_init, initargs=(bundle, task, live_args)) as pool:
            yield from pool.imap(_run, seeds)
    finally:
        if relay is not None:
            live_args[0].put(None)
            relay.join(timeout=5)
        if live is not None:
            for f in [*live.glob("*.mesh"), *live.glob("*.tex")]:
                f.unlink(missing_ok=True)


def _call(job: tuple[Callable, tuple]) -> Any:
    fn, args = job
    return fn(*args)


def map_unordered(fn: Callable, args: Iterable[tuple], processes: int | None = None) -> Iterator:
    """``fn(*a)`` for each ``a`` in ``args`` on ``processes`` cores, yielding results as they finish (in any
    order). ``fn`` must be a module-level function, so the worker processes can import it."""
    n = workers(processes)
    jobs = [(fn, a) for a in args]
    if n == 1:
        yield from map(_call, jobs)
        return
    with _context().Pool(n) as pool:
        yield from pool.imap_unordered(_call, jobs)
