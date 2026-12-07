"""Measures library models in MuJoCo, so tasks can use any of them without hand-tuning.

Each model is dropped onto a plane and left to settle. In the pose it comes to rest in, the survey measures:
- its footprint, along its own long and short sides, and its height;
- a **canonical frame**: centred on that footprint at half height, with x along the long side, like a
  primitive box's frame, so experts can treat any object as a box of its size;
- its mass: the scans are solid, so MuJoCo's water density makes them far too heavy, and the survey sets a
  plausible household one instead;
- whether it's a **container**: rays cast straight down give a height map, and an open-topped object has
  low ground inside a wall that the outside can't reach without climbing it;
- a thumbnail, for curation and the studio.

Grasps are verified separately, with the arm (``grasps``).

Coordinates are metres. The frame a model is attached in (``inner_pos``, ``inner_quat``) is the model's own
body pose relative to its canonical frame."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import mujoco
import numpy as np

#: The visual mesh's geom group in the fetched models; collision pieces are in ``COLLISION_GROUP``.
VISUAL_GROUP, COLLISION_GROUP = 2, 3
#: Household density for mass, kg/m³: most objects are hollow or light, far below water's 1000.
DENSITY = 350.0
#: Light scans stay at least 30 g: squeezed, an item sinks a little into the jaw's convex hull, and a lighter
#: one then stays stuck to the open jaws instead of dropping.
MASS_RANGE = (0.03, 0.6)
#: Containers are ceramic, glass or metal shells (their collision pieces follow the shell), so they weigh
#: like solid ceramic: light ones flip at a touch.
CONTAINER_DENSITY = 2000.0
CONTAINER_MASS_RANGE = (0.1, 0.9)
#: The height-map spacing and the margin around the footprint it covers, metres.
GRID, MARGIN = 0.004, 0.012
#: Inside counts as a container's interior when at least this far below the rim, metres.
MIN_DEPTH = 0.012
#: The smallest interior (area, m²) worth calling a container: a 3 cm item must fit.
MIN_INTERIOR = 0.03 * 0.03


@dataclass
class Survey:
    """What the survey measured about one model."""

    id: str
    #: Footprint along its long and short sides, and height (metres).
    size: tuple[float, float, float]
    mass_kg: float
    #: The model's body pose in its canonical frame (position, wxyz quaternion).
    inner_pos: tuple[float, float, float]
    inner_quat: tuple[float, float, float, float]
    #: Whether it settled upright, as scanned (tilted less than 20 degrees).
    upright: bool
    #: Whether it was still moving after settling (rolling objects).
    rolls: bool
    #: For containers: the interior's box in the canonical frame (x and y half-sizes around a centre), its
    #: floor height and rim height above the desk. None for solid objects.
    interior: dict | None


def model_spec(model_xml: Path) -> mujoco.MjSpec:
    """Loads a library model, with its visual mesh made massless so only the collision pieces weigh."""
    spec = mujoco.MjSpec.from_file(str(model_xml))
    for g in spec.body("model").geoms:
        if g.group == VISUAL_GROUP:
            g.mass = 0.0
            g.density = 0.0
    return spec


def _drop_scene(model_xml: Path, height: float = 0.25) -> tuple[mujoco.MjModel, mujoco.MjData]:
    scene = mujoco.MjSpec()
    scene.option.timestep = 0.002
    scene.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1])
    holder = scene.worldbody.add_body(name="obj", pos=[0, 0, height])
    holder.add_freejoint()
    holder.add_frame().attach_body(model_spec(model_xml).body("model"), "o_", "")
    m = scene.compile()
    return m, mujoco.MjData(m)


def collision_points(m: mujoco.MjModel, d: mujoco.MjData) -> np.ndarray:
    """Every collision-mesh vertex of the non-world bodies, in world coordinates."""
    pts = []
    for g in np.flatnonzero((m.geom_bodyid != 0) & (m.geom_group == COLLISION_GROUP)):
        mesh = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        pts.append(m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    return np.concatenate(pts)


def footprint_frame(pts: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """The canonical frame of points resting on the desk: centre (footprint middle, half height), yaw of the
    long side, and size (long, short, height)."""
    xy = pts[:, :2] - pts[:, :2].mean(0)
    # The long side is the principal direction of the footprint.
    _, vecs = np.linalg.eigh(xy.T @ xy)
    yaw = float(np.arctan2(vecs[1, -1], vecs[0, -1]))
    for _ in range(2):
        c, s = np.cos(yaw), np.sin(yaw)
        along = pts[:, :2] @ [c, s]
        across = pts[:, :2] @ [-s, c]
        lo = np.array([along.min(), across.min(), pts[:, 2].min()])
        hi = np.array([along.max(), across.max(), pts[:, 2].max()])
        # The principal direction of a round footprint can come out a hair shorter than the one across it:
        # turn a quarter so x is the longer side, as the frame promises.
        if hi[0] - lo[0] >= hi[1] - lo[1]:
            break
        yaw += np.pi / 2
    mid = (lo + hi) / 2
    centre = np.array([mid[0] * c - mid[1] * s, mid[0] * s + mid[1] * c, mid[2]])
    return centre, yaw, hi - lo


def height_map(m: mujoco.MjModel, d: mujoco.MjData, centre: np.ndarray, yaw: float, size: np.ndarray):
    """Heights above the desk on a grid over the footprint (plus a margin), in the canonical frame, by rays
    cast straight down at the collision pieces. Returns the grid's local x and y coordinates and the heights."""
    c, s = np.cos(yaw), np.sin(yaw)
    xs = np.arange(-size[0] / 2 - MARGIN, size[0] / 2 + MARGIN + 1e-9, GRID)
    ys = np.arange(-size[1] / 2 - MARGIN, size[1] / 2 + MARGIN + 1e-9, GRID)
    top = centre[2] + size[2] / 2 + 0.05
    groups = np.zeros(6, np.uint8)
    groups[COLLISION_GROUP] = 1
    geomid = np.zeros(1, np.int32)
    down = np.array([0.0, 0.0, -1.0])
    h = np.zeros((len(xs), len(ys)))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            start = np.array([centre[0] + x * c - y * s, centre[1] + x * s + y * c, top])
            dist = mujoco.mj_ray(m, d, start, down, groups, 1, -1, geomid)
            h[i, j] = top - dist if dist >= 0 else 0.0
    return xs, ys, h


def interior(xs: np.ndarray, ys: np.ndarray, h: np.ndarray) -> dict | None:
    """The container interior in a height map: ground that the outside can't reach without climbing at least
    ``MIN_DEPTH`` higher than it. None when there's no such ground big enough to hold a small item."""
    from scipy import ndimage

    rim = float(np.percentile(h[h > 0], 95)) if np.any(h > 0) else 0.0
    if rim < 2 * MIN_DEPTH:
        return None
    # Flood the outside from the border: water rises to each level, and cells it can't reach at that level
    # but which are low lie inside a wall.
    low = h < rim - MIN_DEPTH
    labels, _ = ndimage.label(low)
    border = set(np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))) - {0}
    inside = low & ~np.isin(labels, list(border))
    if not inside.any():
        return None
    # The biggest enclosed pocket.
    pockets, n = ndimage.label(inside)
    sizes = ndimage.sum(inside, pockets, range(1, n + 1))
    pocket = pockets == (1 + int(np.argmax(sizes)))
    # An axis-aligned box inside the pocket: grown from its innermost cell one row or column at a time, on
    # whichever side still lies wholly inside.
    i0, j0 = np.unravel_index(np.argmax(ndimage.distance_transform_edt(pocket)), pocket.shape)
    a, b, c, e = i0, i0, j0, j0
    grew = True
    while grew:
        grew = False
        for side in range(4):
            if side == 0 and a > 0 and pocket[a - 1, c : e + 1].all():
                a -= 1
            elif side == 1 and b < pocket.shape[0] - 1 and pocket[b + 1, c : e + 1].all():
                b += 1
            elif side == 2 and c > 0 and pocket[a : b + 1, c - 1].all():
                c -= 1
            elif side == 3 and e < pocket.shape[1] - 1 and pocket[a : b + 1, e + 1].all():
                e += 1
            else:
                continue
            grew = True
    x0, x1, y0, y1 = xs[a], xs[b], ys[c], ys[e]
    half = [(x1 - x0) / 2 + GRID / 2, (y1 - y0) / 2 + GRID / 2]
    if 4 * half[0] * half[1] < MIN_INTERIOR:
        return None
    return {
        "centre": [round(float((x0 + x1) / 2), 4), round(float((y0 + y1) / 2), 4)],
        "half": [round(float(v), 4) for v in half],
        # The low end of the pocket, where things come to rest: a sloped bowl's median is up its sides.
        "floor": round(float(np.percentile(h[pocket], 2)), 4),
        "rim": round(rim, 4),
    }


def _quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def survey(model_xml: Path, settle_seconds: float = 3.0) -> Survey:
    """Drops one model and measures it (see the module docs)."""
    m, d = _drop_scene(model_xml)
    body = m.body("obj").id
    for _ in range(int(settle_seconds / m.opt.timestep)):
        mujoco.mj_step(m, d)
    rolls = bool(np.linalg.norm(d.qvel[:3]) > 0.01)
    pts = collision_points(m, d)
    centre, yaw, size = footprint_frame(pts)
    upright = bool(d.xmat[body].reshape(3, 3)[2, 2] > np.cos(np.radians(20)))
    # The model body's pose (the attached body, child of the holder) relative to the canonical frame.
    model_body = m.body("o_model").id
    canon_quat = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    inv = np.array([canon_quat[0], *-canon_quat[1:]])
    rel_pos = np.zeros(3)
    mujoco.mju_rotVecQuat(rel_pos, d.xpos[model_body] - centre, inv)
    rel_quat = _quat_mul(inv, d.xquat[model_body])
    volume = m.body_subtreemass[body] / 1000.0  # MuJoCo's default density is water's.
    xs, ys, h = height_map(m, d, centre, yaw, size)
    hollow = interior(xs, ys, h)
    mass = float(np.clip(volume * CONTAINER_DENSITY, *CONTAINER_MASS_RANGE) if hollow else np.clip(volume * DENSITY, *MASS_RANGE))
    return Survey(
        id=model_xml.parent.name,
        size=tuple(round(float(v), 4) for v in size),
        mass_kg=round(mass, 4),
        inner_pos=tuple(round(float(v), 5) for v in rel_pos),
        inner_quat=tuple(round(float(v), 6) for v in rel_quat / np.linalg.norm(rel_quat)),
        upright=upright,
        rolls=rolls,
        interior=hollow,
    )


def thumbnail(model_xml: Path, out: Path, s: Survey, px: int = 160) -> None:
    """A small render of the model in its rest pose (visual mesh only), seen from above at an angle."""
    scene = mujoco.MjSpec()
    scene.worldbody.add_light(pos=[0.3, -0.3, 1.0], dir=[-0.3, 0.3, -1.0], diffuse=[0.8, 0.8, 0.8])
    scene.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[2, 2, 0.1], rgba=[0.92, 0.92, 0.9, 1])
    holder = scene.worldbody.add_body(name="obj", pos=[0, 0, s.size[2] / 2])
    holder.add_frame(pos=s.inner_pos, quat=s.inner_quat).attach_body(model_spec(model_xml).body("model"), "o_", "")
    scene.visual.global_.offwidth = scene.visual.global_.offheight = px
    m = scene.compile()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0, 0, s.size[2] / 2]
    cam.distance = 1.9 * max(s.size) + 0.05
    cam.azimuth, cam.elevation = 135, -35
    opt = mujoco.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0] = opt.geomgroup[VISUAL_GROUP] = 1
    with mujoco.Renderer(m, px, px) as r:
        r.update_scene(d, camera=cam, scene_option=opt)
        from PIL import Image

        Image.fromarray(r.render()).save(out)


def survey_all(models: Path, out: Path, thumbs: Path | None = None) -> list[Survey]:
    """Surveys every model folder under ``models`` into ``out`` (JSON lines, one per model, resumable)."""
    done = {}
    if out.exists():
        for line in out.read_text().splitlines():
            row = json.loads(line)
            done[row["id"]] = row
    results = []
    with out.open("a") as f:
        for xml in sorted(models.glob("*/model.xml")):
            if xml.parent.name in done:
                continue
            try:
                s = survey(xml)
            except Exception as e:  # A broken scan shouldn't stop the other thousand.
                f.write(json.dumps({"id": xml.parent.name, "error": str(e)}) + "\n")
                continue
            if thumbs is not None:
                thumbs.mkdir(parents=True, exist_ok=True)
                thumbnail(xml, thumbs / f"{s.id}.png", s)
            f.write(json.dumps(asdict(s)) + "\n")
            f.flush()
            results.append(s)
    return results
