"""Pseudo-demonstrations for in-context learning, after Instant Policy (Vosylius & Johns, ICLR 2025): instead of a few
scripted skills, an endless supply of made-up tasks. A task is a short **program** of gripper moves, each defined
relative to one of a few random objects (go above this one, close on it, carry it to that spot beside that one,
turn it, let go). The same program is then played in several **layouts** (the objects elsewhere on the desk,
turned, the cameras nudged), so a model shown one playing (the demonstration) must work out what to do in
another. It learns how to follow a demonstration, not any one task.

Playings are kinematic: the arm follows the program by IK and a grasped object rides along with the jaws, then
settles where it's let go. Physics only matters when a trained policy runs (evaluation and the real arm).

Some playings are recorded with corrective noise: the arm drifts off the program (a smooth random offset on the
tip's pose) and the action labels lead back to the clean path, so the policy learns to recover. Demonstrations
shown to the model are always clean.

Each frame is seen through the same perception as everywhere else (``perception``): composited camera images,
the splat's empty-scene depth and the robot drawn at the arm's joints. Ground-truth depth and object poses only
drive the program, never the model's inputs."""

from __future__ import annotations

import json
from contextlib import contextmanager
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from .. import so101
from ..bundle import Bundle
from ..cameras import intrinsics
from ..expert import GRASP_DEPTH, MIN_GRASP_HEIGHT, down_rotation, tip_for
from ..render import PolicyRenderer
from ..shapes import Shape, ShapeRanges, random_shape
from .data import CHUNK, state_vector
from .kinematics import ACTION_DIM, Kinematics, jaw_fraction, rot6d
from .perception import CameraView, Encoders, Perception

#: The program families. ``held_out`` ones are left out of training so evaluation can test unseen skills.
FAMILIES = ("pick_lift", "pick_place", "pick_turn", "stack", "touch", "hover")
#: Control rate of playings, and how often a frame is seen (every ``STRIDE`` steps: 6 Hz).
FPS = 30
STRIDE = 5
#: Where objects are laid out (metres, robot frame) and how far apart their centres stay.
REGION_X = (0.12, 0.32)
REGION_Y = (-0.18, 0.18)
MIN_GAP = 0.03
#: How far a grasp point may be from an object's surface for closing jaws to take it.
GRASP_REACH = 0.015
#: Largest IK miss tolerated in a playing (metres, radians); worse layouts are drawn again.
MAX_MISS = (0.012, 1.2)  # five joints lean where pointing straight down is out of reach; labels use the actual poses
OPEN, CLOSED = so101.GRIPPER_OPEN, so101.GRIPPER_CLOSED
#: Objects for pseudo-tasks: every kind, any aspect.
RANGES = ShapeRanges(length=(0.02, 0.09), width=(0.018, 0.045), height=(0.018, 0.06))


@dataclass
class Placed:
    """An object in a layout: its shape, and its pose (position of its centre, rotation)."""

    shape: Shape
    pos: np.ndarray
    rot: np.ndarray

    @property
    def yaw(self) -> float:
        return float(np.arctan2(self.rot[1, 0], self.rot[0, 0]))

    def contains(self, p: np.ndarray, margin: float) -> bool:
        local = self.rot.T @ (p - self.pos)
        half = np.array([self.shape.length, self.shape.width, self.shape.height]) / 2 + margin
        return bool(np.all(np.abs(local) <= half))


@dataclass
class Move:
    """One step of a program, relative to an object: ``kind`` is what the jaws do there. ``target`` names the
    object the step is relative to (an index into the task's objects; -1 means the held object's starting
    spot). ``offset`` is in that object's yaw frame (metres); ``turn`` turns the held object (radians);
    ``seconds`` scales with the task's pace."""

    kind: str  # "grasp", "place", "touch", "hover", "lift", "open", "close"
    target: int = 0
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    turn: float = 0.0
    jaw_yaw: float = 0.0
    seconds: float = 1.0


@dataclass
class PseudoTask:
    """A made-up task: its objects (shapes only; layouts place them), its program, and its pace."""

    family: str
    shapes: list[Shape]
    moves: list[Move]
    pace: float
    held_jaw: float = CLOSED
    #: Per object: the scanned library object it is (its ``shape`` is then that object's box), or None for a
    #: textured primitive.
    library: list = field(default_factory=list)


#: The share of objects drawn from the scanned library (the rest are textured primitives).
LIBRARY_SHARE = 0.7
_catalog = None


def _library():
    """Library objects the jaws can hold, and ones that may only stand around (targets, distractors)."""
    global _catalog
    if _catalog is None:
        from ..objects import catalog

        objs = [o for o in catalog.load().objects.values() if o.model.is_file()]
        held = [o for o in objs if o.size[1] <= 0.05 and o.size[2] <= 0.10 and o.size[0] <= 0.14]
        other = [o for o in objs if max(o.size) <= 0.2]
        _catalog = (held, other)
    return _catalog


def _object(rng: np.random.Generator, held: bool):
    """A shape and, most of the time, the library object it stands for."""
    lib_held, lib_other = _library()
    pool = lib_held if held else lib_other
    if pool and rng.random() < LIBRARY_SHARE:
        o = pool[int(rng.integers(len(pool)))]
        return Shape("box", o.size[0], o.size[1], o.size[2], o.mass_kg, o.friction, (1, 1, 1, 1)), o
    return random_shape(RANGES, rng), None


def sample_task(rng: np.random.Generator, families=FAMILIES) -> PseudoTask:
    """Draws a task from one of ``families``."""
    family = str(rng.choice(families))
    n = {"pick_lift": rng.integers(1, 4), "pick_turn": rng.integers(1, 4), "pick_place": rng.integers(2, 4),
         "stack": rng.integers(2, 4), "touch": rng.integers(2, 4), "hover": rng.integers(1, 4)}[family]
    drawn = [_object(rng, held=i == 0) for i in range(int(n))]
    shapes, library = [d[0] for d in drawn], [d[1] for d in drawn]
    if family == "stack":
        # Something flat enough to stack on.
        s = shapes[1]
        shapes[1] = Shape("box", max(s.length, 0.05), max(s.width, 0.04), min(s.height, 0.03), s.mass_kg, s.friction, s.rgba)
        library[1] = None
    moves, pace = _program(rng, family, len(shapes))
    return PseudoTask(family, shapes, moves, pace=pace, library=library)


#: The fewest objects each family needs.
MIN_OBJECTS = {"pick_lift": 1, "pick_turn": 1, "pick_place": 2, "stack": 2, "touch": 2, "hover": 1}


def sibling(task: PseudoTask, rng: np.random.Generator, families=FAMILIES) -> PseudoTask:
    """Another task on the same objects: a fresh program from a family that fits them (stacking only when the
    task was built for it). Played in the same layouts, siblings start from the same frames and differ only in
    what the demonstration shows, which is what makes a policy read its demonstration."""
    fits = [f for f in families if MIN_OBJECTS[f] <= len(task.shapes) and (f != "stack" or task.family == "stack")]
    family = str(rng.choice(fits))
    moves, pace = _program(rng, family, len(task.shapes))
    return PseudoTask(family, task.shapes, moves, pace=pace, held_jaw=task.held_jaw, library=task.library)


def _program(rng: np.random.Generator, family: str, count: int) -> tuple[list[Move], float]:
    """A family's moves over ``count`` objects (object 0 is the one small enough to hold), and its pace."""
    shapes = range(count)
    u = lambda lo, hi: float(rng.uniform(lo, hi))  # noqa: E731
    lift = (0.0, 0.0, u(0.06, 0.14))
    moves: list[Move] = []
    if family in ("pick_lift", "pick_place", "pick_turn", "stack"):
        moves.append(Move("grasp", 0, (u(-0.3, 0.3), 0.0, u(0.0, 1.0)), jaw_yaw=0.0))
        moves.append(Move("lift", 0, lift, seconds=u(0.7, 1.2)))
    if family == "pick_lift":
        if rng.random() < 0.5:
            moves.append(Move("hover", -1, (u(-0.06, 0.06), u(-0.06, 0.06), u(0.08, 0.16)), seconds=u(0.8, 1.5)))
    elif family == "pick_place":
        b = int(rng.integers(1, len(shapes)))
        r, a = u(0.05, 0.09), u(-np.pi, np.pi)
        moves.append(Move("place", b, (r * np.cos(a), r * np.sin(a), 0.0), seconds=u(1.4, 2.2)))
    elif family == "pick_turn":
        moves.append(Move("place", -1, (u(-0.05, 0.05), u(-0.05, 0.05), 0.0), turn=u(0.5, 1.5) * rng.choice([-1, 1]), seconds=u(1.4, 2.2)))
    elif family == "stack":
        moves.append(Move("place", 1, (u(-0.008, 0.008), u(-0.008, 0.008), 0.0), seconds=u(1.4, 2.2)))
    elif family == "touch":
        for i in rng.permutation(len(shapes))[: int(rng.integers(2, len(shapes) + 1))]:
            moves.append(Move("touch", int(i), (u(-0.01, 0.01), u(-0.01, 0.01), 0.0), jaw_yaw=u(-0.6, 0.6), seconds=u(1.0, 1.8)))
    elif family == "hover":
        for _ in range(int(rng.integers(2, 5))):
            moves.append(Move("hover", int(rng.integers(len(shapes))), (u(-0.06, 0.06), u(-0.06, 0.06), u(0.04, 0.14)), jaw_yaw=u(-0.8, 0.8), seconds=u(0.8, 1.6)))
            if rng.random() < 0.3:
                moves.append(Move("close" if rng.random() < 0.5 else "open", seconds=0.6))
    if family in ("pick_place", "pick_turn", "stack"):
        moves.append(Move("lift", -2, (0.0, 0.0, u(0.06, 0.12)), seconds=u(0.6, 1.0)))
    return moves, u(0.8, 1.3)


def rest_height(shape: Shape) -> float:
    return shape.height / 2


def yaw_rot(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def sample_layout(task: PseudoTask, rng: np.random.Generator) -> list[Placed] | None:
    """Puts the task's objects at random non-overlapping spots, turned at random."""
    placed: list[Placed] = []
    for shape in task.shapes:
        for _ in range(50):
            xy = rng.uniform([REGION_X[0], REGION_Y[0]], [REGION_X[1], REGION_Y[1]])
            radius = np.hypot(shape.length, shape.width) / 2
            if all(np.linalg.norm(xy - p.pos[:2]) > radius + np.hypot(p.shape.length, p.shape.width) / 2 + MIN_GAP for p in placed):
                placed.append(Placed(shape, np.array([xy[0], xy[1], rest_height(shape)]), yaw_rot(rng.uniform(-np.pi, np.pi))))
                break
        else:
            return None
    return placed


@dataclass
class Key:
    """A keyframe of a playing: where the tip goes, how it's turned, the jaw, and how long getting there takes.
    ``attach``/``detach`` happen when the keyframe is reached."""

    pos: np.ndarray
    rot: np.ndarray
    jaw: float
    seconds: float
    attach: bool = False
    detach: bool = False


def grasp_pose(obj: Placed, along: float, raise_frac: float, jaw_yaw: float) -> tuple[np.ndarray, np.ndarray]:
    """The tip pose that closes the jaws across ``obj``'s short side, ``along`` (a fraction of its half
    length) from its centre and ``raise_frac`` of the way from the lowest grasp height to the highest."""
    s = obj.shape
    top = obj.pos[2] + s.height / 2
    low = max(min(obj.pos[2], top - GRASP_DEPTH), MIN_GRASP_HEIGHT)
    high = max(top - 0.008, low)
    point = obj.pos + obj.rot @ np.array([along * s.length / 2, 0.0, 0.0])
    point[2] = low + raise_frac * (high - low)
    across = obj.rot[:2, 1] if s.elongated else obj.rot[:2, 0 if abs(obj.rot[:2, 0] @ obj.pos[:2]) < abs(obj.rot[:2, 1] @ obj.pos[:2]) else 1]
    c, sn = np.cos(jaw_yaw), np.sin(jaw_yaw)
    across = np.array([c * across[0] - sn * across[1], sn * across[0] + c * across[1]])
    rot = down_rotation(across, obj.pos[:2])
    return tip_for(point, rot), rot


def plan(task: PseudoTask, layout: list[Placed], start: tuple[np.ndarray, np.ndarray]) -> list[Key]:
    """The task's program as keyframes in one layout."""
    keys = [Key(start[0], start[1], OPEN, 0.0)]
    held: int | None = None
    held_start: Placed | None = None
    grasp_offset = None  # the grasp point's offset from the held object's centre, in its frame
    jaw = OPEN

    def frame(target: int) -> Placed:
        if target == -1 and held_start is not None:
            return held_start
        return layout[max(target, 0)]

    def down(obj_xy, jaw_axis):
        return down_rotation(jaw_axis, obj_xy)

    pace = task.pace
    for mv in task.moves:
        last = keys[-1]
        sec = mv.seconds * pace
        if mv.kind == "grasp":
            obj = layout[mv.target]
            tip, rot = grasp_pose(obj, mv.offset[0], mv.offset[2], mv.jaw_yaw)
            above = tip + [0, 0, 0.08]
            keys += [Key(above, rot, OPEN, 1.6 * pace), Key(tip, rot, OPEN, 1.0 * pace), Key(tip, rot, task.held_jaw, 0.7 * pace, attach=True)]
            held, held_start, jaw = mv.target, Placed(obj.shape, obj.pos.copy(), obj.rot.copy()), task.held_jaw
            point = tip + rot @ np.asarray(so101.GRASP_OFFSET)
            grasp_offset = (obj.rot.T @ (point - obj.pos), obj.rot.T @ rot)
        elif mv.kind == "lift":
            keys.append(Key(last.pos + np.asarray(mv.offset), last.rot, last.jaw, sec))
        elif mv.kind == "place":
            ref = frame(mv.target)
            spot = ref.pos[:2] + yaw_rot(ref.yaw)[:2, :2] @ np.asarray(mv.offset[:2])
            obj = layout[held] if held is not None else None
            if obj is None:
                continue
            new_rot = yaw_rot(mv.turn) @ held_start.rot
            support = 0.0
            if task.family == "stack":
                support = ref.pos[2] + ref.shape.height / 2
            centre = np.array([spot[0], spot[1], support + obj.shape.height / 2 + 0.004])
            local_point, local_rot = grasp_offset
            rot = new_rot @ local_rot
            tip = tip_for(centre + new_rot @ local_point, rot)
            carry_z = max(last.pos[2], tip[2] + 0.06)
            keys += [
                Key(np.array([tip[0], tip[1], carry_z]), rot, jaw, sec),
                Key(tip, rot, jaw, 0.9 * pace),
                Key(tip, rot, OPEN, 0.6 * pace, detach=True),
            ]
            held, jaw = None, OPEN
        elif mv.kind in ("touch", "hover"):
            obj = layout[mv.target]
            axis = obj.rot[:2, 1]
            c, sn = np.cos(mv.jaw_yaw), np.sin(mv.jaw_yaw)
            axis = np.array([c * axis[0] - sn * axis[1], sn * axis[0] + c * axis[1]])
            rot = down(obj.pos[:2], axis)
            off = yaw_rot(obj.yaw) @ np.asarray(mv.offset)
            if mv.kind == "touch":
                # The jaw tips come to rest just above the object's top.
                top = obj.pos + off + [0, 0, obj.shape.height / 2 + 0.005]
                tip = top
                keys += [Key(tip + [0, 0, 0.07], rot, jaw, sec), Key(tip, rot, jaw, 0.6 * pace), Key(tip + [0, 0, 0.07], rot, jaw, 0.6 * pace)]
            else:
                keys.append(Key(obj.pos + off, rot, jaw, sec))
        elif mv.kind in ("open", "close"):
            jaw = OPEN if mv.kind == "open" else CLOSED
            keys.append(Key(last.pos, last.rot, jaw, mv.seconds * pace, attach=mv.kind == "close", detach=mv.kind == "open"))
    keys.append(Key(keys[-1].pos, keys[-1].rot, keys[-1].jaw, 0.5 * pace))
    return keys


def interpolate(keys: list[Key], fps: int = FPS):
    """Per control step: tip position, rotation, jaw, and the index of the keyframe just reached (or -1)."""
    out_p, out_r, out_j, reached = [keys[0].pos], [keys[0].rot], [keys[0].jaw], [0]
    for kb, (a, b) in enumerate(zip(keys, keys[1:]), start=1):
        n = max(1, int(round(b.seconds * fps)))
        slerp = Slerp([0, 1], Rotation.from_matrix([a.rot, b.rot]))
        for i in range(1, n + 1):
            x = i / n
            s = x * x * (3 - 2 * x)
            out_p.append(a.pos + s * (b.pos - a.pos))
            out_r.append(slerp(s).as_matrix())
            out_j.append(a.jaw + x * (b.jaw - a.jaw))
            reached.append(kb if i == n else -1)
    return np.array(out_p), np.array(out_r), np.array(out_j), np.array(reached)


class OuNoise:
    """A smooth random offset on the tip's pose (position metres, rotation radians), deterministic per seed."""

    def __init__(self, rng: np.random.Generator, sigma_m: float, sigma_rad: float, theta: float = 0.08):
        self.rng, self.theta = rng, theta
        self.sigma = np.array([sigma_m] * 3 + [sigma_rad] * 3)
        self.x = np.zeros(6)

    def step(self) -> np.ndarray:
        self.x += -self.theta * self.x + self.sigma * np.sqrt(2 * self.theta) * self.rng.normal(size=6)
        return self.x


@dataclass
class Playing:
    """One recorded playing of a task: per seen frame the tokens and the gripper's pose and jaw; per frame the
    action chunk (relative to the arm's actual pose, leading along the clean path)."""

    clean: bool
    frames: dict[str, np.ndarray] = field(default_factory=dict)


#: How far off an arm-mounted camera's real mount may be from its calibration (standard deviations: metres,
#: degrees of turn, degrees of field of view). The real wrist camera's twin misses the jaws by a few cells.
MOUNT_ERROR = (0.006, 2.5, 1.5)

#: How far a playing moves the cameras where perception is told (standard deviations: metres, degrees of turn,
#: degrees of field of view), so the policy learns to act through any camera rather than the calibrated one.
#: The room camera stands anywhere near its spot; the wrist camera's mount varies by a couple of centimetres and
#: about ten degrees, as a remounted or knocked camera would. Draws are clipped at two deviations.
ROOM_JITTER = (0.10, 12.0, 4.0)
ARM_JITTER = (0.015, 10.0, 4.0)


@contextmanager
def mounted_wrong(m: mujoco.MjModel, d: mujoco.MjData, cam: int, error: tuple | None):
    """Renders inside this see through camera ``cam`` mounted with ``error`` (offset in its body's frame, extra
    rotation, fovy change); the calibrated mount is back afterwards."""
    if error is None or cam < 0:
        yield
        return
    pos0, quat0, fov0 = m.cam_pos[cam].copy(), m.cam_quat[cam].copy(), float(m.cam_fovy[cam])
    offset, turn, dfov = error
    w, x, y, z = quat0
    r = Rotation.from_quat([x, y, z, w]) * turn
    x, y, z, w = r.as_quat()
    m.cam_pos[cam] = pos0 + offset
    m.cam_quat[cam] = [w, x, y, z]
    m.cam_fovy[cam] = fov0 + dfov
    mujoco.mj_kinematics(m, d)
    mujoco.mj_camlight(m, d)
    try:
        yield
    finally:
        m.cam_pos[cam], m.cam_quat[cam], m.cam_fovy[cam] = pos0, quat0, fov0
        mujoco.mj_kinematics(m, d)
        mujoco.mj_camlight(m, d)


class PseudoGenerator:
    """Plays pseudo-tasks in a bundle's scene and records what perception sees."""

    def __init__(self, bundle: Bundle, device: str = "cuda", camera_jitter=ROOM_JITTER, engine: str = "mujoco", mount_error=MOUNT_ERROR, arm_jitter=ARM_JITTER, perception: str = "splat"):
        from ..raytrace import RenderOptions

        self.bundle = bundle
        self.perception_kind = perception
        # ``engine="rt"``: the simulated things path-traced and lit by the room the splat shows (``raytrace``).
        self.renderer = PolicyRenderer(bundle, device=device, options=RenderOptions(engine=engine))
        if perception == "da3":
            from .da3 import DA3Perception

            self.perception = DA3Perception(device=device)
        else:
            self.perception = Perception(Encoders(device))
        self.camera_jitter = tuple(camera_jitter) + (0.0,) * (3 - len(camera_jitter))
        self.arm_jitter = arm_jitter
        self.mount_error = mount_error
        #: Per arm-mounted camera, this playing's hidden mount error: (position offset, rotation, fovy change).
        self.errors: dict[int, tuple] = {}
        self._bg: dict[str, tuple[bytes, np.ndarray]] = {}
        self.misses: list = []

    def _compile(self, task: PseudoTask) -> mujoco.MjModel:
        spec = mujoco.MjSpec.from_file(str(self.bundle.mjcf))
        rng = np.random.default_rng(abs(hash((task.family, task.pace))) % (2**32))
        from ..objects import catalog

        for i, s in enumerate(task.shapes):
            b = spec.worldbody.add_body(name=f"p{i}", pos=[0, 0, -10])
            b.add_freejoint()
            g = b.add_geom()
            g.type, size, g.quat = s.geom()
            g.size, g.rgba, g.mass = size, s.rgba, s.mass_kg
            lib = task.library[i] if i < len(task.library) else None
            if lib is not None:
                catalog.apply(spec, f"p{i}", lib)
                continue
            # Real objects are printed, grained or labelled, so most shapes get a random pattern.
            kind = rng.choice(["flat", "checker", "gradient", "random"], p=[0.25, 0.25, 0.2, 0.3])
            if kind != "flat":
                c1, c2 = rng.uniform(0.05, 0.95, 3), rng.uniform(0.05, 0.95, 3)
                builtin = {"checker": mujoco.mjtBuiltin.mjBUILTIN_CHECKER, "gradient": mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                           "random": mujoco.mjtBuiltin.mjBUILTIN_FLAT}[kind]
                t = spec.add_texture(name=f"pt{i}", type=mujoco.mjtTexture.mjTEXTURE_CUBE if kind == "gradient" else mujoco.mjtTexture.mjTEXTURE_2D,
                                     builtin=builtin, width=64, height=64, rgb1=c1, rgb2=c2)
                if kind == "random":
                    t.mark, t.random, t.markrgb = mujoco.mjtMark.mjMARK_RANDOM, float(rng.uniform(0.05, 0.5)), c2
                mat = spec.add_material(name=f"pm{i}")
                mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = f"pt{i}"
                mat.texrepeat = [float(rng.integers(1, 6))] * 2
                mat.specular, mat.shininess = float(rng.uniform(0, 0.6)), float(rng.uniform(0, 0.8))
                g.material = f"pm{i}"
                g.rgba = [1, 1, 1, 1]
        return spec.compile()

    def _set_model(self, m: mujoco.MjModel):
        sim = self.renderer.sim
        sim.model = m
        sim.data = mujoco.MjData(m)
        self.cam_pos0 = m.cam_pos.copy()
        self.cam_quat0 = m.cam_quat.copy()
        self.cam_fovy0 = m.cam_fovy.copy()
        self._bg.clear()
        self.kin = Kinematics(m)
        self.arm = np.array([m.jnt_qposadr[m.joint(j).id] for j in so101.JOINTS])
        self.free = {}
        for j in range(m.njnt):
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                self.free[m.body(m.jnt_bodyid[j]).name] = m.jnt_qposadr[j]

    def _jitter(self, rng: np.random.Generator):
        """Moves every camera where perception is told (``ROOM_JITTER``, ``ARM_JITTER``), and gives the cameras on
        the arm a hidden mount error on top (perception isn't told: it's how a real calibration is off)."""
        m = self.renderer.sim.model
        self.errors.clear()

        def draw(sd: float, n: int):
            return np.clip(rng.normal(size=n), -2, 2) * sd

        for c in range(m.ncam):
            on_arm = m.cam_bodyid[c] != 0
            pos_m, deg, fov_deg = self.arm_jitter if on_arm else self.camera_jitter
            m.cam_pos[c] = self.cam_pos0[c] + draw(pos_m, 3)
            turn = Rotation.from_rotvec(np.radians(draw(deg, 3)))
            q = self.cam_quat0[c]
            x, y, z, w = (turn * Rotation.from_quat([q[1], q[2], q[3], q[0]])).as_quat()
            m.cam_quat[c] = [w, x, y, z]
            m.cam_fovy[c] = self.cam_fovy0[c] + float(draw(fov_deg, 1)[0])
            if on_arm:
                pos_m, deg, fov_deg = self.mount_error
                self.errors[c] = (rng.normal(0, pos_m, 3), Rotation.from_rotvec(np.radians(deg) * rng.normal(size=3)), float(rng.normal(0, fov_deg)))
        self._bg.clear()

    def _set_objects(self, layout: list[Placed]):
        d = self.renderer.sim.data
        for name, a in self.free.items():
            if not name.startswith("p"):
                d.qpos[a : a + 3] = [0, 0, -50]
        for i, o in enumerate(layout):
            a = self.free[f"p{i}"]
            x, y, z, w = Rotation.from_matrix(o.rot).as_quat()
            d.qpos[a : a + 7] = [*o.pos, w, x, y, z]

    def _views(self) -> list[CameraView]:
        r, sim = self.renderer, self.renderer.sim
        views = []
        if self.perception_kind == "da3":
            dummy_k = np.eye(3, dtype=np.float64)
            dummy_bg, dummy_arm = np.empty((1, 1), dtype=np.float32), np.empty((1, 1), dtype=bool)
            for cam in self.bundle.cameras:
                c = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, cam.name)
                with mounted_wrong(sim.model, sim.data, c, self.errors.get(c)):
                    rgb, _ = r.render(cam)
                # Pass nominal FK view (outside mounted_wrong) so DA3 scales from FK without splats or calibration.
                views.append(CameraView(cam.name, rgb, dummy_k, sim.view(cam.name), dummy_bg, dummy_arm, dummy_bg))
            return views
        for cam in self.bundle.cameras:
            c = mujoco.mj_name2id(sim.model, mujoco.mjtObj.mjOBJ_CAMERA, cam.name)
            with mounted_wrong(sim.model, sim.data, c, self.errors.get(c)):
                rgb, _ = r.render(cam)
            view = sim.view(cam.name)
            key = np.round(view, 6).tobytes()
            if cam.name not in self._bg or self._bg[cam.name][0] != key:
                self._bg[cam.name] = (key, r.background(cam)[1])
            arm, arm_depth = r.robot_view(cam)
            views.append(CameraView(cam.name, rgb, intrinsics(sim.fovy(cam.name), cam.width, cam.height), view, self._bg[cam.name][1], arm, arm_depth))
        return views

    def _ik_path(self, q0: np.ndarray, P: np.ndarray, R: np.ndarray, J: np.ndarray, noise: OuNoise | None):
        """Joint values following the tip poses (with noise added if given), and whether IK kept up."""
        kin = self.kin
        kin.reset_ik(q0)
        for _ in range(60):  # settle onto the first pose before following
            kin.solve(P[0], R[0], J[0], dt=0.05, iterations=2)
        qs = []
        for p, r, j in zip(P, R, J):
            if noise is not None:
                n = noise.step()
                p = p + n[:3]
                r = Rotation.from_rotvec(n[3:]).as_matrix() @ r
            q = kin.solve(p, r, j, dt=1.0 / FPS, iterations=4)
            tp, tr = kin.tip(q)
            miss = np.linalg.norm(tp - p), np.arccos(np.clip((np.trace(tr.T @ r) - 1) / 2, -1, 1))
            if miss[0] > MAX_MISS[0] or miss[1] > MAX_MISS[1]:
                self.misses.append((len(qs), round(float(miss[0]), 3), round(float(miss[1]), 2), np.round(p, 2).tolist()))
                return None
            qs.append(q)
        return np.array(qs)

    def play(self, task: PseudoTask, rng: np.random.Generator, clean: bool, setting: tuple | None = None) -> Playing | None:
        """One playing of ``task`` in a fresh layout, or None when the arm can't reach it. ``setting`` (from
        ``sample_setting``) fixes the layout, the start and the camera jitter instead, for playing siblings."""
        for _ in range(8 if setting is None else 1):
            layout, start_p, jitter_seed = setting if setting is not None else sample_setting(task, rng)
            if layout is None:
                continue
            start_r = down_rotation(np.array([0.0, 1.0]), start_p[:2]) @ yaw_rot(0)
            keys = plan(task, layout, (start_p, start_r))
            P, R, J, reached = interpolate(keys)
            q0 = np.append(self.kin_ready, OPEN)
            clean_q = self._ik_path(q0, P, R, J, None)
            if clean_q is None:
                continue
            q = clean_q if clean else self._ik_path(q0, P, R, J, OuNoise(rng, 0.008, 0.06))
            if q is None:
                continue
            break
        else:
            return None
        self._jitter(np.random.default_rng(jitter_seed))
        return self._record(task, keys, layout, q, clean_q, reached, clean)

    def _record(self, task, keys, layout, q, clean_q, reached, clean) -> Playing:
        sim, kin = self.renderer.sim, self.kin
        d = sim.data
        objs = [Placed(o.shape, o.pos.copy(), o.rot.copy()) for o in layout]
        held, rel = None, None
        rows = {k: [] for k in ("position", "feature", "score", "valid", "context", "gripper_pos", "gripper_rot", "state", "chunk", "jaw", "step")}
        clean_tips = [kin.tip(qq) for qq in clean_q]
        T = len(q)
        for t in range(T):
            tp, tr = kin.tip(q[t])
            k = reached[t]
            if k > 0 and keys[k].attach and held is None:
                point = tp + tr @ np.asarray(so101.GRASP_OFFSET)
                for i, o in enumerate(objs):
                    if o.contains(point, GRASP_REACH):
                        held = i
                        rel = (tr.T @ (o.pos - tp), tr.T @ o.rot)
                        break
            if k > 0 and keys[k].detach and held is not None:
                o = objs[held]
                o.rot = yaw_rot(o.yaw)
                support = 0.0
                for j, other in enumerate(objs):
                    if j != held and other.contains(np.array([o.pos[0], o.pos[1], other.pos[2]]), 0.0):
                        support = max(support, other.pos[2] + other.shape.height / 2)
                o.pos[2] = support + o.shape.height / 2
                held = None
            if held is not None:
                objs[held].pos = tp + tr @ rel[0]
                objs[held].rot = tr @ rel[1]
            if t % STRIDE:
                continue
            d.qpos[self.arm] = q[t]
            self._set_objects(objs)
            mujoco.mj_forward(sim.model, d)
            ft = self.perception(self._views())
            tok = ft.tokens
            chunk = np.zeros((CHUNK, ACTION_DIM), np.float32)
            for i in range(CHUNK):
                cp, cr = clean_tips[min(t + 1 + i, T - 1)]
                chunk[i, :3] = tr.T @ (cp - tp)
                chunk[i, 3:9] = rot6d(tr.T @ cr)
                chunk[i, 9] = jaw_fraction(clean_q[min(t + 1 + i, T - 1)][5])
            rows["position"].append(tok.position.astype(np.float32))
            rows["feature"].append(tok.feature.astype(np.float16))
            rows["score"].append(tok.score.astype(np.float16))
            rows["valid"].append(tok.valid)
            rows["context"].append(ft.context.astype(np.float16))
            rows["gripper_pos"].append(tp)
            rows["gripper_rot"].append(tr)
            rows["state"].append(state_vector(tr, tp[2], jaw_fraction(q[t][5])))
            rows["chunk"].append(chunk)
            rows["jaw"].append(jaw_fraction(q[t][5]))
            rows["step"].append(t)
        return Playing(clean, {k: np.stack(v) for k, v in rows.items()})

    def group(self, tasks: list[PseudoTask], rng: np.random.Generator, playings: int = 4, clean: int = 2) -> list[list[Playing]] | None:
        """Sibling tasks (same objects) each played in the same ``playings`` settings, or None if a setting
        can't be found that every sibling can be played in."""
        m = self._compile(tasks[0])
        self._set_model(m)
        from ..expert import ready_pose

        self.kin_ready = ready_pose(m)
        out: list[list[Playing]] = [[] for _ in tasks]
        for i in range(playings):
            for _ in range(8):
                setting = sample_setting(tasks[0], rng)
                if setting[0] is None:
                    continue
                played = [self.play(t, rng, clean=i < clean, setting=setting) for t in tasks]
                if all(p is not None for p in played):
                    for o, p in zip(out, played):
                        o.append(p)
                    break
            else:
                return None
        return out

    def task(self, task: PseudoTask, rng: np.random.Generator, playings: int = 4, clean: int = 2) -> list[Playing] | None:
        """``playings`` playings of ``task`` (the first ``clean`` without noise), or None if it can't be played."""
        m = self._compile(task)
        self._set_model(m)
        from ..expert import ready_pose

        self.kin_ready = ready_pose(m)
        out = []
        for i in range(playings):
            p = self.play(task, rng, clean=i < clean)
            if p is None:
                return None
            out.append(p)
        return out


def sample_setting(task: PseudoTask, rng: np.random.Generator) -> tuple:
    """Where a playing happens: the objects' layout (None if they don't fit), the tip's start and a seed for the
    camera jitter."""
    return sample_layout(task, rng), np.array([rng.uniform(0.15, 0.25), rng.uniform(-0.08, 0.08), rng.uniform(0.14, 0.22)]), int(rng.integers(2**31))


def write_task(path: Path, task: PseudoTask, playings: list[Playing], group: int | None = None):
    """One file per task: every playing's frames concatenated, with ``playing`` saying whose each frame is."""
    keys = playings[0].frames.keys()
    arrays = {k: np.concatenate([p.frames[k] for p in playings]) for k in keys}
    arrays["playing"] = np.concatenate([np.full(len(p.frames["step"]), i) for i, p in enumerate(playings)])
    arrays["clean"] = np.array([p.clean for p in playings])
    arrays["family"] = np.array(task.family)
    if group is not None:
        arrays["group"] = np.array(group)  # Siblings share it, and their playings share settings in order.
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def generate(bundle: Bundle, out: Path, tasks: int, seed: int = 0, families=FAMILIES, device: str = "cuda", engine: str = "mujoco", siblings: int = 1, perception: str = "splat") -> int:
    """Writes ``tasks`` pseudo-tasks into ``out`` (``task_NNNNNN.npz``), with JSON progress lines. Resumes: tasks
    already written are skipped, and task ``i`` always uses seed ``seed + i``. With ``siblings`` above one, each
    of ``tasks`` groups is that many sibling tasks (``task_NNNNNN_K.npz``) played in the same settings."""
    if siblings > 1:
        return _generate_groups(bundle, out, tasks, seed, families, device, engine, siblings, perception)
    gen = PseudoGenerator(bundle, device=device, engine=engine, perception=perception)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pseudo.json").write_text(json.dumps({"families": list(families), "seed": seed, "fps": FPS, "stride": STRIDE, "engine": engine, "perception": perception}))
    i, done, t0 = 0, 0, time.time()
    while done < tasks:
        path = out / f"task_{done:06d}.npz"
        if path.exists():
            done += 1
            continue
        rng = np.random.default_rng(seed + i * 7919 + done)
        i += 1
        task = sample_task(rng, families)
        playings = gen.task(task, rng)
        if playings is None:
            continue
        write_task(path, task, playings)
        done += 1
        print(json.dumps({"done": done, "total": tasks, "family": task.family, "frames": int(sum(len(p.frames["step"]) for p in playings)), "seconds": round(time.time() - t0, 1)}), flush=True)
    return 0


def _generate_groups(bundle, out, groups, seed, families, device, engine, siblings, perception: str = "splat") -> int:
    gen = PseudoGenerator(bundle, device=device, engine=engine, perception=perception)
    out.mkdir(parents=True, exist_ok=True)
    (out / "pseudo.json").write_text(json.dumps({"families": list(families), "seed": seed, "fps": FPS, "stride": STRIDE, "engine": engine, "siblings": siblings, "perception": perception}))
    t0 = time.time()
    for g in range(groups):
        paths = [out / f"task_{g:06d}_{k}.npz" for k in range(siblings)]
        if all(p.exists() for p in paths):
            continue
        for attempt in range(20):
            rng = np.random.default_rng(seed + g * 7919 + attempt)
            first = sample_task(rng, families)
            tasks = [first] + [sibling(first, rng, families) for _ in range(siblings - 1)]
            played = gen.group(tasks, rng)
            if played is not None:
                break
        else:
            continue
        for p, t, pl in zip(paths, tasks, played):
            write_task(p, t, pl, group=g)
        print(json.dumps({"done": g + 1, "total": groups, "families": [t.family for t in tasks], "frames": int(sum(len(x.frames["step"]) for pl in played for x in pl)), "seconds": round(time.time() - t0, 1)}), flush=True)
    return 0


if __name__ == "__main__":
    from .. import bundle as B

    # bundle.json out tasks [seed] [family,family,...] [engine] [siblings] [perception]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    families = tuple(sys.argv[5].split(",")) if len(sys.argv) > 5 else FAMILIES
    engine = sys.argv[6] if len(sys.argv) > 6 else "mujoco"
    siblings = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    perception = sys.argv[8] if len(sys.argv) > 8 else "splat"
    sys.exit(generate(B.load(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), seed=seed, families=families, engine=engine, siblings=siblings, perception=perception))
