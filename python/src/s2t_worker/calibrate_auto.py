"""Automatic desk shots for camera calibration: the arm moves itself through planned poses that look at the board
from varied angles, and a shot is taken at each, so the hand-eye fit gets steady poses with the variety it
needs (hand-held shots settle while they're taken, and rarely tilt the wrist enough).

The poses are planned on the MuJoCo twin. Random joint vectors are kept when the wrist camera (at its current,
rough calibration) sees the board's centre above the jaws, from a set distance and at most a set angle from
straight down, with every link clear of the desk and of each other by a margin. A spread-out subset is visited
in a short order. Every step of every move is checked the same way; a move that fails goes through a safe pose
above the board instead, or is skipped.

On the arm (``calibrate auto``, started and watched by a person): torque goes on, the arm moves slowly (and
LeRobot's ``max_relative_target`` clamps each step), and it stops and holds when a joint lags its command (it
touched something) or the reads freeze. Ctrl-C stops and holds too; torque goes off only when the person says.
``--plan-only`` plans without the arm."""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import so101

#: The wrist camera's distance from the board's centre (metres) and the most its view may lean from straight
#: down (degrees): close enough that a turn and a shift of the camera look different, and tilted for variety.
DISTANCE = (0.18, 0.30)
MAX_LEAN_DEG = 50.0
#: Where in the wrist image the board's centre must fall (shares of width and height): above the jaws.
IMAGE_U = (0.2, 0.8)
IMAGE_V = (0.1, 0.55)
#: How close (metres) any link may come to the desk or to another link.
CLEARANCE = 0.02
#: Kept this far (degrees) inside each joint's model limits.
LIMIT_MARGIN_DEG = 8.0
#: Largest joint change per control tick while moving (degrees), at ``FPS``: about 9 degrees a second.
STEP_DEG = 0.3
FPS = 30
#: The SO-101's servos (as LeRobot tunes them) trail a moving command by several degrees, so a joint is judged
#: mid-move only on a gross lag; at the end of each move every joint must arrive within ``ARRIVE_DEG`` in
#: ``ARRIVE_S`` seconds. Either failing means the arm is held back (it touched something): stop and hold.
LAG_DEG = 20.0
ARRIVE_DEG = 8.0
ARRIVE_S = 3.0
#: How long the arm must hold still before a shot (seconds).
SETTLE_S = 0.8
ARM = 5  # the joints that move; the gripper stays where it is


@dataclass
class Planner:
    """The twin's geometry for planning: the wrist camera, the board, and contact checks with a margin."""

    model: mujoco.MjModel
    board_xy: np.ndarray
    camera: str = "wrist"

    def __post_init__(self):
        m = self.model
        self.data = mujoco.MjData(m)
        self.cam = m.camera(self.camera).id
        self.qadr = np.array([m.jnt_qposadr[m.joint(j).id] for j in so101.JOINTS])
        self.centre = np.array([*self.board_xy, 0.0])
        robot_root = m.body("base").id
        robot = {b for b in range(m.nbody) if m.body_rootid[b] == robot_root}
        solid = [g for g in range(m.ngeom) if m.geom_contype[g] or m.geom_conaffinity[g]]
        self.robot_geoms = [g for g in solid if m.geom_bodyid[g] in robot]
        self.world_geoms = [g for g in solid if m.geom_bodyid[g] == 0]
        # Link pairs that touch at the rest pose (meshes meeting at a joint) can't be told from a collision, so
        # only pairs apart at rest are watched; a link and its parent never are.
        self._set(m.qpos0[self.qadr])
        pairs = []
        for i, a in enumerate(self.robot_geoms):
            for b in self.robot_geoms[i + 1 :]:
                ba, bb = m.geom_bodyid[a], m.geom_bodyid[b]
                if ba == bb or m.body_parentid[ba] == bb or m.body_parentid[bb] == ba:
                    continue
                if self._distance(a, b) > CLEARANCE:
                    pairs.append((a, b))
        self.self_pairs = pairs
        # Likewise the parts already at the desk at rest (the base on it, the shoulder turning on the base) can't
        # come any closer, so only the others are watched against it.
        self.movers = [g for g in self.robot_geoms if not self._near_desk(g)]
        #: Pairs allowed closer than ``CLEARANCE`` (to how close they were where the arm started), and movers
        #: allowed near the desk likewise: the arm's own resting pose folds its links within a centimetre or two.
        self.allowed_pairs: dict[tuple[int, int], float] = {}
        self.allowed_desk: dict[int, float] = {}
        lo, hi = m.jnt_range[[m.joint(j).id for j in so101.JOINTS[:ARM]]].T
        margin = np.radians(LIMIT_MARGIN_DEG)
        self.lo, self.hi = lo + margin, hi - margin

    def _set(self, q: np.ndarray):
        self.data.qpos[self.qadr[: len(q)]] = q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_camlight(self.model, self.data)

    def _distance(self, a: int, b: int) -> float:
        return float(mujoco.mj_geomDistance(self.model, self.data, a, b, 1.0, None))

    def _near_desk(self, g: int) -> bool:
        if self.data.geom_xpos[g][2] - self.model.geom_rbound[g] < CLEARANCE and self._below_plane(g):
            return True
        return any(self._distance(g, w) < CLEARANCE for w in self.world_geoms)

    def _desk_gap(self, g: int) -> float:
        """How far geom ``g`` is from the desk collider and the plane z = 0, whichever is nearer."""
        gaps = [self._distance(g, w) for w in self.world_geoms]
        m, d = self.model, self.data
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            gaps.append(float((m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min()))
        else:
            gaps.append(float(d.geom_xpos[g][2] - m.geom_rbound[g]))
        return min(gaps)

    def tolerate(self, start: np.ndarray, slack: float = 0.003):
        """Lets the pose the arm starts in count as safe: parts already closer than ``CLEARANCE`` there may stay
        that close (less ``slack``) but come no closer."""
        self._set(start)
        self.allowed_pairs = {(a, b): d - slack for a, b in self.self_pairs if (d := self._distance(a, b)) < CLEARANCE}
        self.allowed_desk = {g: d - slack for g in self.movers if (d := self._desk_gap(g)) < CLEARANCE}

    def safe(self, q: np.ndarray) -> bool:
        """Whether joints ``q`` keep every moving link ``CLEARANCE`` from the desk, the desk plane and each other
        (or, for parts close where the arm started, no closer than they were; see ``tolerate``)."""
        self._set(q)
        for g in self.movers:
            if self._near_desk(g) and self._desk_gap(g) < self.allowed_desk.get(g, CLEARANCE):
                return False
        return all(self._distance(a, b) >= self.allowed_pairs.get((a, b), CLEARANCE) for a, b in self.self_pairs)

    def _below_plane(self, g: int) -> bool:
        """Whether geom ``g`` comes within ``CLEARANCE`` of the plane z = 0 (the desk's level, whatever its collider)."""
        m, d = self.model, self.data
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            a, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            v = m.mesh_vert[a : a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            return float(v[:, 2].min()) < CLEARANCE
        return True

    def view(self, q: np.ndarray) -> tuple[float, float, np.ndarray] | None:
        """Where the board's centre falls in the wrist image at ``q``: (distance, lean in degrees, (u, v) as
        shares of the image), or None when it is behind the camera."""
        self._set(q)
        m, d = self.model, self.data
        pos, rot = d.cam_xpos[self.cam], d.cam_xmat[self.cam].reshape(3, 3)
        local = rot.T @ (self.centre - pos)
        if local[2] >= 0:
            return None
        w, h = m.cam_resolution[self.cam] if m.cam_resolution[self.cam][0] else (640, 480)
        f = h / 2 / np.tan(np.radians(m.cam_fovy[self.cam]) / 2)
        uv = np.array([(w / 2 + f * local[0] / -local[2]) / w, (h / 2 - f * local[1] / -local[2]) / h])
        to_cam = pos - self.centre
        lean = np.degrees(np.arccos(np.clip(to_cam[2] / np.linalg.norm(to_cam), -1, 1)))
        return float(np.linalg.norm(to_cam)), float(lean), uv

    def good_view(self, q: np.ndarray) -> bool:
        v = self.view(q)
        if v is None:
            return False
        dist, lean, uv = v
        return DISTANCE[0] <= dist <= DISTANCE[1] and lean <= MAX_LEAN_DEG and IMAGE_U[0] <= uv[0] <= IMAGE_U[1] and IMAGE_V[0] <= uv[1] <= IMAGE_V[1]

    def camera_pose(self, q: np.ndarray) -> np.ndarray:
        self._set(q)
        return np.concatenate([self.data.cam_xpos[self.cam], self.data.cam_xmat[self.cam]])


def plan_poses(planner: Planner, count: int, rng: np.random.Generator, samples: int = 40000) -> list[np.ndarray]:
    """``count`` arm poses (five joints, MuJoCo radians) that see the board well and are safe, spread out in where
    the camera is and which way it faces."""
    candidates = []
    for _ in range(samples):
        q = rng.uniform(planner.lo, planner.hi)
        if planner.good_view(q):
            candidates.append(q)
    # Good views are rare among random poses; more grow around each one found.
    grown = []
    for q in candidates:
        for _ in range(20):
            r = np.clip(q + rng.normal(0, np.radians(6), len(q)), planner.lo, planner.hi)
            if planner.good_view(r):
                grown.append(r)
    candidates = [q for q in candidates + grown if planner.safe(q)]
    if len(candidates) < count:
        raise ValueError(f"only {len(candidates)} safe poses see the board well; is it within reach (centre {planner.board_xy})?")
    # Spread: farthest-point selection on the camera's position (per 5 cm) and orientation (per ~10 degrees).
    feats = np.array([planner.camera_pose(q) for q in candidates])
    feats = np.concatenate([feats[:, :3] / 0.05, feats[:, 3:] / 0.17], 1)
    first = int(np.argmin([planner.view(q)[1] for q in candidates]))  # the most straight-down view
    chosen = [first]
    dist = np.linalg.norm(feats - feats[first], axis=1)
    while len(chosen) < count:
        nxt = int(np.argmax(dist))
        chosen.append(nxt)
        dist = np.minimum(dist, np.linalg.norm(feats - feats[nxt], axis=1))
    return [candidates[i] for i in chosen]


def steps(a: np.ndarray, b: np.ndarray, step_deg: float = STEP_DEG) -> list[np.ndarray]:
    """Joint vectors from ``a`` to ``b`` (inclusive of ``b``), no joint changing more than ``step_deg`` a step."""
    n = max(1, int(np.ceil(np.degrees(np.max(np.abs(b - a))) / step_deg)))
    return [a + (b - a) * (i / n) for i in range(1, n + 1)]


def route(planner: Planner, a: np.ndarray, b: np.ndarray, hub: np.ndarray) -> list[np.ndarray] | None:
    """A safe path of small steps from ``a`` to ``b``: straight in joint space, or through ``hub``; None when
    neither is safe."""
    for via in ([b], [hub, b]):
        path, at = [], a
        for target in via:
            path += steps(at, target)
            at = target
        if all(planner.safe(q) for q in path):
            return path
    return None


def order(poses: list[np.ndarray], start: np.ndarray) -> list[np.ndarray]:
    """``poses`` in a short visiting order from ``start`` (nearest first, in the largest joint change)."""
    left = list(poses)
    out, at = [], start
    while left:
        i = int(np.argmin([np.max(np.abs(q - at)) for q in left]))
        at = left.pop(i)
        out.append(at)
    return out


def auto_capture(rig, bundle, out: Path, board_xy: tuple[float, float], count: int, plan_only: bool, say=print, seed: int = 0, yes: bool = False) -> int:
    """Plans the poses and, unless ``plan_only``, moves the arm through them and saves a shot at each (see the
    module docs for the stops). With ``yes`` (the person at the arm has agreed beforehand), it starts after a
    countdown instead of waiting for ENTER, and at the end holds the arm until ``<out>/release`` exists."""
    from dataclasses import replace

    import cv2

    from .calibrate import Steady, detect, board, save_shot
    from .vda.real import MAX_STEP, FrozenReads  # noqa: F401 - MAX_STEP documents the shared clamp

    model = mujoco.MjModel.from_xml_path(str(bundle.mjcf))
    planner = Planner(model, np.asarray(board_xy, float))
    say(f"planning {count} poses looking at the board centred at {board_xy} m from the base...")
    poses = plan_poses(planner, count, np.random.default_rng(seed))
    hub = poses[0]
    for q in poses:
        dist, lean, _ = planner.view(q)
        say(f"  pose {np.round(np.degrees(q), 0).tolist()} deg: camera {dist * 100:.0f} cm from the board, {lean:.0f} deg from straight down")
    if plan_only:
        return 0

    from lerobot.robots.utils import make_robot_from_config

    from .record import robot_config

    robot = make_robot_from_config(replace(robot_config(rig), max_relative_target=MAX_STEP))
    # (MAX_STEP is wide enough for the soft servos to pull against gravity; the slow steps come from here.)
    # The start must be safe before torque goes on: read it on the bus alone first.
    robot.bus.connect()
    first = robot.bus.sync_read("Present_Position")
    robot.bus.disconnect(disable_torque=False)
    here = so101.from_lerobot(np.array([first[j] for j in so101.JOINTS], np.float32))[:ARM]
    planner.tolerate(here)
    if not planner.safe(here):
        say("the arm's pose now is too close to the desk or to itself to start from; move it by hand to stand upright, then run again")
        return 1
    robot.connect(calibrate=False)
    names = list(robot.cameras)
    b = board()
    out.mkdir(parents=True, exist_ok=True)

    def read():
        obs = robot.get_observation()
        return obs, np.array([obs[f"{j}.pos"] for j in so101.JOINTS], np.float32)

    def send(q_mj: np.ndarray, gripper: float):
        deg = so101.to_lerobot(np.append(q_mj, 0.0))
        robot.send_action({**{f"{j}.pos": float(v) for j, v in zip(so101.JOINTS[:ARM], deg[:ARM])}, "gripper.pos": gripper})

    stop = "done"
    obs, reading = read()
    gripper = float(reading[5])
    start = so101.from_lerobot(reading)[:ARM]
    send(start, gripper)  # hold where it is
    plan = order(poses, start)
    if yes:
        for n in range(5, 0, -1):
            say(f"torque is on and holding. {len(plan)} poses planned; moving in {n} s (Ctrl-C stops and holds)")
            time.sleep(1)
    else:
        say(f"torque is on and holding. {len(plan)} poses planned; press ENTER to start moving, Ctrl-C stops and holds")
        input()
    frozen = FrozenReads()
    at = start
    saved = 0
    try:
        for k, target in enumerate(plan + [start]):
            path = route(planner, at, target, hub)
            if path is None:
                say(f"skipping pose {k}: no safe path to it")
                continue
            for q in path:
                t0 = time.perf_counter()
                send(q, gripper)
                obs, reading = read()
                cmd = np.degrees(q)
                lag = np.max(np.abs(np.degrees(so101.from_lerobot(reading)[:ARM]) - cmd))
                if lag > LAG_DEG:
                    raise RuntimeError(f"a joint is {lag:.0f} deg behind its command: the arm may have touched something")
                wanted = so101.to_lerobot(np.append(q, 0.0))
                wanted[5] = gripper
                if frozen(reading, wanted):
                    raise RuntimeError("the joint reads froze (check the USB cable)")
                time.sleep(max(0.0, 1 / FPS - (time.perf_counter() - t0)))
            arrive = time.monotonic() + ARRIVE_S
            while True:
                send(target, gripper)
                reading = read()[1]
                off = np.max(np.abs(np.degrees(so101.from_lerobot(reading)[:ARM] - target)))
                if off <= ARRIVE_DEG:
                    break
                if time.monotonic() > arrive:
                    raise RuntimeError(f"a joint stopped {off:.0f} deg short of its target: the arm may have touched something")
                time.sleep(1 / FPS)
            at = target
            if k == len(plan):
                break  # back at the start pose
            steady = Steady(seconds=SETTLE_S)
            while not steady(read()[1], time.monotonic()):
                time.sleep(1 / FPS)
            for _ in range(4):
                for cam in robot.cameras.values():
                    cam.async_read()
                time.sleep(1 / FPS)
            obs, reading = read()
            shot = save_shot(out, {n: obs[n] for n in names}, reading)
            saved += 1
            counts = [0 if (d := detect(b, np.ascontiguousarray(obs[n]))) is None else len(d.ids) for n in names]
            say(f"pose {k + 1}/{len(plan)}: saved {shot.name}: " + ", ".join(f"{n} {c} corners" for n, c in zip(names, counts)))
    except KeyboardInterrupt:
        stop = "stopped by Ctrl-C"
    except RuntimeError as e:
        stop = str(e)
    obs, reading = read()
    robot.send_action({f"{j}.pos": float(v) for j, v in zip(so101.JOINTS, reading)})
    release = out / "release"
    say(f"stopping ({stop}); {saved} shots saved in {out}. Holding the arm: support it, then "
        + (f"create {release} to switch torque off" if yes else "press ENTER to switch torque off"))
    try:
        if yes:
            while not release.exists():
                try:
                    time.sleep(0.2)
                except KeyboardInterrupt:
                    pass  # keeps holding: torque goes off only on release
        else:
            input()
    finally:
        robot.disconnect()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit("use `s2t-worker calibrate auto`")
