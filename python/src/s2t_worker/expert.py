"""Scripted experts: they know where everything is and move the arm through waypoints, solving inverse
kinematics with mink. Demonstrations from them are what policies learn from.

The plan is a list of timed waypoints for the grasp point (top-down) and the gripper. Each control frame
interpolates the current waypoint smoothly and runs a few IK steps from the previous solution, so the
commanded joint trajectory is smooth; the position servos then track it in the physics.

The SO-101 has five arm joints, so a top-down grasp fixes everything but the roll about the fingers. The
expert first approaches with that roll free, then turns the jaws to the cube face nearest the roll it
arrived with, so the wrist never spins further than it must. Reorienting turns the jaws again while the object
is lifted, by the turn that brings its long side to the target direction. Position outweighs orientation in the IK:
five joints can't always match both, and millimetres across the jaws matter more than degrees of tilt.

Every object is a box to the expert, which real scanned objects aren't, so its default grasp sometimes misses,
or wedges the object in the jaws. A :class:`Grasp` varies it (across the other side, higher, or slid along the
jaw pads), and :class:`SequenceExpert` can search candidate grasps in a copy of the simulation before each step
(see :func:`candidate_grasps`)."""

from __future__ import annotations

from dataclasses import dataclass

import mink
import mujoco
import numpy as np

from . import so101
from .tasks import Episode, half_turn

#: Heights above the object's centre, in metres.
HOVER = 0.10
LIFT = 0.12
#: Room left between the fixed jaw and a random shape's side as the hand comes down, in metres.
JAW_CLEARANCE = 0.004
#: The grasp point stops at least this high, so the fixed jaw's tip (about 2.6 cm further along the
#: fingers) clears the table by a few millimetres.
MIN_GRASP_HEIGHT = 0.029
#: How far below its top a tall object is gripped: the jaws reach only so far down before the hand meets it.
GRASP_DEPTH = 0.03
#: How far the fixed jaw's tip reaches below the grasp point, in metres.
JAW_TIP = 0.026
#: How far a reorienting hand slides its fixed jaw away from the object after letting go, in metres.
BACK_OFF = 0.012


@dataclass(frozen=True)
class Grasp:
    """A variation on the expert's default grasp."""

    #: Close across the object's other side (only when that side fits the jaws too).
    other_axis: bool = False
    #: Grip this much higher than the default height, metres (never closer than ``TOP_MARGIN`` to the top).
    raise_m: float = 0.0
    #: Grip this far along the jaw pads from the object's centre (square to the jaws' closing), metres.
    slide_m: float = 0.0
    #: Turn the jaws this far from square to the object's side, radians (scans are rarely boxes).
    yaw_rad: float = 0.0


#: The grasp point stays at least this far below an object's top, so the jaws close on more than an edge.
TOP_MARGIN = 0.008
#: How wide an object's other side may be for the jaws to close across it, metres.
OTHER_AXIS_MAX = 0.055


def _raise_room(height: float) -> float:
    """How much higher than the default the jaws may grip an object this tall resting on the desk, metres. The
    default height is ``PickPlaceExpert.reset``'s."""
    default = max(min(height / 2, height - GRASP_DEPTH), MIN_GRASP_HEIGHT)
    return height - TOP_MARGIN - default


#: How far a refined grasp may turn the jaws from square, radians.
REFINE_YAW = 0.5
#: How far a refined grasp may slide along the pads, metres (a short item, less).
REFINE_SLIDE = 0.015


def refine_grasp(score, start: Grasp, length: float, width: float, height: float, rng: np.random.Generator,
                 rounds: int = 4, samples: int = 6, elite: int = 2) -> Grasp | None:
    """Searches continuous grasps when no candidate works: the cross-entropy method over raise, slide, jaw yaw
    and axis, from ``start`` (the best candidate). ``score(grasp)`` plays the step and returns 1 when it meets
    the goal and less the further it got (lifted, near the goal). Returns the first grasp that scores 1, or
    None."""
    room = max(_raise_room(height), 0.0)
    slide = REFINE_SLIDE if length > 0.03 else REFINE_SLIDE / 3
    other = length <= OTHER_AXIS_MAX and length <= 1.2 * width
    lo, hi = np.array([0.0, -slide, -REFINE_YAW]), np.array([room, slide, REFINE_YAW])
    mean = np.clip([start.raise_m, start.slide_m, start.yaw_rad], lo, hi)
    std = (hi - lo) / 3
    p_other = (0.7 if start.other_axis else 0.3) if other else 0.0
    for _ in range(rounds):
        tried = []
        for _ in range(samples):
            x = np.clip(rng.normal(mean, std), lo, hi)
            g = Grasp(other_axis=bool(rng.random() < p_other), raise_m=round(float(x[0]), 4),
                      slide_m=round(float(x[1]), 4), yaw_rad=round(float(x[2]), 3))
            value = score(g)
            if value >= 1.0:
                return g
            tried.append((value, g, x))
        tried.sort(key=lambda r: -r[0])
        best = np.array([r[2] for r in tried[:elite]])
        mean, std = best.mean(axis=0), np.maximum(best.std(axis=0), (hi - lo) / 20)
        if other:
            p_other = float(np.clip(np.mean([r[1].other_axis for r in tried[:elite]]), 0.1, 0.9))
    return None


def candidate_grasps(length: float, width: float, height: float) -> list[Grasp]:
    """The grasps a search tries for a box-like object this size (its long side first), most likely first: the
    default, gripping higher (short items wedge between the jaws when gripped low), slid along the pads (scans
    are rarely centred on their mass), and across the other side when it fits."""
    out = [Grasp()]
    # Even a few millimetres higher can free an item that wedges.
    room = _raise_room(height)
    raises = sorted({round(min(r, room), 3) for r in (0.01, 0.02) if room >= 0.002})
    out += [Grasp(raise_m=r) for r in raises]
    if length > 0.03:
        out += [Grasp(slide_m=0.01), Grasp(slide_m=-0.01)]
    if length <= OTHER_AXIS_MAX and length <= 1.2 * width:
        out.append(Grasp(other_axis=True))
        if raises:
            out.append(Grasp(other_axis=True, raise_m=raises[0]))
    return out


@dataclass
class Waypoint:
    seconds: float
    position: np.ndarray  # grasp point, world
    gripper: float  # radians
    align: bool  # whether the jaws are turned to the object yet
    turn: float = 0.0  # how much of a reorient task's turn is done, 0 to 1
    back: float = 0.0  # metres the fixed jaw has backed away from the object, after letting go


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def down_rotation(jaw_axis_xy: np.ndarray, outward_xy: np.ndarray, tilt: float = so101.APPROACH_TILT) -> np.ndarray:
    """The tip site's orientation for a grasp from above: fingers (+X) pointing down, leaning ``tilt``
    radians towards ``outward_xy`` (away from the base), and jaws opening (+Z) as near ``jaw_axis_xy`` as
    that allows."""
    out = np.array([outward_xy[0], outward_xy[1], 0.0])
    out /= np.linalg.norm(out) + 1e-12
    x = np.array([0.0, 0.0, -np.cos(tilt)]) + out * np.sin(tilt)
    z = np.array([jaw_axis_xy[0], jaw_axis_xy[1], 0.0])
    z -= x * (z @ x)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def tip_for(grasp: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Where the tip site goes so the grasp point lands on ``grasp``."""
    return grasp - rotation @ np.asarray(so101.GRASP_OFFSET)


class Ik:
    """mink IK on the tip site, warm-started from its last solution."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.config = mink.Configuration(model)
        # Five joints can't match every position and orientation, so position dominates: a few degrees of
        # wrist angle don't matter to a grasp, but a few millimetres across the jaws do.
        self.tip = mink.FrameTask(so101.TIP_SITE, "site", position_cost=20.0, orientation_cost=0.5, lm_damping=1e-2)
        # Roll about the fingers left free: rotation costs per tip-frame axis (x is along the fingers).
        self.tip_free_roll = mink.FrameTask(
            so101.TIP_SITE, "site", position_cost=20.0, orientation_cost=np.array([0.0, 0.5, 0.5]), lm_damping=1e-2
        )
        self.posture = mink.PostureTask(model, cost=1e-3)
        self.limits = [mink.ConfigurationLimit(model)]
        self.arm_qpos = np.array([model.jnt_qposadr[model.joint(j).id] for j in so101.JOINTS[:5]])

    def reset(self, qpos: np.ndarray):
        self.config.update(qpos.copy())
        self.posture.set_target_from_configuration(self.config)

    def tip_rotation(self) -> np.ndarray:
        return self.config.get_transform_frame_to_world(so101.TIP_SITE, "site").rotation().as_matrix()

    def solve(self, tip_position: np.ndarray, rotation: np.ndarray, free_roll: bool, dt: float, iterations: int = 3):
        task = self.tip_free_roll if free_roll else self.tip
        task.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(rotation), tip_position))
        for _ in range(iterations):
            vel = mink.solve_ik(self.config, [task, self.posture], dt, solver="daqp", damping=1e-3, limits=self.limits)
            self.config.integrate_inplace(vel, dt)
        return self.config.q[self.arm_qpos].copy()


def ready_pose(model: mujoco.MjModel, grasp_point=(0.20, 0.0, 0.18)) -> np.ndarray:
    """A pose to start episodes from: gripper above the table in front of the base, pointing down."""
    ik = Ik(model)
    q0 = model.qpos0.copy()
    ik.reset(q0)
    rot = down_rotation(np.array([1.0, 0.0]), np.array([1.0, 0.0]))
    tip = tip_for(np.asarray(grasp_point), rot)
    for _ in range(100):
        arm = ik.solve(tip, rot, free_roll=True, dt=0.05)
    return arm


class PickPlaceExpert:
    """Picks the episode's object straight down and lifts it; with ``place``, carries it to the target and
    sets it down, turned to the episode's ``target_yaw`` when it has one."""

    def __init__(self, model: mujoco.MjModel, object_body: str, place: bool):
        self.model = model
        self.body = model.body(object_body).id
        own = np.flatnonzero(model.geom_bodyid == self.body)
        # A library object has no geom of its own (its model hangs below it); its episode says its height.
        self.half_height = 0.02
        if len(own):
            geom = int(own[0])
            self.half_height = float(model.geom_size[geom][2] if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX else model.geom_size[geom][0])
        self.place = place
        self.elongated = False
        self.shift = 0.0
        self.ik = Ik(model)
        # Where the fixed jaw's pad sits from the grasp point along the jaw axis (negative: the fixed side).
        # It's rigid on the gripper, so one forward pass at the home pose finds it.
        d = mujoco.MjData(model)
        mujoco.mj_forward(model, d)
        site = model.site(so101.TIP_SITE).id
        pad = d.geom_xpos[model.geom("static_finger_pad").id] - d.site_xpos[site]
        self.fixed_jaw = float((d.site_xmat[site].reshape(3, 3).T @ pad)[2] - so101.GRASP_OFFSET[2])
        self.plan: list[Waypoint] = []
        self.jaw_rotation = None
        self.turn_angle = 0.0
        self.grasp = Grasp()

    def reset(
        self,
        data: mujoco.MjData,
        episode: Episode,
        rise: float = 0.0,
        clear: float = 0.0,
        rim: float = 0.0,
        grasp: Grasp = Grasp(),
    ):
        """Plans the episode from ``data``'s state. Placing sets the object down ``rise`` metres higher than it
        started (onto a container's floor), carrying it with its centre at least ``clear`` metres above the
        desk (over a container's rim). With a ``rim`` height, the jaws let go before their tips go below it,
        dropping the object the rest of the way: opening jaws inside a cup or bowl knock it over. ``grasp`` varies
        the default grasp."""
        self.grasp = grasp
        # A random object (shape tasks) says its own height, and whether only its short side fits the jaws.
        self.elongated = False
        self.shift = 0.0
        if episode.shape is not None:
            self.half_height = episode.shape.height / 2
            self.elongated = episode.shape.elongated
            # The hand comes down off-centre, toward the moving jaw, so the fixed jaw lands just outside the
            # object; the moving jaw then presses it against the fixed one without shoving it across the desk
            # first. Narrow and round objects roll or tip when shoved. Placing keeps the same offset.
            across = episode.shape.width if self.elongated else min(episode.shape.length, episode.shape.width)
            if grasp.other_axis and not self.elongated:
                across = max(episode.shape.length, episode.shape.width)
            self.shift = max(0.0, -self.fixed_jaw - across / 2 - JAW_CLEARANCE)
        self.ik.reset(data.qpos)
        self.jaw_rotation = None
        # Footprints repeat every half turn, so the long side never turns more than 90 degrees.
        self.turn_angle = half_turn(episode.target_yaw - episode.object_yaw) if episode.target_yaw is not None else 0.0
        # A turned object is set down from as low as the jaw tips allow and let go of slowly: lying cylinders
        # are gripped above their middle, and dropped from higher they roll centimetres off their spot.
        self.release, self.open_seconds = (0.0, 1.0) if episode.target_yaw is not None else (0.005, 0.6)
        self.back_off = BACK_OFF if episode.target_yaw is not None else 0.0
        obj = data.xpos[self.body].copy()
        start = data.site_xpos[self.model.site(so101.TIP_SITE).id] + self.ik.tip_rotation() @ np.asarray(so101.GRASP_OFFSET)
        # The middle, unless that's out of the jaws' reach from the top (objects over twice GRASP_DEPTH tall).
        top = obj[2] + self.half_height
        grasp_z = max(min(obj[2], top - GRASP_DEPTH), MIN_GRASP_HEIGHT)
        if grasp.raise_m:
            grasp_z = max(min(grasp_z + grasp.raise_m, top - TOP_MARGIN), grasp_z)
        self.outward = obj[:2]
        above = obj + [0, 0, HOVER]
        at = np.array([obj[0], obj[1], grasp_z])
        lifted = obj + [0, 0, LIFT]
        o, c = so101.GRIPPER_OPEN, so101.GRIPPER_CLOSED
        plan = [
            Waypoint(0.0, start, o, False),
            Waypoint(1.6, above, o, False),
            Waypoint(0.8, above, o, True),  # turn the jaws to the object
            Waypoint(1.0, at, o, True),
            Waypoint(0.8, at, c, True),
            Waypoint(1.0, lifted, c, True),
        ]
        if self.place:
            t = np.array([episode.target_xy[0], episode.target_xy[1], obj[2]])
            # Carried over anything in the way: the grasp point rides as far above the object's centre as it
            # was gripped, so the centre clears ``clear``.
            carry = max(obj[2] + LIFT, clear + (grasp_z - obj[2]) + 0.02)
            plan[-1] = Waypoint(plan[-1].seconds, np.array([obj[0], obj[1], carry]), c, True)
            down = grasp_z + rise + self.release
            if rim:
                down = max(down, rim + JAW_TIP + 0.008)
            plan += [
                Waypoint(1.8, np.array([t[0], t[1], carry]), c, True, turn=1.0),
                Waypoint(1.0, np.array([t[0], t[1], down]), c, True, turn=1.0),
                Waypoint(self.open_seconds, np.array([t[0], t[1], down]), o, True, turn=1.0),
            ]
            if self.back_off:
                # The object was pressed against the fixed jaw, so rising straight up drags or tips it: slide
                # the jaw clear first.
                plan.append(Waypoint(0.5, plan[-1].position, o, True, turn=1.0, back=self.back_off))
            plan += [
                Waypoint(0.8, np.array([t[0], t[1], obj[2] + rise + HOVER]), o, True, turn=1.0, back=self.back_off),
            ]
        plan.append(Waypoint(0.6, plan[-1].position, plan[-1].gripper, True, turn=plan[-1].turn, back=plan[-1].back))
        self.plan = plan
        self.object_yaw = episode.object_yaw

    @property
    def duration(self) -> float:
        return sum(w.seconds for w in self.plan)

    def _jaws(self) -> np.ndarray:
        """The jaw direction: of the object's two face axes, the one closer to square with the lean (a jaw
        axis along the lean would tilt the jaws and land the fixed one on top of the object), signed to the
        roll the arm arrived with so the wrist turns as little as possible. An elongated object is only
        gripped across its short side (its yaw is its long side's direction)."""
        current = self.ik.tip_rotation()[:, 2][:2]
        out = self.outward / (np.linalg.norm(self.outward) + 1e-12)
        angles = (self.object_yaw + np.pi / 2,) if self.elongated else (self.object_yaw, self.object_yaw + np.pi / 2)
        axes = [np.array([np.cos(a), np.sin(a)]) for a in angles]
        axis = min(axes, key=lambda d: abs(d @ out))
        if self.grasp.other_axis and not self.elongated:
            axis = max(axes, key=lambda d: abs(d @ out))
        axis = axis if axis @ current >= 0 else -axis
        if self.grasp.yaw_rad:
            c, s = np.cos(self.grasp.yaw_rad), np.sin(self.grasp.yaw_rad)
            axis = np.array([c * axis[0] - s * axis[1], s * axis[0] + c * axis[1]])
        return axis

    def act(self, t: float, dt: float) -> np.ndarray:
        """The six joint targets (radians) at ``t`` seconds into the episode."""
        elapsed, prev = 0.0, self.plan[0]
        target = self.plan[-1]
        k = 1.0
        for w in self.plan[1:]:
            if t < elapsed + w.seconds:
                target, k = w, smoothstep((t - elapsed) / w.seconds)
                break
            elapsed += w.seconds
            prev = w
        position = prev.position + (target.position - prev.position) * k
        gripper = prev.gripper + (target.gripper - prev.gripper) * k
        outward = position[:2] if np.linalg.norm(position[:2]) > 1e-3 else self.outward
        if target.align and self.jaw_rotation is None:
            self.jaw_axis = self._jaws()
            self.jaw_rotation = True
        if self.jaw_rotation is None:
            rotation, free = down_rotation(self.ik.tip_rotation()[:, 2][:2] + 1e-9, outward), True
        else:
            # Re-derived each frame so the lean keeps pointing away from the base while carrying.
            a = self.turn_angle * (prev.turn + (target.turn - prev.turn) * k)
            c, s = np.cos(a), np.sin(a)
            jaws = np.array([c * self.jaw_axis[0] - s * self.jaw_axis[1], s * self.jaw_axis[0] + c * self.jaw_axis[1]])
            rotation, free = down_rotation(jaws, outward), False
        if self.jaw_rotation is not None and (self.shift or self.grasp.slide_m):
            # Eased in while the jaws turn to the object, then held (placing keeps the offsets, so the object
            # still lands on its spot).
            ramp = k if (target.align and not prev.align) else 1.0
            position = position + rotation[:, 2] * self.shift * ramp
            along = np.array([-jaws[1], jaws[0], 0.0])
            position = position + along * self.grasp.slide_m * ramp
        back = prev.back + (target.back - prev.back) * k
        if back:
            # The fixed jaw sits on the jaw axis's negative side, so backing away from the object is that way.
            position = position - rotation[:, 2] * back
        tip = tip_for(position, rotation)
        arm = self.ik.solve(tip, rotation, free_roll=free, dt=dt)
        return np.append(arm, gripper)


class SequenceExpert:
    """Runs one pick-and-place after another with one :class:`PickPlaceExpert`: each step names the body to
    move and its synthetic episode (where it goes, how it's turned), and is planned from the state the
    previous one left, so later steps see where earlier objects really ended up."""

    def __init__(self, model: mujoco.MjModel, first_body: str):
        self.model = model
        self.pick = PickPlaceExpert(model, first_body, place=True)
        self.steps: list = []
        self.data = None
        self.trial = None
        self.grasps = None
        self.index, self.start, self.step_seconds = 0, 0.0, 0.0
        #: Each step's grasp, how many grasps its search tried, and whether one met the goal in its trial.
        self.chosen: list[tuple[Grasp, int, bool]] = []

    def reset(self, data: mujoco.MjData, steps: list, trial=None, grasps=None) -> None:
        """``steps`` are callables that, given the data now, return ``(body, episode, rise, clear, rim)`` (see
        :meth:`PickPlaceExpert.reset`). With ``trial``, each step searches for a grasp first:
        ``trial(index, reset)`` plays step ``index`` in a copy of the simulation, after ``reset(copy)`` plans it,
        and scores it: 1 when its goal was met, less the further it got. The first candidate grasp that meets it
        is used; if none does, :func:`refine_grasp` searches on from the best (and the default is used if that
        fails too). The physics is deterministic, so the step then goes as it did in the trial. ``grasps`` (one
        per step, from an earlier run of the same episode) are used as they are, without searching."""
        self.data, self.steps, self.trial, self.index, self.start = data, steps, trial, 0, 0.0
        self.grasps = list(grasps) if grasps else None
        self.chosen = []
        self._begin()
        self.step_seconds = self.pick.duration

    def _begin(self) -> None:
        body, episode, rise, clear, rim = self.steps[self.index](self.data)
        self.pick.body = self.model.body(body).id
        chosen, tried, found = Grasp(), 0, False
        if self.grasps is not None and self.index < len(self.grasps):
            chosen, found = self.grasps[self.index], True
        elif self.trial is not None:
            shape = episode.shape
            scores: list[tuple[float, Grasp]] = []

            def score(grasp: Grasp) -> float:
                def plan(copy):
                    self.pick.reset(copy, episode, rise=rise, clear=clear, rim=rim, grasp=grasp)

                value = float(self.trial(self.index, plan))
                scores.append((value, grasp))
                return value

            for grasp in candidate_grasps(shape.length, shape.width, shape.height):
                if score(grasp) >= 1.0:
                    chosen, found = grasp, True
                    break
            else:
                # Seeded by the step, so a screened episode and its replay search alike.
                best = max(scores, key=lambda r: r[0])[1]
                refined = refine_grasp(score, best, shape.length, shape.width, shape.height, np.random.default_rng(self.index))
                if refined is not None:
                    chosen, found = refined, True
            tried = len(scores)
        self.chosen.append((chosen, tried, found))
        self.pick.reset(self.data, episode, rise=rise, clear=clear, rim=rim, grasp=chosen)

    @property
    def duration(self) -> float:
        return self.step_seconds * len(self.steps)

    def act(self, t: float, dt: float) -> np.ndarray:
        if t - self.start >= self.pick.duration and self.index < len(self.steps) - 1:
            self.index += 1
            self.start = t
            self._begin()
        # The step's trial played it at k * dt. t - start differs from that in the last bit, and contact physics
        # grows that into a different grasp, so the step is given exactly its trial's times.
        return self.pick.act(round((t - self.start) / dt) * dt, dt)
