"""Scripted experts: they know where everything is and move the arm through waypoints, solving inverse
kinematics with mink. Demonstrations from them are what policies learn from.

The plan is a list of timed waypoints for the grasp point (top-down) and the gripper. Each control frame
interpolates the current waypoint smoothly and runs a few IK steps from the previous solution, so the
commanded joint trajectory is smooth; the position servos then track it in the physics.

The SO-101 has five arm joints, so a top-down grasp fixes everything but the roll about the fingers. The
expert first approaches with that roll free, then turns the jaws to the cube face nearest the roll it
arrived with, so the wrist never spins further than it must. Position outweighs orientation in the IK:
five joints can't always match both, and millimetres across the jaws matter more than degrees of tilt."""

from __future__ import annotations

from dataclasses import dataclass

import mink
import mujoco
import numpy as np

from . import so101
from .tasks import Episode

#: Heights above the object's centre, in metres.
HOVER = 0.10
LIFT = 0.12
#: The grasp point stops at least this high, so the fixed jaw's tip (about 2.6 cm further along the
#: fingers) clears the table by a few millimetres.
MIN_GRASP_HEIGHT = 0.029


@dataclass
class Waypoint:
    seconds: float
    position: np.ndarray  # grasp point, world
    gripper: float  # radians
    align: bool  # whether the jaws are turned to the object yet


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
    sets it down."""

    def __init__(self, model: mujoco.MjModel, object_body: str, place: bool):
        self.model = model
        self.body = model.body(object_body).id
        geom = int(np.flatnonzero(model.geom_bodyid == self.body)[0])
        self.half_height = float(model.geom_size[geom][2] if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX else model.geom_size[geom][0])
        self.place = place
        self.ik = Ik(model)
        self.plan: list[Waypoint] = []
        self.jaw_rotation = None

    def reset(self, data: mujoco.MjData, episode: Episode):
        self.ik.reset(data.qpos)
        self.jaw_rotation = None
        obj = data.xpos[self.body].copy()
        start = data.site_xpos[self.model.site(so101.TIP_SITE).id] + self.ik.tip_rotation() @ np.asarray(so101.GRASP_OFFSET)
        grasp_z = max(obj[2], MIN_GRASP_HEIGHT)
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
            plan += [
                Waypoint(1.8, t + [0, 0, LIFT], c, True),
                Waypoint(1.0, np.array([t[0], t[1], grasp_z + 0.005]), c, True),
                Waypoint(0.6, np.array([t[0], t[1], grasp_z + 0.005]), o, True),
                Waypoint(0.8, t + [0, 0, HOVER], o, True),
            ]
        plan.append(Waypoint(0.6, plan[-1].position, plan[-1].gripper, True))
        self.plan = plan
        self.object_yaw = episode.object_yaw

    @property
    def duration(self) -> float:
        return sum(w.seconds for w in self.plan)

    def _jaws(self) -> np.ndarray:
        """The jaw direction: of the object's two face axes, the one closer to square with the lean (a jaw
        axis along the lean would tilt the jaws and land the fixed one on top of the object), signed to the
        roll the arm arrived with so the wrist turns as little as possible."""
        current = self.ik.tip_rotation()[:, 2][:2]
        out = self.outward / (np.linalg.norm(self.outward) + 1e-12)
        axes = [np.array([np.cos(a), np.sin(a)]) for a in (self.object_yaw, self.object_yaw + np.pi / 2)]
        axis = min(axes, key=lambda d: abs(d @ out))
        return axis if axis @ current >= 0 else -axis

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
            rotation, free = down_rotation(self.jaw_axis, outward), False
        tip = tip_for(position, rotation)
        arm = self.ik.solve(tip, rotation, free_roll=free, dt=dt)
        return np.append(arm, gripper)
