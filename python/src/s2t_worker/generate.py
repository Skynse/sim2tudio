"""Demonstration generation: randomised episodes of a task, run by its scripted expert in MuJoCo, rendered
through the scene's cameras (MuJoCo composited over the splat) and written as a LeRobot dataset. Only
episodes that pass the task's success check are kept.

Shape tasks (``[shapes]`` in the spec) rebuild the object as a new random shape each episode and record its
description (``observation.environment_state``, see ``shapes``) instead of rendering cameras, unless the spec
asks for images. Cameras can be jittered per episode (``[cameras]`` in the spec).

Progress goes to stdout as JSON lines (``{"episode": 3, "success": true, ...}``) for the studio's Jobs
panel; logs go to stderr."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from . import shapes, so101
from .objects import catalog
from .objects import scene as objscene
from .objects.scene import LayoutError
from .bundle import Bundle
from .expert import PickPlaceExpert, SequenceExpert, ready_pose
from .render import PolicyRenderer
from .tasks import Episode, Task, half_turn, sample

#: Physics steps per control frame are chosen so frames are exactly 1/fps apart, near this timestep.
TARGET_TIMESTEP = 0.002
#: The smallest frame (width, height) handed to the GPU's video encoder, with a margin over NVENC's limits.
NVENC_MIN = (160, 64)
#: A placed object counts as resting below this height above its half size.
REST_TOLERANCE = 0.01
#: Shape tasks name a target point; the object must rest this close to it (metres, in the plane).
PLACE_TOLERANCE = 0.03
#: Screening processes for a rendered run, unless told otherwise (see ``generate``).
RENDERED_SCREENERS = 4
#: How long a grasp search's trial of a step lets things settle after it before checking its goal, seconds.
TRIAL_SETTLE = 0.3
#: A trial that lifts its item this high, metres, gets full credit for lifting.
TRIAL_LIFT = 0.04
#: A trial that ends its item this far from its goal, metres, gets no credit for nearness.
TRIAL_NEAR = 0.15


def yaw_of(xmat: np.ndarray) -> float:
    """The direction of a body's x axis (an object's long side) in the desk plane, radians."""
    x_axis = xmat.reshape(3, 3)[:, 0]
    return float(np.arctan2(x_axis[1], x_axis[0]))


@dataclass
class Result:
    success: bool
    frames: int
    instruction: str
    seed: int
    #: The grasp each step of a multi-object episode used (its search's choice), to replay it without searching.
    grasps: tuple = ()


class CorrectiveNoise:
    """Smooth random offsets on the arm's five body joints (an Ornstein-Uhlenbeck process, radians), drawn from
    the episode's seed so a screened episode and its recorded replay get the same."""

    def __init__(self, sigma: float, seed: int, theta: float = 0.15):
        self.sigma, self.theta = sigma, theta
        self.rng = np.random.default_rng((seed, 0x5EED))
        self.offset = np.zeros(5)

    def apply(self, action: np.ndarray) -> np.ndarray:
        if self.sigma <= 0:
            return action
        self.offset += -self.theta * self.offset + self.sigma * np.sqrt(2 * self.theta) * self.rng.normal(size=5)
        out = np.array(action, dtype=np.float64)
        out[:5] += self.offset
        return out


def features(bundle: Bundle, task: Task | None = None) -> dict:
    """The LeRobot features: joint state and action in LeRobot units, and one video per camera, or for a
    shape task the object's description instead."""
    out = {
        "observation.state": {"dtype": "float32", "shape": (6,), "names": so101.FEATURE_NAMES},
        "action": {"dtype": "float32", "shape": (6,), "names": so101.FEATURE_NAMES},
    }
    if task is not None and task.observation == "state":
        names = task.state_names
        out["observation.environment_state"] = {"dtype": "float32", "shape": (len(names),), "names": names}
        return out
    for cam in bundle.cameras:
        out[f"observation.images.{cam.name}"] = {
            "dtype": "video",
            "shape": (cam.height, cam.width, 3),
            "names": ["height", "width", "channels"],
        }
    return out


class Generator:
    """Runs episodes of one task on one scene."""

    def __init__(self, bundle: Bundle, task: Task, device: str = "cuda", render: bool = True, search: bool = True):
        self.bundle, self.task = bundle, task
        #: Whether multi-object experts search for a grasp that works before each step (``SequenceExpert``).
        self.search = search
        # Tasks seen by description (shape tasks, by default) never render.
        render = render and task.observation == "images"
        self.renderer = PolicyRenderer(bundle, device=device, options=task.render) if render else None
        if self.renderer is not None:
            self.sim = self.renderer.sim
        else:
            from .sim import Sim

            self.sim = Sim(bundle.mjcf, None)
        reshaped = task.shapes is not None or task.library is not None or task.scene is not None
        self.spec = mujoco.MjSpec.from_file(str(bundle.mjcf)) if reshaped else None
        #: Multi-object tasks replace the scene's own dynamic objects (free bodies) with their own.
        self.scene_free = ()
        if task.scene is not None:
            self.scene_free = tuple(
                b.name for b in self.spec.worldbody.bodies if any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in b.joints)
            )
            # A ground plane at the desk's surface (z = 0), unseen like the other static colliders. Fitted desk
            # boxes are thin, and an item pressed hard into one can come out of its underside and fall forever;
            # a plane is a half-space, so nothing gets through it.
            self.spec.worldbody.add_geom(name="s2t_ground", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], group=4)
        #: The object's description this episode (shape tasks only).
        self.environment_state: np.ndarray | None = None
        self.substeps = max(1, round(1.0 / (task.fps * TARGET_TIMESTEP)))
        self._bind()
        self.ready = ready_pose(self.sim.model)

    def _bind(self):
        """Looks up everything tied to the compiled model; shape tasks compile a new one every episode."""
        m, task = self.sim.model, self.task
        m.opt.timestep = 1.0 / (task.fps * self.substeps)
        self.arm_qpos = np.array([m.jnt_qposadr[m.joint(j).id] for j in so101.JOINTS])
        self.actuators = np.array([m.actuator(j).id for j in so101.JOINTS])
        self.camera_home = (m.cam_pos.copy(), m.cam_quat.copy())
        if task.scene is not None:
            # Multi-object tasks bind their objects per episode (``_reset_scene``).
            self.body = -1
            if task.robot_rgb is not None:
                self._paint_robot(task.robot_rgb)
            return
        try:
            self.body = m.body(task.object).id
        except KeyError:
            raise ValueError(f"the scene has no dynamic object called {task.object!r}") from None
        joint = m.body_jntadr[self.body]
        if joint < 0 or m.jnt_type[joint] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"{task.object!r} must be a dynamic collider (a free body) to be picked")
        self.obj_qpos = m.jnt_qposadr[joint]
        self.geoms = catalog.object_geoms(m, self.body)
        self.arm_qpos = np.array([m.jnt_qposadr[m.joint(j).id] for j in so101.JOINTS])
        self.actuators = np.array([m.actuator(j).id for j in so101.JOINTS])
        self.expert = PickPlaceExpert(m, task.object, place=task.expert in ("pick_place", "reorient"))
        # Where the cameras are in the scene, to jitter from afresh each episode.
        self.camera_home = (m.cam_pos.copy(), m.cam_quat.copy())
        if task.robot_rgb is not None:
            self._paint_robot(task.robot_rgb)

    def _reset_scene(self, episode: Episode, rng: np.random.Generator, grasps=None):
        """Builds the episode's objects into the scene, lets them settle and plans the expert's steps."""
        layout = episode.layout
        objscene.build(self.spec, layout, remove=self.scene_free)
        self.sim.model = self.spec.compile()
        self.sim.data = mujoco.MjData(self.sim.model)
        self._bind()
        m, d = self.sim.model, self.sim.data
        self._jitter_cameras(rng)
        mujoco.mj_resetData(m, d)
        q = np.append(self.ready + rng.normal(0, 0.03, 5), so101.GRIPPER_OPEN)
        d.qpos[self.arm_qpos] = q
        d.ctrl[self.actuators] = q
        mujoco.mj_forward(m, d)
        for _ in range(int(0.3 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        containers = [p for p in layout.placed if p.role == "container"]
        # Everything is carried over the tallest container's rim.
        rim = max((objscene.frame_pose(d, m, c.body)[0][2] - c.obj.size[2] / 2 + c.obj.interior["rim"] for c in containers), default=0.0)

        def step(goal):
            item = layout.find(goal.item)

            def plan(data):
                centre, yaw = objscene.frame_pose(data, m, goal.item)
                target_xy, target_yaw = objscene.goal_world(goal, m, data)
                rise, cont_rim = 0.0, 0.0
                if goal.frame is not None:
                    cont = layout.find(goal.frame)
                    cpos, _ = objscene.frame_pose(data, m, goal.frame)
                    base = cpos[2] - cont.obj.size[2] / 2
                    rise = base + cont.obj.interior["floor"] + item.obj.size[2] / 2 + 0.004 - centre[2]
                    cont_rim = base + cont.obj.interior["rim"]
                length, width, height = item.obj.size
                ep = Episode(
                    instruction=episode.instruction,
                    object_xy=centre[:2],
                    object_yaw=yaw,
                    color=None,
                    target_xy=target_xy,
                    shape=shapes.Shape("box", length, width, height, item.obj.mass_kg, item.obj.friction, (1, 1, 1, 1)),
                    target_yaw=target_yaw,
                )
                # Tall things gripped near the top swing as they're carried, so they get more room.
                return goal.item, ep, rise, rim + height / 2 + 0.015 + 0.15 * height, cont_rim

            return plan

        self.expert = SequenceExpert(m, layout.goals[0].item)

        def trial(index, plan) -> bool:
            # The step played out in a copy of the simulation, then given a moment to settle.
            copy = mujoco.MjData(m)
            mujoco.mj_copyData(copy, m, d)
            plan(copy)
            pick, dt = self.expert.pick, 1.0 / self.task.fps
            goal = layout.goals[index]
            body = m.body(goal.item).id
            z0 = top = copy.xpos[body][2]
            for i in range(int((pick.duration + TRIAL_SETTLE) * self.task.fps)):
                copy.ctrl[self.actuators] = pick.act(i * dt, dt)
                for _ in range(self.substeps):
                    mujoco.mj_step(m, copy)
                top = max(top, copy.xpos[body][2])
            # Knocking an earlier step's item off its goal doesn't count as success either.
            earlier = [self._goal_met(layout, g, copy) for g in layout.goals[:index]]
            if all(earlier) and self._goal_met(layout, goal, copy):
                return 1.0
            # Partial credit leads a refining search: lifted, then ending near the goal.
            lifted = min(max(top - z0, 0.0) / TRIAL_LIFT, 1.0)
            near = max(0.0, 1.0 - self._goal_distance(layout, goal, copy) / TRIAL_NEAR)
            return (0.5 * lifted + 0.4 * near) * (sum(earlier) + 1) / (len(earlier) + 1)

        self.expert.reset(d, [step(g) for g in layout.goals], trial=trial if self.search else None, grasps=grasps)

    def _goal_distance(self, layout, goal, d: mujoco.MjData) -> float:
        """How far ``goal``'s item is from its spot, or from its container's centre, across the desk, metres."""
        m = self.sim.model
        pos, _ = objscene.frame_pose(d, m, goal.item)
        if goal.frame is None:
            target, _ = objscene.goal_world(goal, m, d)
        else:
            target = objscene.frame_pose(d, m, goal.frame)[0][:2]
        return float(np.linalg.norm(pos[:2] - target))

    def _goal_met(self, layout, goal, d: mujoco.MjData) -> bool:
        """Whether ``goal``'s item is where it should be in ``d``, at rest."""
        m = self.sim.model
        item = layout.find(goal.item)
        pos, _ = objscene.frame_pose(d, m, goal.item)
        if np.linalg.norm(d.cvel[m.body(goal.item).id][3:]) > 0.02:
            return False
        if goal.frame is None:
            target, _ = objscene.goal_world(goal, m, d)
            return bool(np.linalg.norm(pos[:2] - target) <= objscene.GOAL_TOLERANCE)
        cont = layout.find(goal.frame)
        cpos, cyaw = objscene.frame_pose(d, m, goal.frame)
        return bool(objscene.inside(item.obj, pos, cont.obj, cpos, cyaw))

    def _scene_done(self, episode: Episode) -> bool:
        """Every goal met, with its item at rest."""
        return all(self._goal_met(episode.layout, goal, self.sim.data) for goal in episode.layout.goals)

    def _reset(self, episode: Episode, rng: np.random.Generator, grasps=None):
        if episode.layout is not None:
            self._reset_scene(episode, rng, grasps)
            return
        if episode.library_object is not None:
            catalog.apply(self.spec, self.task.object, episode.library_object)
            self.sim.model = self.spec.compile()
            self.sim.data = mujoco.MjData(self.sim.model)
            self._bind()
        elif episode.shape is not None:
            shapes.apply(self.spec, self.task.object, episode.shape)
            self.sim.model = self.spec.compile()
            self.sim.data = mujoco.MjData(self.sim.model)
            self._bind()
        m, d = self.sim.model, self.sim.data
        self._jitter_cameras(rng)
        mujoco.mj_resetData(m, d)
        q = np.append(self.ready + rng.normal(0, 0.03, 5), so101.GRIPPER_OPEN)
        d.qpos[self.arm_qpos] = q
        d.ctrl[self.actuators] = q
        # Library objects have no geom of their own to size by, so their episode says how tall they stand.
        half = episode.shape.height / 2 if episode.shape is not None else self.expert.half_height
        z = half + 0.001
        yaw = episode.object_yaw
        d.qpos[self.obj_qpos : self.obj_qpos + 7] = [*episode.object_xy, z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        if episode.color is not None and episode.library_object is None:
            m.geom_rgba[self.geoms, :3] = episode.color
        mujoco.mj_forward(m, d)
        # Let the object settle onto the table before the expert looks at it.
        for _ in range(int(0.2 / m.opt.timestep)):
            mujoco.mj_step(m, d)
        self.start_z = float(d.xpos[self.body][2])
        if episode.shape is not None and self.task.observation == "state":
            # Described where it came to rest, as a detector would see it; the long side is the body's x axis.
            yaw = yaw_of(d.xmat[self.body])
            self.environment_state = shapes.describe(episode.shape, d.xpos[self.body][:2], yaw, episode.target_xy, episode.target_yaw)
        self.expert.reset(d, episode)

    def _paint_robot(self, rgb):
        """Gives the arm's printed parts the real arm's colour: the materials of geoms on bodies other than the
        world and the task's object, except dark ones (the motors)."""
        m = self.sim.model
        for g in range(m.ngeom):
            mat = m.geom_matid[g]
            if mat < 0 or m.geom_bodyid[g] in (0, self.body) or m.body(m.geom_bodyid[g]).name.startswith("lib_"):
                continue
            if m.mat_rgba[mat][:3].mean() > 0.3:
                m.mat_rgba[mat][:3] = rgb

    def _jitter_cameras(self, rng: np.random.Generator):
        """Moves and turns world-mounted cameras (not body-mounted wrist cameras bolted to the arm) by the
        task's jitter, from where the scene puts them. Draws nothing when there's no jitter."""
        sigma_m, sigma_deg = self.task.camera_jitter
        if not (sigma_m or sigma_deg):
            return
        m = self.sim.model
        pos, quat = self.camera_home
        for i in range(m.ncam):
            if m.cam_bodyid[i] != 0:
                continue
            m.cam_pos[i] = pos[i] + rng.normal(0, sigma_m, 3)
            axis_angle = np.radians(rng.normal(0, sigma_deg, 3))
            turn = np.zeros(4)
            mujoco.mju_axisAngle2Quat(turn, axis_angle / (np.linalg.norm(axis_angle) + 1e-12), np.linalg.norm(axis_angle))
            q = np.zeros(4)
            mujoco.mju_mulQuat(q, quat[i], turn)
            m.cam_quat[i] = q

    def succeeded(self, episode: Episode) -> bool:
        if episode.layout is not None:
            return self._scene_done(episode)
        d = self.sim.data
        pos = d.xpos[self.body]
        if self.task.success == "lifted":
            return bool(pos[2] - self.start_z >= self.task.lift_height)
        resting = pos[2] <= self.expert.half_height + REST_TOLERANCE
        if self.task.success == "reoriented":
            # Lying flat again (not tipped), at its spot, with its long side within tolerance of the target.
            flat = abs(d.xmat[self.body].reshape(3, 3)[2, 0]) < 0.2
            off = abs(half_turn(yaw_of(d.xmat[self.body]) - episode.target_yaw))
            near = np.linalg.norm(pos[:2] - episode.target_xy) <= PLACE_TOLERANCE
            return bool(resting and flat and near and off <= np.radians(self.task.rotate.tolerance_deg))
        if episode.shape is not None:
            # The policy is told the exact spot, and the target region may cover the whole workspace.
            return bool(resting and np.linalg.norm(pos[:2] - episode.target_xy) <= PLACE_TOLERANCE)
        return bool(resting and episode.target.contains(pos[:2], margin=0.03))

    def run(self, seed: int, on_frame=None, grasps=None) -> Result:
        """Runs one episode. ``on_frame(frame_dict)`` gets each frame (state, action and images) as recorded.
        ``grasps`` (a screened run's ``Result.grasps``) replays a multi-object episode's grasps without searching
        for them again: the same episode, much sooner."""
        rng = np.random.default_rng(seed)
        try:
            episode = sample(self.task, rng)
        except LayoutError as e:
            # A rare draw of big objects can leave no room; that seed is a failed attempt, not the end of the run.
            print(f"s2t-worker: seed {seed}: {e}; skipped", file=sys.stderr)
            return Result(False, 0, "", seed)
        self._reset(episode, rng, grasps)
        m, d = self.sim.model, self.sim.data
        dt = 1.0 / self.task.fps
        n = int(min(self.expert.duration, self.task.max_seconds) * self.task.fps)
        noise = CorrectiveNoise(self.task.recovery_noise, seed)
        for i in range(n):
            action = self.expert.act(i * dt, dt)
            if on_frame is not None:
                frame = {
                    "observation.state": so101.to_lerobot(d.qpos[self.arm_qpos]),
                    "action": so101.to_lerobot(action),
                    "task": episode.instruction,
                }
                if self.environment_state is not None and self.task.observation == "state":
                    frame["observation.environment_state"] = self.environment_state
                for cam in self.bundle.cameras if self.renderer is not None else ():
                    rgb, _ = self.renderer.render(cam)
                    frame[f"observation.images.{cam.name}"] = rgb
                on_frame(frame)
            # The arm is pushed off the expert's path a little; the recorded action stays the expert's, which
            # leads back to it, so policies learn to correct drift (screening draws the same noise per seed).
            d.ctrl[self.actuators] = noise.apply(action)
            for _ in range(self.substeps):
                mujoco.mj_step(m, d)
        chosen = tuple(c[0] for c in getattr(self.expert, "chosen", ()))
        return Result(self.succeeded(episode), n, episode.instruction, seed, chosen)


def create_dataset(bundle: Bundle, task: Task, out: Path, repo_id: str):
    """An empty LeRobot dataset for ``task``'s episodes on ``bundle``, written to ``out``: what generation and
    teleoperated sessions record into, so their datasets are interchangeable."""
    from lerobot.configs.video import RGBEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    state = task.observation == "state"
    # Frames are encoded as they arrive (no PNGs on disk in between), on the GPU's video encoder when there is
    # one ("auto" falls back to the software AV1 encoder). LeRobot keys every 2nd frame for fast random access
    # in training, which NVENC only accepts without B-frames.
    # NVENC also refuses frames smaller than about 145 x 49, so tiny cameras use the software encoder.
    small = any(c.width < NVENC_MIN[0] or c.height < NVENC_MIN[1] for c in bundle.cameras)
    encoder = RGBEncoderConfig(vcodec="libsvtav1" if small else "auto")
    if encoder.vcodec.endswith("_nvenc"):
        encoder.extra_options["bf"] = 0
    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=task.fps,
        features=features(bundle, task),
        root=out,
        robot_type="so_follower",
        use_videos=not state,
        rgb_encoder=None if state else encoder,
        streaming_encoding=not state,
    )


def generate(
    bundle: Bundle,
    task: Task,
    out: Path,
    episodes: int,
    repo_id: str,
    seed: int = 0,
    device: str = "cuda",
    max_attempts: int | None = None,
    processes: int | None = None,
    live: Path | None = None,
    vda: bool = False,
) -> int:
    """Writes ``episodes`` successful episodes to a LeRobot dataset at ``out``. Returns how many it kept.

    Seeds are screened on ``processes`` cores (see ``parallel``; a rendered run uses ``RENDERED_SCREENERS`` by
    default); each one that succeeds is played again here, recorded and rendered, with the grasps its screening
    chose, while the others keep screening. With ``live``, the screening streams out to be
    watched (``parallel``)."""
    from .parallel import emit, screen
    from .parallel import workers as parallel_workers

    gen = Generator(bundle, task, device=device)
    dataset = create_dataset(bundle, task, out, repo_id)
    perception = None
    if vda:
        if gen.renderer is None:
            raise ValueError("vda needs the task seen by camera (observation = \"images\")")
        from .vda.perception import Encoders, Perception

        perception = Perception(Encoders(device))
    kept, attempt = 0, 0
    max_attempts = max_attempts or episodes * 3
    if processes is None and gen.renderer is not None:
        # Recording here is what limits a rendered run: a few screeners keep well ahead of it, and more would
        # only take the cores it renders and steps on.
        processes = min(RENDERED_SCREENERS, parallel_workers())
    screened = screen(bundle, task, range(seed, seed + max_attempts), processes, live)
    try:
        for result in screened:
            attempt += 1
            success = result.success
            if success:
                frames: list[dict] = []
                record = frames.append
                recorder = None
                if perception is not None:
                    from .vda.data import EpisodeRecorder, action_targets_from_frame
                    from .vda.scene import camera_views

                    recorder = EpisodeRecorder()

                    def record(frame, frames=frames, recorder=recorder):
                        # The renderer is in this frame's state while the frame is handed over.
                        tokens = None
                        if recorder.wants_tokens(len(frames)):
                            images = {c.name: frame[f"observation.images.{c.name}"] for c in bundle.cameras}
                            tokens = perception(camera_views(gen.renderer, images))
                        recorder.add(*action_targets_from_frame(frame), tokens)
                        frames.append(frame)

                again = gen.run(result.seed, on_frame=record, grasps=result.grasps or None)
                if again.success:
                    for f in frames:
                        dataset.add_frame(f)
                    dataset.save_episode()
                    if recorder is not None:
                        from .vda.data import sidecar_path
                        from .vda.kinematics import Kinematics

                        recorder.write(sidecar_path(out, kept), again.instruction, Kinematics(gen.sim.model))
                    kept += 1
                else:
                    # Shouldn't happen (episodes are deterministic); skip the seed rather than keep a failure.
                    success = False
                    print(f"s2t-worker: seed {result.seed} succeeded when screened but not when recorded; skipped", file=sys.stderr)
            emit({"episode": attempt - 1, "seed": result.seed, "success": success, "kept": kept, "target": episodes, "instruction": result.instruction})
            if kept >= episodes:
                break
    finally:
        screened.close()
        dataset.finalize()
        if gen.renderer is not None:
            gen.renderer.close()
    if kept < episodes:
        print(f"s2t-worker: only {kept} of {attempt} episodes succeeded", file=sys.stderr)
    return kept
