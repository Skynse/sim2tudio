"""Running in-context vda on the real SO-101: demonstrations built from a real LeRobot recording, and a control
loop that reads the arm and cameras, keeps the MuJoCo twin at the arm's joints (perception needs it for the
splat background, the arm mask and the wrist camera's pose) and sends the policy's joint targets.

The person starts it and stays at the arm. ``--dry`` never touches torque: it only connects the motor bus to read
the joints and the cameras, so the arm can be moved by hand while the plans are printed and the tokens drawn.
A live run checks every target before sending it and stops, holding the arm, when:
- a target would put the jaws below the desk or out of reach;
- the joint reads freeze (the USB link drops reads for seconds at a time);
- the time is up, or the person presses Ctrl-C."""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from .. import so101

#: The lowest the jaws' grasp point may go, metres above the desk (a levelled desk is z = 0).
FLOOR_Z = -0.01
#: The farthest the grasp point may be from the base, metres (the SO-101 reaches about 0.4 m).
MAX_REACH = 0.42
#: Joint reads unchanged for this many frames, while the arm is told to be elsewhere, mean the link has frozen.
FROZEN_FRAMES = 20
#: How far (degrees, gripper percent) a target must be from the reading for unchanged reads to count as frozen.
FROZEN_GAP = 3.0
#: LeRobot's own per-step clamp on each joint (degrees, gripper percent), applied in the driver relative to the
#: joint's present position. The SO-101's servos (as LeRobot tunes them) push only in proportion to their error, and
#: 2 degrees of error can't lift the forearm: a 2-degree clamp left the elbow sagging short of every target for
#: good. Ten lets them pull; motion stays slow because targets come in small steps.
MAX_STEP = 10.0
#: How far (degrees) each arm-joint command may move from the previous one: the speed limit, about 45
#: degrees a second at 30 fps. Unlike the driver's clamp it is relative to the last command, so a sagging joint
#: still gets pulled.
RATE = 1.5


def rate_limit(previous: np.ndarray | None, target: np.ndarray, rate: float = RATE) -> np.ndarray:
    """``target`` moved at most ``rate`` per arm joint from ``previous`` (the last command sent). The jaw goes
    straight to its target: the pseudo-task programs open it in about 0.6 s, and capping it kept it shut."""
    if previous is None:
        return target
    out = previous + np.clip(target - previous, -rate, rate)
    out[-1] = target[-1]
    return out


#: Fine cells left out around the arm on real frames (``PerceptionConfig.arm_margin``): the twin's jaws drawn
#: from the wrist camera miss the real ones' edges by up to ~35 px.
REAL_ARM_MARGIN = 7


def sync_twin(renderer, q: np.ndarray) -> None:
    """Puts the MuJoCo twin at the joints ``q`` (MuJoCo radians), with the scene's own objects out of view."""
    from .scene import hide_objects

    m, d = renderer.sim.model, renderer.sim.data
    for name, v in zip(so101.JOINTS, q):
        d.qpos[m.joint(name).qposadr[0]] = v
    hide_objects(m, d)


def grasp_point(kin, q: np.ndarray) -> np.ndarray:
    """Where the jaws close, in the world, at joints ``q``."""
    p, r = kin.tip(q)
    return p + r @ np.asarray(so101.GRASP_OFFSET)


def unsafe(kin, q: np.ndarray) -> str | None:
    """Why the joint target ``q`` mustn't be sent, or None when it is fine."""
    g = grasp_point(kin, q)
    if g[2] < FLOOR_Z:
        return f"the jaws would go {abs(g[2]) * 1000:.0f} mm below the desk"
    if np.linalg.norm(g[:2]) > MAX_REACH:
        return f"the jaws would reach {np.linalg.norm(g[:2]):.2f} m from the base"
    return None


@dataclass
class FrozenReads:
    """Notices joint reads that stop changing while the arm is told to be somewhere else."""

    frames: int = FROZEN_FRAMES
    gap: float = FROZEN_GAP
    last: np.ndarray | None = None
    same: int = 0

    def __call__(self, reading: np.ndarray, target: np.ndarray | None) -> bool:
        if self.last is not None and np.array_equal(reading, self.last):
            self.same += 1
        else:
            self.same = 0
        self.last = reading.copy()
        moving = target is not None and np.max(np.abs(target - reading)) > self.gap
        return moving and self.same >= self.frames


def demo_from_lerobot(root: Path, episode: int, renderer, perception, stride: int | None = None, fix=None, kin=None, names: list[str] | None = None, local: bool = False) -> dict[str, np.ndarray]:
    """One recorded episode of a LeRobot dataset (real or sim) as a demonstration's per-frame arrays, seen through
    the same perception as the live policy, every ``stride`` frames (pseudo-tasks' rate by default). When
    ``renderer`` is None (or ``perception`` has ``observe``), skips twin syncing and splat/arm rendering."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from .data import state_vector
    from .kinematics import Kinematics, jaw_fraction
    from .pseudo import STRIDE
    from .scene import camera_views

    ds = LeRobotDataset("local/demo", root=root)
    a = int(ds.meta.episodes[episode]["dataset_from_index"])
    b = int(ds.meta.episodes[episode]["dataset_to_index"])
    kin = kin or Kinematics(renderer.sim.model)
    if names is None:
        names = [c.name for c in renderer.bundle.cameras] if renderer is not None else sorted(k.removeprefix("observation.images.") for k in ds.meta.features if k.startswith("observation.images."))
    use_raw = renderer is None or hasattr(perception, "observe")
    ordered = sorted(names, key=lambda n: (0 if n == "wrist" else 1, n))
    out: dict[str, list] = {k: [] for k in ("position", "feature", "score", "valid", "context", "gripper_pos", "gripper_rot", "state")}
    for i in range(a, b, stride or STRIDE):
        f = ds[i]
        q = so101.from_lerobot(f["observation.state"].numpy())
        images = {n: (f[f"observation.images.{n}"].permute(1, 2, 0).numpy() * 255).astype(np.uint8) for n in names}
        if fix is not None:
            images = {n: fix(n, img) for n, img in images.items()}
        if use_raw:
            cam_pose = None if local else kin.wrist_camera_pose(q)
            frame = perception.observe([images[n] for n in ordered], cam_pose=cam_pose)
        else:
            sync_twin(renderer, q)
            frame = perception(camera_views(renderer, images))
        p, r = kin.tip(q)
        out["position"].append(frame.tokens.position)
        out["feature"].append(frame.tokens.feature)
        out["score"].append(frame.tokens.score)
        out["valid"].append(frame.tokens.valid)
        out["context"].append(frame.context)
        out["gripper_pos"].append(p)
        out["gripper_rot"].append(r)
        out["state"].append(state_vector(r, p[2], jaw_fraction(q[5])))
    return {k: np.stack(v) for k, v in out.items()}


def draw_tokens(views, tokens, folder: Path, step: int) -> None:
    """Saves each camera's image with the policy's tokens drawn on it (brighter = more object-like)."""
    import cv2

    from ..cameras import project

    tiles = []
    for v in views:
        img = np.ascontiguousarray(v.rgb[..., ::-1])
        for pos, score, ok in zip(tokens.position, tokens.score, tokens.valid):
            if not ok:
                continue
            uv, z = project(v.view, v.k, pos)
            if z > 0:
                cv2.circle(img, (int(uv[0]), int(uv[1])), 4, (0, int(80 + 175 * float(score)), 0), -1)
        tiles.append(img)
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / f"tokens_{step:05d}.jpg"), np.concatenate(tiles, 1))


def undistorter(calibration: Path | None):
    """A function mapping each camera's real frames onto the twin's ideal camera (``calibrate.undistort``), from
    ``calibration.json``; frames of cameras it doesn't cover pass through."""
    if calibration is None:
        return lambda name, img: img
    from ..calibrate import lens_from_json, undistort

    lenses = {n: lens_from_json(c["lens"]) for n, c in json.loads(Path(calibration).read_text())["cameras"].items()}
    return lambda name, img: undistort(img, lenses[name]) if name in lenses else img


def _robot_kinematics(bundle):
    """Forward kinematics for the SO-101 arm, from ``bundle`` when given or the vendored robot MJCF."""
    import mujoco

    from .kinematics import Kinematics

    if bundle is not None:
        return Kinematics(mujoco.MjModel.from_xml_path(str(bundle.mjcf)))
    mjcf = Path(__file__).resolve().parents[4] / "assets/robots/so101/so101.xml"
    return Kinematics(mujoco.MjModel.from_xml_path(str(mjcf)))


def run(rig, bundle, policy_path: Path, demo_root: Path, demo_episodes: list[int], dry: bool, seconds: float, previews: Path | None, device: str = "cuda", calibration: Path | None = None) -> int:
    """Runs the policy on the real arm (or, with ``dry``, only watches); see the module docs for the stops.
    With ``calibration`` (from ``s2t-worker calibrate``), real frames are undistorted onto the twin's cameras.
    DA3 policies (``local_positions=True``) need neither ``bundle`` nor ``calibration``."""
    from lerobot.robots.utils import make_robot_from_config

    from ..record import robot_config
    from ..render import PolicyRenderer
    from .icl import CONFIG_FILE, DemoPolicy, demo_from_frames
    from .perception import Encoders, Perception, PerceptionConfig

    say = lambda s: print(f"s2t-worker: run: {s}", file=sys.stderr, flush=True)  # noqa: E731
    about = json.loads((Path(policy_path) / CONFIG_FILE).read_text())
    m_cfg = about.get("model", {})
    local = bool(m_cfg.get("local_positions", False))
    use_da3 = m_cfg.get("perception") == "da3" or local
    fix = undistorter(calibration)
    if use_da3:
        from .da3 import DA3Perception

        renderer, encoders = None, None
        kin = _robot_kinematics(bundle)
        perception = DA3Perception(device=device)
        cams = [c.name for c in bundle.cameras] if bundle is not None else [c.name for c in rig.cameras]
    else:
        if bundle is None:
            raise ValueError("a splat-based policy needs --bundle")
        renderer = PolicyRenderer(bundle, device=device)
        kin = None
        encoders = Encoders(device)
        perception = Perception(encoders, PerceptionConfig(arm_margin=REAL_ARM_MARGIN))
        cams = [c.name for c in bundle.cameras]
    demos = []
    for ep in demo_episodes:
        say(f"building the demonstration from episode {ep} of {demo_root}")
        demos.append(demo_from_frames(demo_from_lerobot(demo_root, ep, renderer, perception, fix=fix, kin=kin, names=cams, local=local), local=local))
    policy = DemoPolicy(policy_path, renderer, demos, device=device, fps=rig.fps, encoders=encoders, perception=perception, kin=kin)

    robot = make_robot_from_config(replace(robot_config(rig), max_relative_target=MAX_STEP))
    if dry:
        # The bus and the cameras only: connecting the robot itself would configure the motors and switch torque on.
        robot.bus.connect()
        for cam in robot.cameras.values():
            cam.connect()
        say("dry run: torque is untouched; move the arm by hand and watch the plans")
    else:
        robot.connect(calibrate=False)
    frozen = FrozenReads()
    target_deg = None
    step = 0
    start = None
    stop_reason = "time is up"
    try:
        while True:
            t0 = time.perf_counter()
            obs = robot.get_observation()
            reading = np.array([obs[f"{j}.pos"] for j in so101.JOINTS], np.float32)
            # A dry run's arm never follows its targets, so only a live run can tell frozen reads from a still arm.
            if frozen(reading, None if dry else target_deg):
                stop_reason = "the joint reads froze (check the USB cable)"
                break
            q = so101.from_lerobot(reading)
            if renderer is not None:
                sync_twin(renderer, q)
            if not dry and target_deg is None:
                robot.send_action({f"{j}.pos": float(v) for j, v in zip(so101.JOINTS, reading)})  # Hold where it is.
            for n in cams:
                obs[n] = fix(n, obs[n])
            observation = {"observation.state": reading, **{f"observation.images.{n}": obs[n] for n in cams}}
            planned = not policy.plan
            thinking = time.perf_counter()
            target = policy.act(observation)
            if planned:
                g = grasp_point(policy.kin, target)
                # How long the decision took (perception and the model): it must stay under a plan's length.
                ms = 1000 * (time.perf_counter() - thinking)
                say(f"plan at step {step} ({ms:.0f} ms): next grasp point {np.round(g, 3).tolist()}, jaw {so101.to_lerobot(target)[5]:.0f}%")
                if previews is not None and policy.last_tokens is not None and renderer is not None:
                    from .scene import camera_views

                    draw_tokens(camera_views(renderer, {n: obs[n] for n in cams}), policy.last_tokens.tokens, previews, step)
            if start is None:
                if not dry:
                    say("press ENTER to start moving; Ctrl-C stops and holds the arm")
                    input()
                    policy.reset()
                start = time.perf_counter()
                continue
            why = unsafe(policy.kin, target)
            if why is not None and not dry:
                stop_reason = why
                break
            if why is not None:
                say(f"would stop here: {why}")
            target_deg = rate_limit(target_deg if target_deg is not None else reading, so101.to_lerobot(target))
            if not dry:
                robot.send_action({f"{j}.pos": float(v) for j, v in zip(so101.JOINTS, target_deg)})
            print(json.dumps({"step": step, "reading": np.round(reading, 1).tolist(), "target": np.round(target_deg, 1).tolist()}), flush=True)
            step += 1
            if time.perf_counter() - start > seconds:
                break
            time.sleep(max(0.0, 1.0 / rig.fps - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        stop_reason = "stopped by Ctrl-C"
    say(f"stopping: {stop_reason}")
    if dry:
        robot.bus.disconnect(disable_torque=False)
        for cam in robot.cameras.values():
            cam.disconnect()
        return 0
    obs = robot.get_observation()
    robot.send_action({f"{j}.pos": obs[f"{j}.pos"] for j in so101.JOINTS})
    say("holding the arm; support it, then press ENTER to switch torque off")
    try:
        input()
    finally:
        robot.disconnect()
    return 0
