"""Camera calibration for the real arm from a printed ChArUco board (a chessboard with ArUco markers in its
white squares), so the MuJoCo twin's cameras match the real ones.

One placement of the board, taped flat on the desk where both cameras see it, calibrates everything:
- The wrist camera's lens (focal length and distortion) comes from its many views of the board as the arm moves.
- Its mount on the gripper comes from hand-eye calibration: the gripper's pose (forward kinematics of the joint
  reads) and the board's pose in the image, over many arm poses, fix both the camera on the gripper and the board
  on the desk (``cv2.calibrateRobotWorldHandEye``).
- The front camera's pose is then the board's known pose seen from it. Its lens needs views at several angles, so
  it gets a short separate capture with the board held up to it.

The steps: ``calibrate board`` writes the board to print; ``calibrate capture`` reads the arm (bus and cameras only;
torque is never touched, so the arm is moved by hand) and saves a shot per key press; ``calibrate solve`` fits and
writes ``calibration.json`` and, with ``--bundle``, the cameras into a bundle's MJCF (the old file kept beside it).

Real frames are distorted and their principal point is off centre; the twin's cameras are ideal centred pinholes.
``undistort`` maps a real frame onto the twin's camera exactly, so perception sees the same geometry in both."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

#: The board: squares across and down, and the ArUco dictionary. 7 x 5 squares of 35 mm fit an A4 page.
SQUARES = (7, 5)
DICTIONARY = "DICT_4X4_50"
#: A marker's side as a share of its square's.
MARKER_SHARE = 0.75
#: Fewest board points (chessboard corners and marker corners) a view needs to count.
MIN_CORNERS = 12
#: Marker corners get ids from here up (four per marker), apart from the chessboard corners' ids.
MARKER_ID_BASE = 1000
#: OpenCV cameras look down +Z with +Y down; MuJoCo's down -Z with +Y up. This flips one into the other.
CV_TO_MJ = np.diag([1.0, -1.0, -1.0])


def board(square_mm: float = 35.0):
    """The ChArUco board, with its squares ``square_mm`` wide (measure the printed one: printers scale)."""
    import cv2

    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, DICTIONARY))
    s = square_mm / 1000
    return cv2.aruco.CharucoBoard(SQUARES, s, s * MARKER_SHARE, d)


def board_image(square_mm: float = 35.0, dpi: int = 300) -> np.ndarray:
    """The board drawn at ``dpi`` with a white margin, to print at 100% scale."""
    px = int(round(square_mm / 25.4 * dpi))
    margin = px // 2
    return board(square_mm).generateImage((SQUARES[0] * px + 2 * margin, SQUARES[1] * px + 2 * margin), marginSize=margin)


@dataclass
class Detection:
    """The board corners found in one image: their ids, pixel positions (N, 2) and board-frame points (N, 3)."""

    ids: np.ndarray
    pixels: np.ndarray
    points: np.ndarray


def detect(b, image: np.ndarray) -> Detection | None:
    """The board's known points in ``image`` (RGB or grey): its chessboard corners, and each whole marker's own
    four corners. Close up only a few markers are whole (the jaws hide the board's middle), and a chessboard corner
    needs two whole neighbours, so the marker corners carry close views. None when too few points are seen."""
    import cv2

    grey = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, marker_corners, marker_ids = cv2.aruco.CharucoDetector(b, cv2.aruco.CharucoParameters(), params).detectBoard(grey)
    all_ids, pixels, points = [], [], []
    if ids is not None and len(ids):
        pts, px = b.matchImagePoints(corners, ids)
        all_ids.append(ids.reshape(-1))
        pixels.append(px.reshape(-1, 2))
        points.append(pts.reshape(-1, 3))
    if marker_ids is not None and len(marker_ids):
        board_ids = list(b.getIds().reshape(-1))
        objects = b.getObjPoints()
        for c, i in zip(marker_corners, marker_ids.reshape(-1)):
            if i not in board_ids:
                continue
            all_ids.append(MARKER_ID_BASE + 4 * int(i) + np.arange(4))
            pixels.append(c.reshape(4, 2))
            points.append(np.asarray(objects[board_ids.index(i)]).reshape(4, 3))
    if not all_ids or sum(len(i) for i in all_ids) < MIN_CORNERS:
        return None
    return Detection(np.concatenate(all_ids), np.concatenate(pixels).astype(np.float32), np.concatenate(points).astype(np.float32))


@dataclass
class Lens:
    """A camera's intrinsics: the 3x3 matrix, distortion coefficients, image size and fit error (pixels)."""

    k: np.ndarray
    dist: np.ndarray
    size: tuple[int, int]
    rms: float

    @property
    def fovy_deg(self) -> float:
        """The vertical field of view of the ideal camera ``undistort`` maps onto."""
        return float(np.degrees(2 * np.arctan(self.size[1] / 2 / self.k[1, 1])))

    def ideal(self) -> np.ndarray:
        """The twin's camera: square pixels, centred, with this lens's vertical focal length."""
        w, h = self.size
        f = self.k[1, 1]
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])


def fit_lens(detections: list[Detection], size: tuple[int, int]) -> Lens:
    """Fits intrinsics and distortion to views of the board from different angles."""
    import cv2

    if len(detections) < 4:
        raise ValueError(f"need views of the board from at least 4 angles, got {len(detections)}")
    # Webcam lenses need two radial terms; a third mostly fits noise and trades off against the focal length.
    rms, k, dist, _, _ = cv2.calibrateCamera([d.points for d in detections], [d.pixels for d in detections], size, None, None, flags=cv2.CALIB_FIX_K3)
    return Lens(k, dist.reshape(-1), size, float(rms))


def board_in_camera(d: Detection, lens: Lens) -> np.ndarray:
    """The board's pose in the camera's OpenCV frame (4x4: board points to camera points)."""
    import cv2

    ok, rvec, tvec = cv2.solvePnP(d.points, d.pixels, lens.k, lens.dist)
    if not ok:
        raise ValueError("the board's pose could not be solved")
    return pose(cv2.Rodrigues(rvec)[0], tvec.reshape(3))


def pose(r: np.ndarray, t: np.ndarray) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = r, t
    return m


def invert(m: np.ndarray) -> np.ndarray:
    return pose(m[:3, :3].T, -m[:3, :3].T @ m[:3, 3])


def hand_eye(gripper_in_base: list[np.ndarray], board_in_cam: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The camera's pose on the gripper (OpenCV camera frame in the gripper's) and the board's pose in the base,
    from the gripper's pose and the board seen by the camera, over several arm poses."""
    import cv2

    if len(gripper_in_base) < 3:
        raise ValueError(f"need at least 3 arm poses, got {len(gripper_in_base)}")
    base_to_gripper = [invert(g) for g in gripper_in_base]
    r_bw, t_bw, r_gc, t_gc = cv2.calibrateRobotWorldHandEye(
        [m[:3, :3] for m in board_in_cam], [m[:3, 3:4] for m in board_in_cam], [m[:3, :3] for m in base_to_gripper], [m[:3, 3:4] for m in base_to_gripper]
    )
    # The outputs map base points into the board's frame and gripper points into the camera's.
    return invert(pose(r_gc, t_gc.reshape(3))), invert(pose(r_bw, t_bw.reshape(3)))


#: A shot whose board corners land further than this (pixels) from where the fit puts them is dropped. A shot
#: can disagree when the arm moved between the joint read and the frame, or a joint read sat at the end of its
#: range. Good shots still differ by the joint reads' own accuracy: about a degree on the SO-101, which is 10 to
#: 20 px at the board from half a metre.
OUTLIER_PX = 25.0
#: Shots in each random subset tried, and how many subsets (RANSAC).
SUBSET = 5
TRIES = 300


def robust_hand_eye(gripper_in_base: list[np.ndarray], board_in_cam: list[np.ndarray], error, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``hand_eye`` that ignores shots disagreeing with the rest (RANSAC): fits random small subsets, keeps the
    fit the most shots agree with (``error(i, cam_on_gripper, board_in_base)`` within ``OUTLIER_PX``), and refits
    on those. Returns the mount, the board and which shots were kept."""
    n = len(gripper_in_base)
    rng = np.random.default_rng(seed)

    def fit(keep):
        x, b = hand_eye([g for g, k in zip(gripper_in_base, keep) if k], [c for c, k in zip(board_in_cam, keep) if k])
        return x, b, np.array([error(i, x, b) for i in range(n)])

    best = None
    for _ in range(TRIES if n > SUBSET else 1):
        keep = np.zeros(n, bool)
        keep[rng.choice(n, min(SUBSET, n), replace=False)] = True
        try:
            _, _, errs = fit(keep)
        except Exception:  # noqa: BLE001 - a degenerate subset (poses too alike) just doesn't count
            continue
        inliers = errs <= OUTLIER_PX
        score = (inliers.sum(), -errs[inliers].sum())
        if best is None or score > best[0]:
            best = (score, inliers)
    keep = best[1] if best is not None and best[1].sum() >= SUBSET else np.ones(n, bool)
    # Refit on the agreeing shots, then take in any the better fit now explains.
    for _ in range(3):
        x, b, errs = fit(keep)
        grown = errs <= OUTLIER_PX
        if grown.sum() < SUBSET or (grown == keep).all():
            break
        keep = grown
    return x, b, keep


def mujoco_camera(cv_pose: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """An OpenCV camera's pose (4x4, in some parent frame) as a MuJoCo camera's ``pos`` and ``quat`` (w, x, y, z)."""
    from scipy.spatial.transform import Rotation

    x, y, z, w = Rotation.from_matrix(cv_pose[:3, :3] @ CV_TO_MJ).as_quat()
    return cv_pose[:3, 3].copy(), np.array([w, x, y, z])


def gripper_pose(model, data, q: np.ndarray, body: str = "gripper") -> np.ndarray:
    """The gripper body's pose in the base frame at MuJoCo joints ``q`` (in ``so101.JOINTS`` order)."""
    import mujoco

    from . import so101

    for name, v in zip(so101.JOINTS, q):
        data.qpos[model.joint(name).qposadr[0]] = v
    mujoco.mj_kinematics(model, data)
    b = model.body(body).id
    return pose(data.xmat[b].reshape(3, 3).copy(), data.xpos[b].copy())


def undistort(image: np.ndarray, lens: Lens) -> np.ndarray:
    """``image`` mapped onto the twin's ideal camera (``Lens.ideal``): no distortion, centred, square pixels."""
    import cv2

    maps = cv2.initUndistortRectifyMap(lens.k, lens.dist, None, lens.ideal(), lens.size, cv2.CV_32FC1)
    return cv2.remap(image, *maps, cv2.INTER_LINEAR)


def reprojection_px(d: Detection, lens: Lens, board_in_cam: np.ndarray) -> float:
    """Mean distance (pixels) between the board corners seen and where ``board_in_cam`` puts them."""
    import cv2

    rvec = cv2.Rodrigues(board_in_cam[:3, :3])[0]
    proj, _ = cv2.projectPoints(d.points, rvec, board_in_cam[:3, 3], lens.k, lens.dist)
    return float(np.linalg.norm(proj.reshape(-1, 2) - d.pixels, axis=1).mean())


# --- Shots on disk: <dir>/shot_NNN/{wrist.png, front.png, joints.json}. -------------------------------------


def save_shot(folder: Path, images: dict[str, np.ndarray], reading: np.ndarray) -> Path:
    """Saves one shot (RGB images by camera name, the joint reading in LeRobot units) as the next numbered folder."""
    import cv2

    n = len(list(folder.glob("shot_*")))
    shot = folder / f"shot_{n:03d}"
    shot.mkdir(parents=True)
    for name, img in images.items():
        cv2.imwrite(str(shot / f"{name}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    (shot / "joints.json").write_text(json.dumps({"reading": [float(v) for v in reading]}))
    return shot


def load_shots(folder: Path) -> list[tuple[dict[str, np.ndarray], np.ndarray]]:
    import cv2

    out = []
    for shot in sorted(folder.glob("shot_*")):
        images = {p.stem: cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in shot.glob("*.png")}
        out.append((images, np.array(json.loads((shot / "joints.json").read_text())["reading"])))
    return out


#: A shot is taken only once the joint reads have held within this (degrees) for ``STEADY_S`` seconds, and is
#: refused if they moved while its frames were taken: the cameras hand over frames a little older than the reads.
STEADY_DEG = 0.3
STEADY_S = 0.6
#: Camera frames read and thrown away before a shot's own, so its images are newer than the steady joints.
FLUSH_FRAMES = 4


@dataclass
class Steady:
    """Tells when the joint reads have held still for ``seconds`` (within ``degrees``)."""

    degrees: float = STEADY_DEG
    seconds: float = STEADY_S
    anchor: np.ndarray | None = None
    since: float = 0.0

    def __call__(self, reading: np.ndarray, now: float) -> bool:
        if self.anchor is None or np.max(np.abs(reading - self.anchor)) > self.degrees:
            self.anchor, self.since = reading.copy(), now
        return now - self.since >= self.seconds


def capture(rig, out: Path, say=print) -> int:
    """Shows each camera live with the board corners it finds; SPACE saves a shot once the arm has held still, Q
    ends. Connects the motor bus (to read the joints) and the cameras only, so torque is untouched and the arm is
    moved by hand."""
    import time

    import cv2
    from lerobot.robots.utils import make_robot_from_config

    from . import so101
    from .record import robot_config

    robot = make_robot_from_config(robot_config(rig))
    robot.bus.connect()
    for cam in robot.cameras.values():
        cam.connect()
    names = list(robot.cameras)
    b = board()
    out.mkdir(parents=True, exist_ok=True)
    say(f"saving shots in {out}: SPACE saves (once the arm is still), Q ends. Torque is untouched; move the arm by hand.")
    steady = Steady()
    wanted = False
    try:
        while True:
            obs = robot.get_observation()
            reading = np.array([obs[f"{j}.pos"] for j in so101.JOINTS], np.float32)
            still = steady(reading, time.monotonic())
            tiles, counts = [], []
            for n in names:
                img = np.ascontiguousarray(obs[n])
                d = detect(b, img)
                shown = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                if d is not None:
                    for u, v in d.pixels:
                        cv2.circle(shown, (int(u), int(v)), 4, (0, 255, 0), -1)
                counts.append(0 if d is None else len(d.ids))
                cv2.putText(shown, f"{n}: {counts[-1]} corners", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if d else (0, 0, 255), 2)
                tiles.append(shown)
            status = "waiting for the arm to hold still..." if wanted else ("still" if still else "moving")
            cv2.putText(tiles[0], status, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0) if still else (0, 200, 255), 2)
            cv2.imshow("sim2tudio calibrate (SPACE saves, Q ends)", np.concatenate(tiles, 1))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                wanted = True
            if wanted and still:
                wanted = False
                # Newer frames than the steady reads, then the reads again: a shot whose arm moved meanwhile is refused.
                for _ in range(FLUSH_FRAMES):
                    for cam in robot.cameras.values():
                        cam.async_read()
                    time.sleep(1 / 30)
                fresh = robot.get_observation()
                after = np.array([fresh[f"{j}.pos"] for j in so101.JOINTS], np.float32)
                if np.max(np.abs(after - reading)) > STEADY_DEG:
                    say("not saved: the arm moved while the shot was taken; hold it still and press SPACE again")
                    continue
                shot = save_shot(out, {n: fresh[n] for n in names}, after)
                counts = [0 if (d := detect(b, np.ascontiguousarray(fresh[n]))) is None else len(d.ids) for n in names]
                say(f"saved {shot.name}: " + ", ".join(f"{n} {c} corners" for n, c in zip(names, counts)) + f"; joints {np.round(after, 1).tolist()}")
    finally:
        cv2.destroyAllWindows()
        robot.bus.disconnect(disable_torque=False)
        for cam in robot.cameras.values():
            cam.disconnect()
    return 0


@dataclass
class Calibration:
    """What ``solve`` found: per camera, its lens, MuJoCo pose (``pos``, ``quat``) in its parent (the gripper body
    for the wrist, the world for the front), and the fit errors; and the board's pose on the desk."""

    cameras: dict[str, dict]
    board_in_base: np.ndarray

    def to_json(self) -> dict:
        return {"cameras": self.cameras, "board_in_base": self.board_in_base.tolist()}


def lens_json(lens: Lens) -> dict:
    return {"k": lens.k.tolist(), "dist": lens.dist.tolist(), "size": list(lens.size), "rms_px": lens.rms, "fovy_deg": lens.fovy_deg}


def lens_from_json(raw: dict) -> Lens:
    return Lens(np.array(raw["k"]), np.array(raw["dist"]), tuple(raw["size"]), float(raw["rms_px"]))


def solve(desk: list[tuple[dict[str, np.ndarray], np.ndarray]], front_views: list[dict[str, np.ndarray]], model, square_mm: float, wrist: str = "wrist", front: str = "front", say=print) -> Calibration:
    """Fits both cameras from desk shots (board fixed on the desk, the arm in many poses) and front shots (the
    board held up to the front camera at several angles)."""
    import mujoco

    from . import so101

    b = board(square_mm)
    data = mujoco.MjData(model)
    seen = [(detect(b, images[wrist]), q) for images, q in desk]
    seen = [(d, q) for d, q in seen if d is not None]
    say(f"wrist: the board is in {len(seen)} of {len(desk)} desk shots")
    size = desk[0][0][wrist].shape[1::-1]
    wrist_lens = fit_lens([d for d, _ in seen], size)
    grippers = [gripper_pose(model, data, so101.from_lerobot(q)) for _, q in seen]
    boards = [board_in_camera(d, wrist_lens) for d, _ in seen]
    # How well one board pose and one mount explain a shot: its corners' predicted pixels against the seen.
    def chain(i, x, b):
        return reprojection_px(seen[i][0], wrist_lens, invert(x) @ invert(grippers[i]) @ b)

    cam_on_gripper, board_in_base, kept = robust_hand_eye(grippers, boards, chain)
    errs = np.array([chain(i, cam_on_gripper, board_in_base) for i in range(len(seen))])
    shot_ids = [i for i, (images, q) in enumerate(desk) if detect(b, images[wrist]) is not None]
    pos, quat = mujoco_camera(cam_on_gripper)
    cameras = {wrist: {"mount": "gripper", "pos": pos.tolist(), "quat": quat.tolist(), "lens": lens_json(wrist_lens), "hand_eye_px": float(errs[kept].mean()), "shots_kept": int(kept.sum()), "shots_dropped": [shot_ids[i] for i in np.flatnonzero(~kept)]}}
    say(f"wrist: lens fit {wrist_lens.rms:.2f} px, fovy {wrist_lens.fovy_deg:.1f} deg; hand-eye fit {errs[kept].mean():.1f} px over {kept.sum()} shots")
    if (~kept).any():
        say("wrist: dropped shots that disagree with the rest (the arm moved during the shot, or a joint read was at its limit): " + ", ".join(f"{shot_ids[i]} ({errs[i]:.0f} px)" for i in np.flatnonzero(~kept)))

    front_seen = [d for d in (detect(b, v[front]) for v in front_views) if d is not None]
    if front_seen:
        front_lens = fit_lens(front_seen, front_views[0][front].shape[1::-1])
        on_desk = [d for d in (detect(b, images[front]) for images, _ in desk) if d is not None]
        if not on_desk:
            raise ValueError("the front camera never saw the board on the desk")
        cams = [board_in_base @ invert(board_in_camera(d, front_lens)) for d in on_desk]
        cam_in_base = _mean_pose(cams)
        err = [reprojection_px(d, front_lens, invert(cam_in_base) @ board_in_base) for d in on_desk]
        pos, quat = mujoco_camera(cam_in_base)
        cameras[front] = {"mount": "world", "pos": pos.tolist(), "quat": quat.tolist(), "lens": lens_json(front_lens), "pose_px": float(np.mean(err))}
        say(f"front: lens fit {front_lens.rms:.2f} px, fovy {front_lens.fovy_deg:.1f} deg; pose fit {np.mean(err):.1f} px; at {np.round(pos, 3).tolist()}")
    return Calibration(cameras, board_in_base)


def _mean_pose(poses: list[np.ndarray]) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    r = Rotation.from_matrix([p[:3, :3] for p in poses]).mean().as_matrix()
    return pose(r, np.mean([p[:3, 3] for p in poses], axis=0))


def apply_to_mjcf(path: Path, calib: Calibration) -> Path:
    """Writes the calibrated cameras (pose and field of view) into an MJCF file, keeping the old one beside it as
    ``<name>.before_calibration.xml``. Returns the kept copy."""
    import xml.etree.ElementTree as ET

    tree = ET.parse(path)
    found = {c.get("name"): c for c in tree.iter("camera")}
    for name, cam in calib.cameras.items():
        el = found.get(name)
        if el is None:
            raise ValueError(f"{path} has no camera named {name}")
        el.attrib.pop("xyaxes", None)
        el.attrib.pop("euler", None)
        el.set("pos", " ".join(f"{v:.6g}" for v in cam["pos"]))
        el.set("quat", " ".join(f"{v:.6g}" for v in cam["quat"]))
        el.set("fovy", f"{cam['lens']['fovy_deg']:.3f}")
    kept = path.with_name(path.stem + ".before_calibration.xml")
    n = 1
    while kept.exists():
        kept = path.with_name(f"{path.stem}.before_calibration_{n}.xml")
        n += 1
    kept.write_text(path.read_text())
    tree.write(path)
    return kept


def main(argv: list[str]) -> int:
    """``calibrate board|capture|solve``; see the CLI's help."""
    import argparse

    import cv2

    p = argparse.ArgumentParser(prog="s2t-worker calibrate")
    sub = p.add_subparsers(dest="step", required=True)
    bd = sub.add_parser("board", help="write the ChArUco board to print (at 100%% scale)")
    bd.add_argument("--out", type=Path, required=True, help="board.pdf (exact size; best for printing) or an image")
    bd.add_argument("--square-mm", type=float, default=35.0)
    cp = sub.add_parser("capture", help="save shots of the board from both cameras with the joint reads (torque untouched)")
    cp.add_argument("--rig", type=Path, required=True)
    cp.add_argument("--out", type=Path, required=True)
    au = sub.add_parser("auto", help="move the arm through planned poses looking at the board and save a shot at each (a person starts and watches it)")
    au.add_argument("--rig", type=Path, required=True)
    au.add_argument("--bundle", type=Path, required=True, help="the bundle whose robot model plans the poses")
    au.add_argument("--out", type=Path, required=True)
    au.add_argument("--board", type=float, nargs=2, required=True, metavar=("X", "Y"), help="the board's centre from the base, metres (x forward, y left)")
    au.add_argument("--shots", type=int, default=24)
    au.add_argument("--plan-only", action="store_true", help="plan and print the poses without connecting the arm")
    au.add_argument("--yes", action="store_true", help="the person at the arm agrees: start after a countdown, and hold at the end until <out>/release exists")
    sv = sub.add_parser("solve", help="fit the cameras and write calibration.json (and the cameras into a bundle)")
    sv.add_argument("--desk", type=Path, required=True, help="shots with the board taped on the desk, the arm in many poses")
    sv.add_argument("--front", type=Path, help="shots with the board held up to the front camera at several angles")
    sv.add_argument("--square-mm", type=float, required=True, help="the printed square's width, measured with a ruler")
    sv.add_argument("--bundle", type=Path, required=True, help="the bundle whose robot model gives the gripper's pose")
    sv.add_argument("--apply", action="store_true", help="also write the cameras into the bundle's MJCF")
    sv.add_argument("--out", type=Path, help="where to write calibration.json (default: beside the desk shots)")
    a = p.parse_args(argv)
    say = lambda s: print(f"s2t-worker: calibrate: {s}", file=sys.stderr, flush=True)  # noqa: E731
    if a.step == "board":
        img = board_image(a.square_mm)
        if a.out.suffix.lower() == ".pdf":
            from PIL import Image

            # A PDF page of the board's exact size, so printing at 100% gives the stated squares.
            Image.fromarray(img).save(a.out, resolution=300.0)
        else:
            cv2.imwrite(str(a.out), img)
        say(f"wrote {a.out}: print it at 100% scale, then measure one square with a ruler")
        return 0
    if a.step == "capture":
        from .record import Rig

        return capture(Rig.load(a.rig), a.out, say)
    import mujoco

    from . import bundle as B

    bundle = B.load(str(a.bundle))
    if a.step == "auto":
        from .calibrate_auto import auto_capture
        from .record import Rig

        rig = None if a.plan_only else Rig.load(a.rig)
        return auto_capture(rig, bundle, a.out, tuple(a.board), a.shots, a.plan_only, say, yes=a.yes)
    model = mujoco.MjModel.from_xml_path(str(bundle.mjcf))
    front_views = [images for images, _ in load_shots(a.front)] if a.front else []
    calib = solve(load_shots(a.desk), front_views, model, a.square_mm, say=say)
    out = a.out or a.desk.parent / "calibration.json"
    out.write_text(json.dumps(calib.to_json(), indent=2))
    say(f"wrote {out}")
    if a.apply:
        kept = apply_to_mjcf(bundle.mjcf, calib)
        say(f"wrote the cameras into {bundle.mjcf} (the old file is {kept.name})")
    return 0
