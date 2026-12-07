"""``s2t-worker``: the worker's command line. Each image written is reported on stdout as one JSON object
per line, which is how the studio finds them; logs go to stderr."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["calibrate"]:
        # Calibration has its own steps (board, capture, solve) and parser.
        from .calibrate import main as calibrate

        return calibrate(argv[1:])
    parser = argparse.ArgumentParser(prog="s2t-worker")
    sub = parser.add_subparsers(dest="command", required=True)
    render = sub.add_parser("render", help="render policy views of a bundle's cameras")
    render.add_argument("--bundle", required=True, type=Path, help="bundle.json written by the studio")
    render.add_argument("--camera", action="append", default=[], help="camera name (repeatable; default all)")
    render.add_argument("--out-dir", required=True, type=Path)
    render.add_argument("--depth", action="store_true", help="also write <camera>.depth.npy (metres)")
    render.add_argument("--device", default="cuda")
    gen = sub.add_parser("generate", help="record scripted-expert demonstrations as a LeRobot dataset")
    gen.add_argument("--bundle", required=True, type=Path, help="bundle.json written by the studio")
    gen.add_argument("--task", required=True, type=Path, help="task spec (.toml)")
    gen.add_argument("--out", required=True, type=Path, help="dataset folder to create (must not exist)")
    gen.add_argument("--episodes", type=int, default=50, help="successful episodes to keep")
    gen.add_argument("--repo-id", default=None, help="dataset id (default local/<task name>)")
    gen.add_argument("--seed", type=int, default=0, help="seed of the first attempt; attempt i uses seed + i")
    gen.add_argument("--device", default="cuda")
    gen.add_argument("--workers", type=int, default=None, help="CPU processes screening episodes (default: all cores but two)")
    gen.add_argument("--live", type=Path, default=None, help="stream the episodes as they run (models go in this folder)")
    gen.add_argument("--vda", action="store_true", help="also record object tokens for training a vda policy")
    tr = sub.add_parser("train", help="train a policy on a dataset with LeRobot, locally")
    tr.add_argument("--dataset", required=True, type=Path, help="a dataset folder written by generate")
    tr.add_argument("--out", required=True, type=Path, help="run folder to create (must not exist)")
    tr.add_argument("--policy", default="smolvla", choices=["smolvla", "act", "pi05", "vda"])
    tr.add_argument("--steps", type=int, default=20_000)
    tr.add_argument("--batch-size", type=int, default=None, help="default: what fits 12 GB")
    tr.add_argument("--device", default="cuda")
    tr.add_argument("--init", type=Path, default=None, help="a trained pretrained_model folder to fine-tune from")
    ev = sub.add_parser("eval", help="run a trained policy in randomised episodes and report its success rate")
    ev.add_argument("--bundle", required=True, type=Path, help="bundle.json written by the studio")
    ev.add_argument("--task", required=True, type=Path, help="task spec (.toml)")
    ev.add_argument("--policy", required=True, type=Path, help="a pretrained_model folder written by train")
    ev.add_argument("--episodes", type=int, default=20)
    ev.add_argument("--seed", type=int, default=None, help="seed of the first episode (default: away from training's)")
    ev.add_argument("--videos", type=Path, default=None, help="write each episode's camera views here")
    ev.add_argument("--device", default="cuda")
    ev.add_argument("--demos", type=Path, default=None, help="in-context vda: a dataset generated with --vda whose episodes are the demonstrations")
    ev.add_argument("--demo-count", type=int, default=1, help="in-context vda: how many demonstrations to show (1 or 2)")
    sub.add_parser("calibrate", help="calibrate the real cameras from a printed ChArUco board: board, capture, solve", add_help=False)
    sub.add_parser("devices", help="list robot, teleoperator and camera types, serial ports and cameras (JSON)")
    rec = sub.add_parser("record", help="teleoperate real hardware and record episodes, driven by stdin commands")
    rec.add_argument("--rig", required=True, type=Path, help="rig.json written by the studio")
    rec.add_argument("--dataset", required=True, type=Path, help="dataset folder (created, or appended to)")
    rec.add_argument("--previews", type=Path, default=None, help="folder for live camera previews")
    run = sub.add_parser("run", help="run an in-context vda policy on the real arm (started and watched by a person)")
    run.add_argument("--rig", required=True, type=Path, help="rig.json, or the studio's ~/.sim2tudio/record.json")
    run.add_argument("--bundle", default=None, type=Path, help="bundle.json of the scene (not needed for DA3 policies)")
    run.add_argument("--policy", required=True, type=Path, help="an in-context vda pretrained_model folder")
    run.add_argument("--demos", required=True, type=Path, help="a LeRobot dataset whose episodes are the demonstrations")
    run.add_argument("--demo-episode", type=int, action="append", default=None, help="demonstration episode (give it once or twice; default 0)")
    run.add_argument("--dry", action="store_true", help="never touch torque: read the joints and cameras and print the plans")
    run.add_argument("--seconds", type=float, default=60.0)
    run.add_argument("--previews", type=Path, default=None, help="save the camera images with the tokens drawn here")
    run.add_argument("--device", default="cuda")
    run.add_argument("--calibration", type=Path, default=None, help="calibration.json from `s2t-worker calibrate`: undistorts the real frames")
    tel = sub.add_parser("teleop", help="drive the simulation from the studio and record the episodes, driven by stdin commands")
    tel.add_argument("--bundle", required=True, type=Path, help="bundle.json written by the studio")
    tel.add_argument("--task", required=True, type=Path, help="task spec (.toml)")
    tel.add_argument("--out", required=True, type=Path, help="dataset folder to create (must not exist)")
    tel.add_argument("--live", required=True, type=Path, help="folder for the models the live lines name")
    tel.add_argument("--previews", type=Path, default=None, help="folder for the wrist camera preview")
    tel.add_argument("--seed", type=int, default=0, help="seed of the first episode")
    tel.add_argument("--repo-id", default=None, help="dataset id (default local/<task name>)")
    tel.add_argument("--device", default="cuda")
    obj = sub.add_parser("objects", help="build the object library (assets/objects): fetch, survey, trial")
    osub = obj.add_subparsers(dest="action", required=True)
    osub.add_parser("fetch", help="download Google Scanned Objects (MuJoCo form, pinned) into assets/objects/gso")
    sv = osub.add_parser("survey", help="measure every fetched model: rest pose, size, mass, container interior")
    sv.add_argument("--out", required=True, type=Path, help="JSON lines to write (resumable)")
    sv.add_argument("--thumbs", type=Path, default=None, help="also render a thumbnail per model here")
    tl = osub.add_parser("trials", help="try the expert on every catalogued item: pick, carry, set down, let go")
    tl.add_argument("--bundle", required=True, type=Path, help="bundle.json of the scene to try them in")
    tl.add_argument("--out", required=True, type=Path, help="JSON lines of grasp_rate per id (resumable)")
    tl.add_argument("--trials", type=int, default=4)
    tl.add_argument("--workers", type=int, default=None, help="CPU processes (default: all cores but two)")
    args = parser.parse_args(argv)

    if args.command == "render":
        return _render(args)
    if args.command == "devices":
        from .record import devices

        print(json.dumps(devices()), flush=True)
        return 0
    if args.command == "record":
        from .record import Rig, record

        return record(Rig.load(args.rig), args.dataset, args.previews)
    if args.command == "run":
        from . import bundle as bundle_mod
        from .record import Rig
        from .vda.real import run as run_real

        b = bundle_mod.load(args.bundle) if args.bundle is not None else None
        return run_real(Rig.load(args.rig), b, args.policy, args.demos, args.demo_episode or [0], args.dry, args.seconds, args.previews, args.device, args.calibration)
    if args.command == "generate":
        return _generate(args)
    if args.command == "teleop":
        from . import bundle as bundle_mod
        from . import tasks
        from .teleop import teleop

        if args.out.exists():
            print(f"s2t-worker: {args.out} already exists; pick a new folder", file=sys.stderr)
            return 1
        teleop(bundle_mod.load(args.bundle), tasks.load(args.task), args.out, args.live, args.previews, args.seed, args.repo_id, args.device)
        return 0
    if args.command == "eval":
        from . import bundle as bundle_mod
        from . import tasks
        from .evaluate import EVAL_SEED, LeRobotPolicy, evaluate
        from .generate import Generator

        task = tasks.load(args.task)
        gen = Generator(bundle_mod.load(args.bundle), task, device=args.device)
        from .vda.policy import VdaPolicy, is_vda

        from .vda.icl import CONFIG_FILE, DemoPolicy, demo_from_frames, demos_from_dataset, is_icl

        if is_icl(args.policy):
            if args.demos is None:
                print("s2t-worker: an in-context vda policy needs --demos", file=sys.stderr)
                return 1
            about_icl = json.loads((Path(args.policy) / CONFIG_FILE).read_text())
            m_cfg = about_icl.get("model", {})
            local = bool(m_cfg.get("local_positions", False))
            if m_cfg.get("perception") == "da3" or local:
                from .vda.da3 import DA3Perception
                from .vda.kinematics import Kinematics
                from .vda.real import demo_from_lerobot

                perc = DA3Perception(device=args.device)
                kin = Kinematics(gen.renderer.sim.model)
                demos = [demo_from_frames(demo_from_lerobot(args.demos, ep, None, perc, kin=kin, local=local), local=local) for ep in range(args.demo_count)]
                policy = DemoPolicy(args.policy, gen.renderer, demos, device=args.device, fps=task.fps, perception=perc)
            else:
                demos = demos_from_dataset(args.demos, args.demo_count)
                policy = DemoPolicy(args.policy, gen.renderer, demos, device=args.device, fps=task.fps)
        elif is_vda(args.policy):
            policy = VdaPolicy(args.policy, gen.renderer, device=args.device, fps=task.fps)
        else:
            policy = LeRobotPolicy(args.policy, device=args.device)
        about = {"policy": str(Path(args.policy).resolve()), "task": str(Path(args.task).resolve())}
        evaluate(gen, policy, args.episodes, EVAL_SEED if args.seed is None else args.seed, args.videos, about)
        return 0
    if args.command == "objects":
        return _objects(args)
    if args.command == "train":
        from .train import TrainSpec, train

        spec = TrainSpec(args.dataset, args.out, args.policy, args.steps, args.batch_size, device=args.device, init=args.init)
        if args.policy == "vda":
            from .vda.train import train as train_vda

            return train_vda(spec) if args.batch_size is None else train_vda(spec, batch_size=args.batch_size)
        return train(spec)
    return 2


def _objects(args) -> int:
    from .objects import fetch, survey

    if args.action == "fetch":
        fetch.fetch()
        return 0
    if args.action == "survey":
        rows = survey.survey_all(fetch.models_dir(), args.out, args.thumbs)
        print(json.dumps({"surveyed": len(rows)}), flush=True)
        return 0
    if args.action == "trials":
        from . import bundle as bundle_mod
        from .objects import catalog, grasps

        items = catalog.load().select(["item"])
        grasps.trial_all(bundle_mod.load(args.bundle), items, args.out, args.trials, args.workers)
        print(json.dumps({"tried": len(items)}), flush=True)
        return 0
    return 2


def _generate(args) -> int:
    from . import bundle as bundle_mod
    from . import tasks
    from .generate import generate

    if args.out.exists():
        print(f"s2t-worker: {args.out} already exists; pick a new folder", file=sys.stderr)
        return 1
    task = tasks.load(args.task)
    kept = generate(
        bundle_mod.load(args.bundle),
        task,
        args.out,
        args.episodes,
        repo_id=args.repo_id or f"local/{task.name}",
        seed=args.seed,
        device=args.device,
        processes=args.workers,
        live=args.live,
        vda=args.vda,
    )
    print(json.dumps({"dataset": str(args.out.resolve()), "episodes": kept}), flush=True)
    return 0 if kept == args.episodes else 1


def _render(args) -> int:
    import numpy as np
    from PIL import Image

    from . import bundle as bundle_mod
    from .render import PolicyRenderer

    b = bundle_mod.load(args.bundle)
    cameras = [c for c in b.cameras if not args.camera or c.name in args.camera]
    missing = set(args.camera) - {c.name for c in cameras}
    if missing:
        print(f"s2t-worker: no camera called {', '.join(sorted(missing))}", file=sys.stderr)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    renderer = PolicyRenderer(b, device=args.device)
    try:
        for cam in cameras:
            rgb, depth = renderer.render(cam)
            image = args.out_dir / f"{cam.name}.png"
            Image.fromarray(rgb).save(image)
            record = {"camera": cam.name, "image": str(image.resolve())}
            if args.depth:
                depth_path = args.out_dir / f"{cam.name}.depth.npy"
                np.save(depth_path, depth)
                record["depth"] = str(depth_path.resolve())
            print(json.dumps(record), flush=True)
    finally:
        renderer.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
