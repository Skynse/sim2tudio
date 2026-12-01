"""``s2t-worker``: the worker's command line. Each image written is reported on stdout as one JSON object
per line, which is how the studio finds them; logs go to stderr."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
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
    args = parser.parse_args(argv)

    if args.command == "render":
        return _render(args)
    if args.command == "generate":
        return _generate(args)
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
