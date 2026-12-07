"""Local policy training: LeRobot's own trainer (``lerobot-train``) on a generated dataset, with defaults that
fit a 12 GB GPU. SmolVLA is fine-tuned from ``lerobot/smolvla_base`` (downloaded once into the Hugging Face
cache); ACT trains from scratch. Nothing is uploaded: pushing to the Hub is off, and so is run tracking (Trackio).

The trainer runs as a child process. Its periodic log lines become JSON progress lines on stdout
(``{"step": 400, "total": 20000, "loss": 0.12}``), and the finished policy is reported as
``{"policy": "<dir>"}``; everything else it prints goes to stderr. The run folder also keeps what the run
was asked to do (``s2t_train.json``) and its progress (``s2t_progress.jsonl``), so the studio can list it
and plot its loss later."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

#: Policies this wraps, and how each starts: fine-tuned from pretrained weights or built fresh.
POLICIES = {
    "smolvla": ["--policy.path=lerobot/smolvla_base"],
    "act": ["--policy.type=act"],
    # pi0.5 (3.3B parameters) is fine-tuned in bf16 with gradient checkpointing; even so it needs a large cloud
    # GPU (an 80 GB card at batch 32), not the 12 GB local one.
    "pi05": ["--policy.path=lerobot/pi05_base", "--policy.dtype=bfloat16", "--policy.gradient_checkpointing=true"],
}
#: Batch sizes that fit 12 GB with two 640x480 cameras (pi0.5's fits an 80 GB card).
BATCH_SIZE = {"smolvla": 8, "act": 8, "pi05": 32}
#: ACT on a dataset without cameras (a shape task's object descriptions): LeRobot's defaults suit small image
#: datasets and underfit hundreds of thousands of state frames from a deterministic expert, which leaves nothing
#: for the VAE to model. With these, sim success went from 0/20 to near the expert's own at 5k steps.
STATE_ACT = ["--policy.optimizer_lr=1e-4", "--policy.optimizer_lr_backbone=1e-4", "--policy.use_vae=false"]
STATE_BATCH_SIZE = 128
#: A trainer log line: "step:2K smpl:16K ep:53 epch:0.6 loss:0.123 grdn:..."; its step is rounded to
#: thousands, so the step is counted from log lines instead (one every ``log_freq`` steps).
LOG_LINE = re.compile(r"\bstep:\S+ .*?\bloss:([-+0-9.eE]+|nan)")


@dataclass(frozen=True)
class TrainSpec:
    dataset: Path
    out: Path
    policy: str = "smolvla"
    steps: int = 20_000
    batch_size: int | None = None
    log_freq: int = 50
    save_freq: int = 5_000
    device: str = "cuda"
    #: A trained policy (a ``pretrained_model`` folder) to fine-tune instead of the policy's usual start, e.g. a
    #: sim-trained policy fine-tuned on real demonstrations. The new dataset's statistics normalise it.
    init: Path | None = None


#: The camera slots smolvla_base was pretrained with. Its wrist views were mostly the second one.
SMOLVLA_CAMERAS = ("observation.images.camera1", "observation.images.camera2", "observation.images.camera3")


#: pi0.5's pretrained slots (openpi's names): one scene camera and up to two wrist cameras.
PI05_SCENE = "observation.images.base_0_rgb"
PI05_WRISTS = ("observation.images.left_wrist_0_rgb", "observation.images.right_wrist_0_rgb")


def camera_map(image_keys: list[str], policy: str) -> dict[str, str]:
    """How the dataset's cameras are renamed for ``policy``. For SmolVLA, the wrist camera takes the second
    pretrained slot and the others fill the rest in name order. For pi0.5, wrist cameras take its wrist slots
    and the one other camera its scene slot. ACT keeps the names. Evaluation must rename the same way."""
    if policy == "pi05":
        wrists = sorted(k for k in image_keys if k.endswith("wrist") or "wrist_" in k.rsplit(".", 1)[-1])
        scene = sorted(k for k in image_keys if k not in wrists)
        if len(scene) > 1 or len(wrists) > len(PI05_WRISTS):
            raise ValueError("pi0.5 takes one scene camera and up to two wrist cameras")
        return {**dict(zip(scene, [PI05_SCENE])), **dict(zip(wrists, PI05_WRISTS))}
    if policy != "smolvla":
        return {}
    if len(image_keys) > len(SMOLVLA_CAMERAS):
        raise ValueError(f"SmolVLA takes at most {len(SMOLVLA_CAMERAS)} cameras; the dataset has {len(image_keys)}")
    wrist = [k for k in image_keys if k.endswith(".wrist")]
    others = sorted(k for k in image_keys if k not in wrist)
    slots = [SMOLVLA_CAMERAS[1]] if wrist else []
    free = [c for c in SMOLVLA_CAMERAS if c not in slots]
    return dict(zip(wrist + others, slots + free[: len(others)], strict=True))


def image_keys(dataset: Path) -> list[str]:
    """The camera features of a dataset."""
    info_path = dataset / "meta/info.json"
    if not info_path.is_file():
        raise ValueError(f"{dataset} isn't a LeRobot dataset (no meta/info.json)")
    features = json.loads(info_path.read_text()).get("features", {})
    return [k for k, v in features.items() if v.get("dtype") in ("video", "image")]


def command(spec: TrainSpec) -> list[str]:
    """The ``lerobot-train`` command line for ``spec``."""
    if spec.policy not in POLICIES:
        raise ValueError(f"unknown policy {spec.policy!r}; expected one of {', '.join(POLICIES)}")
    cameras = image_keys(spec.dataset)
    renames = camera_map(cameras, spec.policy)
    state_act = spec.policy == "act" and not cameras and spec.init is None
    batch = spec.batch_size or (STATE_BATCH_SIZE if state_act else BATCH_SIZE[spec.policy])
    return [
        sys.executable,
        "-m",
        "lerobot.scripts.lerobot_train",
        *([f"--policy.path={spec.init}"] if spec.init else POLICIES[spec.policy]),
        f"--policy.device={spec.device}",
        "--policy.push_to_hub=false",
        f"--dataset.repo_id=local/{spec.dataset.name}",
        f"--dataset.root={spec.dataset}",
        f"--output_dir={spec.out}",
        f"--job_name={spec.out.name}",
        f"--batch_size={batch}",
        f"--steps={spec.steps}",
        f"--log_freq={spec.log_freq}",
        f"--save_freq={min(spec.save_freq, spec.steps)}",
        "--trackio.enable=false",
        *([f"--rename_map={json.dumps(renames)}"] if renames else []),
        *(STATE_ACT if state_act else []),
        *(pi05_schedule(spec.steps) if spec.policy == "pi05" else []),
    ]


def pi05_schedule(steps: int) -> list[str]:
    """pi0.5's base config warms up for 1,000 steps and decays over 30,000, so a short fine-tune would barely reach
    its full learning rate; warm up for a tenth of the run (at most 1,000 steps) and decay over all of it."""
    return [f"--policy.scheduler_warmup_steps={min(1000, steps // 10)}", f"--policy.scheduler_decay_steps={steps}"]


def progress(line: str, logged: int, spec: TrainSpec) -> tuple[int, dict | None]:
    """Reads one trainer output line. Returns the new count of log lines seen, and a progress record if the
    line was one."""
    m = LOG_LINE.search(line)
    if not m:
        return logged, None
    logged += 1
    return logged, {"step": min(logged * spec.log_freq, spec.steps), "total": spec.steps, "loss": float(m.group(1))}


def policy_dir(out: Path) -> Path:
    """Where the trainer leaves the final policy."""
    return out / "checkpoints" / "last" / "pretrained_model"


class RunRecord:
    """Saves a run's spec and progress in its folder. The trainer makes the folder itself (and refuses one
    that exists), so records wait until it appears."""

    def __init__(self, spec: TrainSpec):
        self.spec = spec
        self.pending: list[dict] = []
        self.started = False

    def add(self, record: dict | None = None):
        if record is not None:
            self.pending.append(record)
        out = self.spec.out
        if not out.is_dir():
            return
        if not self.started:
            about = {"dataset": str(self.spec.dataset.resolve()), "policy": self.spec.policy, "steps": self.spec.steps}
            if self.spec.init:
                about["init"] = str(self.spec.init.resolve())
            (out / "s2t_train.json").write_text(json.dumps(about, indent=2))
            self.started = True
        if self.pending:
            with open(out / "s2t_progress.jsonl", "a") as log:
                log.writelines(json.dumps(r) + "\n" for r in self.pending)
            self.pending.clear()


def train(spec: TrainSpec) -> int:
    """Runs the trainer, reporting progress. Returns its exit code."""
    if spec.out.exists():
        print(f"s2t-worker: {spec.out} already exists; pick a new folder", file=sys.stderr)
        return 1
    proc = subprocess.Popen(command(spec), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    logged = 0
    saved = RunRecord(spec)
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stderr.write(line)
        logged, record = progress(line, logged, spec)
        if record is not None:
            print(json.dumps(record), flush=True)
            saved.add(record)
    code = proc.wait()
    saved.add()
    if code == 0:
        print(json.dumps({"policy": str(policy_dir(spec.out).resolve())}), flush=True)
    return code
