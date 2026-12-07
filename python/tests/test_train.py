import json
from pathlib import Path

import pytest

from s2t_worker.train import RunRecord, TrainSpec, camera_map, command, progress


def dataset(tmp_path):
    (tmp_path / "ds/meta").mkdir(parents=True)
    features = {"observation.images.front": {"dtype": "video"}, "observation.images.wrist": {"dtype": "video"}, "action": {"dtype": "float32"}}
    (tmp_path / "ds/meta/info.json").write_text(json.dumps({"features": features}))
    return tmp_path / "ds"


def test_the_trainer_runs_locally_with_nothing_uploaded(tmp_path):
    args = command(TrainSpec(dataset(tmp_path), Path("/runs/a"), steps=3000))
    assert "--policy.path=lerobot/smolvla_base" in args
    assert "--policy.push_to_hub=false" in args and "--trackio.enable=false" in args
    assert f"--dataset.root={tmp_path / 'ds'}" in args and "--dataset.repo_id=local/ds" in args
    assert "--save_freq=3000" in args  # never later than the last step
    renames = json.loads(next(a for a in args if a.startswith("--rename_map=")).split("=", 1)[1])
    assert renames == {"observation.images.wrist": "observation.images.camera2", "observation.images.front": "observation.images.camera1"}


def test_cameras_fill_smolvlas_pretrained_slots():
    keys = ["observation.images.wrist", "observation.images.top", "observation.images.side"]
    assert camera_map(keys, "smolvla") == {
        "observation.images.wrist": "observation.images.camera2",
        "observation.images.side": "observation.images.camera1",
        "observation.images.top": "observation.images.camera3",
    }
    assert camera_map(keys, "act") == {}
    with pytest.raises(ValueError, match="at most 3"):
        camera_map(keys + ["observation.images.extra"], "smolvla")


def test_a_folder_that_isnt_a_dataset_is_refused(tmp_path):
    with pytest.raises(ValueError, match="isn't a LeRobot dataset"):
        command(TrainSpec(tmp_path, tmp_path / "out"))


def test_log_lines_become_exact_progress():
    spec = TrainSpec(Path("d"), Path("o"), steps=120, log_freq=50)
    line = "INFO 2026-12-01 10:00:00 ot_train.py:420 step:1K smpl:8K ep:26 epch:0.30 loss:0.734 grdn:12.1 lr:1.0e-04"
    n, rec = progress("INFO Creating policy", 0, spec)
    assert (n, rec) == (0, None)
    n, rec = progress(line, n, spec)
    assert rec == {"step": 50, "total": 120, "loss": 0.734}
    n, rec = progress(line, n, spec)
    n, rec = progress(line, n, spec)
    assert rec["step"] == 120  # capped at the total


def test_a_run_keeps_its_spec_and_progress_once_the_trainer_makes_its_folder(tmp_path):
    spec = TrainSpec(dataset=tmp_path / "data", out=tmp_path / "run", steps=100)
    saved = RunRecord(spec)
    saved.add({"step": 50, "total": 100, "loss": 0.4})
    assert not spec.out.exists(), "the trainer refuses a folder that already exists"
    spec.out.mkdir()
    saved.add({"step": 100, "total": 100, "loss": 0.2})
    lines = [json.loads(line) for line in (spec.out / "s2t_progress.jsonl").read_text().splitlines()]
    assert [r["step"] for r in lines] == [50, 100]
    about = json.loads((spec.out / "s2t_train.json").read_text())
    assert about["policy"] == "smolvla" and about["steps"] == 100 and about["dataset"].endswith("data")


def test_a_trained_policy_can_be_fine_tuned_on_new_data(tmp_path):
    init = tmp_path / "sim/checkpoints/last/pretrained_model"
    spec = TrainSpec(dataset(tmp_path), tmp_path / "run", init=init)
    args = command(spec)
    assert f"--policy.path={init}" in args
    assert "--policy.path=lerobot/smolvla_base" not in args
    assert any(a.startswith("--rename_map=") for a in args)  # Same camera slots as the policy was trained with.
    spec.out.mkdir()
    RunRecord(spec).add()
    assert json.loads((spec.out / "s2t_train.json").read_text())["init"] == str(init.resolve())


def test_act_on_a_dataset_without_cameras_trains_hard_and_without_a_vae(tmp_path):
    (tmp_path / "ds/meta").mkdir(parents=True)
    features = {"observation.state": {"dtype": "float32"}, "observation.environment_state": {"dtype": "float32"}, "action": {"dtype": "float32"}}
    (tmp_path / "ds/meta/info.json").write_text(json.dumps({"features": features}))
    args = command(TrainSpec(tmp_path / "ds", Path("/runs/s"), policy="act"))
    assert "--policy.use_vae=false" in args and "--policy.optimizer_lr=1e-4" in args
    assert "--batch_size=128" in args
    # With cameras, ACT keeps LeRobot's defaults.
    (tmp_path / "cams").mkdir()
    args = command(TrainSpec(dataset(tmp_path / "cams"), Path("/runs/c"), policy="act"))
    assert not any(a.startswith("--policy.use_vae") for a in args)


def test_pi05_fine_tunes_from_its_base_in_bf16_with_cameras_in_its_slots(tmp_path):
    args = command(TrainSpec(dataset(tmp_path), Path("/runs/p"), policy="pi05"))
    assert "--policy.path=lerobot/pi05_base" in args
    assert "--policy.dtype=bfloat16" in args and "--policy.gradient_checkpointing=true" in args
    renames = json.loads(next(a for a in args if a.startswith("--rename_map=")).split("=", 1)[1])
    assert renames == {
        "observation.images.front": "observation.images.base_0_rgb",
        "observation.images.wrist": "observation.images.left_wrist_0_rgb",
    }


def test_pi05_takes_one_scene_camera_and_up_to_two_wrists():
    with pytest.raises(ValueError, match="one scene camera"):
        camera_map(["observation.images.front", "observation.images.top"], "pi05")


def test_pi05s_learning_rate_schedule_fits_the_run(tmp_path):
    # Its base config warms up for 1,000 steps and decays over 30,000: a short fine-tune would barely reach full rate.
    args = command(TrainSpec(dataset(tmp_path), Path("/runs/p"), policy="pi05", steps=1200))
    assert "--policy.scheduler_warmup_steps=120" in args and "--policy.scheduler_decay_steps=1200" in args
