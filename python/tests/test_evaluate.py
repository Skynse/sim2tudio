"""The evaluation loop, with stand-ins for a trained policy (physics only, no rendering)."""

import json

import numpy as np

from s2t_worker import evaluate as evaluate_module
from s2t_worker import tasks
from s2t_worker.bundle import Bundle
from s2t_worker.evaluate import evaluate
from s2t_worker.generate import Generator
from s2t_worker.objects.scene import LayoutError

TASK = {"name": "pick", "instruction": "pick it up", "max_seconds": 8, "object": {"name": "cube", "x": [0.2, 0.28], "y": [-0.08, 0.08], "yaw_deg": [-30, 30]}}


def generator(scene):
    return Generator(Bundle(scene, None, [], None), tasks.parse(TASK), render=False)


class ScriptedAsPolicy:
    """The scripted expert behind the policy interface: blind, but it planned from the reset scene."""

    def __init__(self, gen):
        self.gen, self.t = gen, 0.0

    def reset(self):
        self.t = 0.0

    def act(self, observation, instruction):
        assert observation["observation.state"].shape == (6,) and instruction == "pick it up"
        dt = 1 / self.gen.task.fps
        self.t += dt
        return self.gen.expert.act(self.t - dt, dt)


class Frozen:
    def __init__(self, gen):
        self.gen = gen

    def reset(self):
        pass

    def act(self, observation, instruction):
        return np.append(self.gen.ready, 1.4)


def test_a_policy_that_does_the_task_scores_full_marks(scene, capsys):
    gen = generator(scene)
    assert evaluate(gen, ScriptedAsPolicy(gen), episodes=3) == 1.0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    lines = [r for r in lines if "frame" not in r]
    assert [r["episode"] for r in lines[:3]] == [0, 1, 2] and lines[-1] == {"success_rate": 1.0, "episodes": 3}
    assert all(r["seconds"] < TASK["max_seconds"] for r in lines[:3])  # stops as soon as it has succeeded


def test_a_policy_that_does_nothing_scores_zero(scene, capsys):
    gen = generator(scene)
    assert evaluate(gen, Frozen(gen), episodes=2) == 0.0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    frames = [r for r in lines if "frame" in r and r["episode"] == 0]
    seconds = int(TASK["max_seconds"])
    fps = gen.task.fps
    assert [r["frame"] for r in frames] == [fps * (s + 1) for s in range(seconds)], "one report per sim second"



def test_the_videos_folder_keeps_the_records(scene, tmp_path):
    gen = generator(scene)
    evaluate(gen, Frozen(gen), episodes=2, videos=tmp_path, about={"policy": "/p", "task": "/t.toml"})
    episodes = [json.loads(line) for line in (tmp_path / "episodes.jsonl").read_text().splitlines()]
    assert [e["episode"] for e in episodes] == [0, 1]
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary == {"success_rate": 0.0, "episodes": 2, "policy": "/p", "task": "/t.toml"}


def test_the_preview_is_the_cameras_side_by_side_and_replaced_whole(tmp_path):
    from PIL import Image

    from s2t_worker.evaluate import write_preview

    images = {"wrist": np.full((4, 6, 3), 10, np.uint8), "front": np.full((4, 5, 3), 200, np.uint8)}
    write_preview(tmp_path / "preview.png", images)
    frame = np.asarray(Image.open(tmp_path / "preview.png"))
    assert frame.shape == (4, 11, 3) and frame[0, 0, 0] == 10 and frame[0, -1, 0] == 200
    assert not (tmp_path / "preview.tmp").exists()


def test_a_shape_task_hands_the_policy_its_object_description(scene):
    from s2t_worker import shapes

    raw = {
        **TASK,
        "expert": "pick_place",
        "targets": {"spot": {"x": [0.16, 0.26], "y": [-0.06, 0.12]}},
        "shapes": {"kinds": ["box"], "min_separation": 0.08},
    }
    gen = Generator(Bundle(scene, None, [], None), tasks.parse(raw), render=False)
    seen = []

    class Looks(Frozen):
        def act(self, observation, instruction):
            seen.append(observation["observation.environment_state"])
            return super().act(observation, instruction)

    evaluate(gen, Looks(gen), episodes=1)
    assert seen and seen[0].shape == (len(shapes.STATE_NAMES),)
    assert all((s == seen[0]).all() for s in seen)


def test_a_seed_that_cant_be_laid_out_is_passed_over(scene, capsys, monkeypatch):
    gen = generator(scene)
    real = evaluate_module.sample

    def sometimes(task, rng, seed_of=iter([True, False, False])):
        if next(seed_of):
            raise LayoutError("no room")
        return real(task, rng)

    monkeypatch.setattr(evaluate_module, "sample", sometimes)
    assert evaluate(gen, Frozen(gen), episodes=2, seed=100) == 0.0
    lines = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert [r["seed"] for r in lines if "seed" in r] == [101, 102]
