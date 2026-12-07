"""Grasp search: the multi-object expert tries grasps in a copy of the simulation before each step and uses the
first one whose trial meets the step's goal. The physics is deterministic, so the step then goes as its trial
did."""

import numpy as np

from s2t_worker import generate, shapes, tasks
from s2t_worker.bundle import Bundle
from s2t_worker.expert import Grasp, SequenceExpert, candidate_grasps, refine_grasp
from s2t_worker.generate import Generator
from s2t_worker.objects.scene import LayoutError

from test_generate import shape_task
from test_objects import PICK, block, library_task


def test_candidate_grasps_start_with_the_default_and_only_add_what_fits():
    small = candidate_grasps(0.04, 0.035, 0.05)
    assert small[0] == Grasp()
    # 5 cm tall, gripped by default at MIN_GRASP_HEIGHT: 1 cm higher, then as high as stays TOP_MARGIN below the
    # top (1.3 cm), never 2 cm.
    assert [g.raise_m for g in small if g.raise_m and not g.other_axis] == [0.01, 0.013]
    # A 3 cm item is already gripped just below its top.
    assert not any(g.raise_m for g in candidate_grasps(0.04, 0.035, 0.03))
    # Nearly square and narrow enough: across the other side too.
    assert Grasp(other_axis=True) in small
    long = candidate_grasps(0.12, 0.03, 0.08)
    assert Grasp(raise_m=0.02) in long and Grasp(slide_m=0.01) in long
    assert not any(g.other_axis for g in long), "12 cm across never fits the jaws"
    assert len(set(long)) == len(long)


def test_the_search_uses_the_first_grasp_whose_trial_meets_the_goal(scene):
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(scene))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    shape = shapes.Shape("box", 0.04, 0.035, 0.03, 0.05, 1.0, (1, 1, 1, 1))
    ep = tasks.Episode(
        instruction="", object_xy=d.xpos[m.body("cube").id][:2], object_yaw=0.0, color=None,
        target_xy=np.array([0.2, 0.1]), shape=shape, target_yaw=None,
    )
    tried = []

    def trial(index, plan):
        copy = mujoco.MjData(m)
        plan(copy)  # Planned on the copy it's given, not on the real data.
        tried.append(expert.pick.grasp)
        return len(tried) == 3

    expert = SequenceExpert(m, "cube")
    expert.reset(d, [lambda data: ("cube", ep, 0.0, 0.0, 0.0)], trial=trial)
    candidates = candidate_grasps(0.04, 0.035, 0.03)
    assert tried == candidates[:3]
    assert expert.chosen == [(candidates[2], 3, True)] and expert.pick.grasp == candidates[2]

    # Nothing works, refined grasps included: the default is used, and the step is marked as not found.
    tried.clear()
    expert.reset(d, [lambda data: ("cube", ep, 0.0, 0.0, 0.0)], trial=lambda index, plan: False)
    assert expert.chosen == [(Grasp(), len(candidates) + 4 * 6, False)] and expert.pick.grasp == Grasp()


def test_a_searched_step_plays_out_as_its_trial_did(scene, tmp_path):
    library_task(tmp_path, PICK, block(tmp_path / "block"))  # Writes the one-object catalog.
    task = tasks.parse({
        "name": "line_up_block",
        "scene": {
            "kind": "line_up",
            "catalog": str(tmp_path / "catalog.toml"),
            "items": {"tags": ["item"], "count": [1, 1]},
            "x": [0.12, 0.37],
            "y": [-0.12, 0.24],
        },
    })
    gen = Generator(Bundle(scene, None, [], None), task, render=False)
    outcomes = []
    for seed in range(3):
        result = gen.run(seed)
        (_, _, found), = gen.expert.chosen
        outcomes.append((result.success, found))
    assert all(success == found for success, found in outcomes), outcomes
    assert any(success for success, _ in outcomes)


def test_a_screened_episode_replays_with_its_grasps_without_searching(scene, tmp_path):
    library_task(tmp_path, PICK, block(tmp_path / "block"))
    task = tasks.parse({
        "name": "line_up_block",
        "scene": {"kind": "line_up", "catalog": str(tmp_path / "catalog.toml"), "items": {"tags": ["item"], "count": [1, 1]},
                  "x": [0.12, 0.37], "y": [-0.12, 0.24]},
    })
    gen = Generator(Bundle(scene, None, [], None), task, render=False)
    screened = gen.run(0)
    assert len(screened.grasps) == 1
    states = []
    replayed = gen.run(0, on_frame=lambda f: states.append(f["observation.state"]), grasps=screened.grasps)
    assert replayed.success == screened.success
    # Nothing was tried: the grasp was given.
    assert gen.expert.chosen == [(screened.grasps[0], 0, True)]
    again = []
    gen.run(0, on_frame=lambda f: again.append(f["observation.state"]))
    assert np.allclose(states, again), "the replay is the same episode as a searched run"


def test_a_seed_that_cant_be_laid_out_is_a_failed_episode_not_an_error(scene, tmp_path, monkeypatch):
    library_task(tmp_path, PICK, block(tmp_path / "block"))
    task = tasks.parse({
        "name": "line_up_block",
        "scene": {"kind": "line_up", "catalog": str(tmp_path / "catalog.toml"), "items": {"tags": ["item"], "count": [1, 1]},
                  "x": [0.12, 0.37], "y": [-0.12, 0.24]},
    })
    gen = Generator(Bundle(scene, None, [], None), task, render=False)

    def unlayable(*_):
        raise LayoutError("no room")

    monkeypatch.setattr(generate, "sample", unlayable)
    result = gen.run(7)
    assert (result.success, result.seed, result.frames) == (False, 7, 0)


def test_a_later_step_sees_the_same_times_as_its_trial():
    # Its trial plays the step at k * dt from zero. Taking t - start instead differs in the last bit for most
    # frames, which contact physics grows into a different grasp: the step then fails where its trial didn't.
    class Recording:
        duration = 10.9

        def __init__(self):
            self.times = []

        def act(self, t, dt):
            self.times.append(t)

        def reset(self, *_, **__):
            pass

    seq = SequenceExpert.__new__(SequenceExpert)
    seq.pick = Recording()
    seq.model = type("M", (), {"body": lambda self, name: type("B", (), {"id": 0})()})()
    seq.steps = [lambda d: ("i0", None, 0, 0, 0)] * 2
    seq.data, seq.trial, seq.grasps, seq.chosen = None, None, None, []
    seq.index, seq.start = 0, 0.0
    dt = 1 / 30
    for i in range(700):
        seq.act(i * dt, dt)
    second = seq.pick.times[seq.pick.times.index(0.0, 1):]
    assert second == [k * dt for k in range(len(second))]


def test_refining_finds_a_grasp_the_candidates_miss_from_a_graded_score():
    # Only a turned, slid grasp works; the score rises as a grasp gets closer to it, as a trial's partial
    # credit (lifted, near the goal) does.
    def score(g: Grasp) -> float:
        off = np.hypot((g.yaw_rad - 0.3) / 0.5, (g.slide_m - 0.008) / 0.015)
        return 1.0 if off < 0.25 else max(0.0, 0.9 - off)

    found = [refine_grasp(score, Grasp(), length=0.05, width=0.03, height=0.04, rng=np.random.default_rng(k)) for k in range(10)]
    assert all(g is None or score(g) >= 1.0 for g in found)
    # A stochastic search with a small budget: most runs, not all, find so narrow a spot.
    assert sum(g is not None for g in found) >= 6
    assert refine_grasp(lambda g: 0.0, Grasp(), 0.05, 0.03, 0.04, np.random.default_rng(0)) is None


def test_a_turned_grasp_turns_the_jaws_by_its_yaw(scene):
    gen = Generator(Bundle(scene, None, [], None), shape_task(), render=False)
    gen.run(0)
    pick = gen.expert
    axes = []
    for g in (Grasp(), Grasp(yaw_rad=0.3)):
        pick.grasp = g
        axes.append(pick._jaws())
    turn = np.arctan2(axes[0][0] * axes[1][1] - axes[0][1] * axes[1][0], axes[0] @ axes[1])
    assert np.isclose(turn, 0.3)
