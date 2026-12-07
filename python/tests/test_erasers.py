"""The worker's eraser volumes agree with the studio's (crates/s2t-scene/src/eraser.rs tests) and read the
bundle layout s2t-jobs writes."""

import json

import pytest

import numpy as np

from s2t_worker import bundle
from s2t_worker.erasers import EraserRef, contains, hidden_mask

IDENTITY = (0.0, 0.0, 0.0, 1.0)


def test_shapes_know_their_inside():
    box = {"type": "box", "half_extents": [1, 2, 3]}
    assert contains(box, np.array([[0.9, -1.9, 2.9], [1.1, 0, 0]])).tolist() == [True, False]
    cap = {"type": "capsule", "radius": 0.5, "half_length": 1.0}
    assert contains(cap, np.array([[0, 0, 1.4], [0.4, 0, 1.4]])).tolist() == [True, False]
    cyl = {"type": "cylinder", "radius": 0.5, "half_length": 1.0}
    assert contains(cyl, np.array([[0.4, 0, 0.9], [0, 0, 1.1]])).tolist() == [True, False]
    infinite = {"type": "plane", "half_size": [0, 0]}
    assert contains(infinite, np.array([[50, -50, -0.1], [0, 0, 0.1]])).tolist() == [True, False]
    assert not contains({"type": "plane", "half_size": [1, 1]}, np.array([[2.0, 0, -0.1]]))[0]


def test_posed_erase_volumes_match_the_studio():
    # A long box turned 90 degrees about Z, moved to x = 5 (the studio's test case).
    s = np.sqrt(0.5)
    e = EraserRef((5.0, 0.0, 0.0), (0.0, 0.0, s, s), {"type": "box", "half_extents": [1.0, 0.1, 0.1]}, "erase")
    pts = np.array([[5.0, 0.9, 0.0], [5.9, 0.0, 0.0], [0.0, 0.0, 0.0]])
    assert hidden_mask(pts, [e]).tolist() == [True, False, False]


def test_keep_volumes_crop_and_erasers_cut_inside_them():
    keep = EraserRef((0, 0, 0), IDENTITY, {"type": "sphere", "radius": 1.0}, "keep")
    hole = EraserRef((0.5, 0, 0), IDENTITY, {"type": "sphere", "radius": 0.2}, "erase")
    pts = np.array([[0, 0, 0], [0.5, 0, 0], [3, 0, 0]], dtype=float)
    assert hidden_mask(pts, [keep, hole]).tolist() == [False, True, True]
    assert hidden_mask(pts, []).tolist() == [False, False, False]


def test_bundles_carry_erasers_and_old_ones_still_load(tmp_path):
    splat = {"path": "d.ply", "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": 1.0}
    raw = {"version": 1, "mjcf": "scene.xml", "splat": dict(splat), "cameras": [], "qpos": None}
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps(raw))
    assert bundle.load(path).splat.erasers == ()
    assert bundle.load(path).splat.surface_snap == pytest.approx(0.08)
    raw["splat"]["surface_snap"] = 0.015
    path.write_text(json.dumps(raw))
    assert bundle.load(path).splat.surface_snap == pytest.approx(0.015)
    raw["splat"]["erasers"] = [
        {"translation": [1, 0, 0], "rotation": [0, 0, 0, 1], "shape": {"type": "sphere", "radius": 0.1}, "mode": "keep"}
    ]
    path.write_text(json.dumps(raw))
    (e,) = bundle.load(path).splat.erasers
    assert e.mode == "keep" and e.shape == {"type": "sphere", "radius": 0.1} and e.translation == (1, 0, 0)
