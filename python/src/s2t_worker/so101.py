"""The SO-101 as the worker sees it: joint names, the grasp point, a ready pose, and the conversion between
MuJoCo's joint angles and the units LeRobot's real SO-101 follower reports.

LeRobot's follower (``use_degrees=True``, its default) reports the five body joints in degrees and the
gripper as 0 (closed) to 100 (open) over its calibrated range. The bundled model is the "new calibration"
SO-101, whose zero pose matches LeRobot's calibration zero, so degrees map one to one; the gripper maps
linearly from its joint range. Check signs against your real arm before deploying (see README)."""

from __future__ import annotations

import numpy as np

#: Joints and actuators, in MuJoCo order (they share names).
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
#: LeRobot feature names for observation.state and action.
FEATURE_NAMES = [f"{j}.pos" for j in JOINTS]
#: The site at the fingertips; its +X points along the fingers and the jaws open along its +Z.
TIP_SITE = "gripperframe"
#: Where an object's centre goes when grasped, in the tip site's frame (metres): 2 cm back along the
#: fingers, and off the site towards the moving jaw. MuJoCo collides the jaw meshes as convex hulls, and the
#: fixed jaw's hull reaches z = +0.006 there (the visible jaw stops near -0.008); the moving jaw's hull opens
#: to about z = +0.07 at ``GRIPPER_OPEN``. A 4 cm object centred at z = +0.031 clears both by 5 mm or more.
GRASP_OFFSET = (-0.02, 0.0, 0.031)
#: How far the approach leans outward from vertical, in radians. Straight down keeps the jaws closing
#: horizontally on any face; where wrist_flex runs out of travel the IK leans on its own (orientation is
#: soft and five joints can only lean radially).
APPROACH_TILT = 0.0
#: Gripper joint range in radians (closed, open), from the model's ctrlrange.
GRIPPER_RANGE = (-0.17453, 1.74533)
#: Gripper command for "open wide enough for a 4 cm cube" and "squeeze shut", in radians.
GRIPPER_OPEN = 1.4
GRIPPER_CLOSED = -0.17453


def to_lerobot(q: np.ndarray) -> np.ndarray:
    """Six MuJoCo joint values (radians) to LeRobot units (degrees, gripper 0..100)."""
    q = np.asarray(q, dtype=np.float64)
    out = np.degrees(q)
    lo, hi = GRIPPER_RANGE
    out[5] = (q[5] - lo) / (hi - lo) * 100.0
    return out.astype(np.float32)


def from_lerobot(v: np.ndarray) -> np.ndarray:
    """LeRobot units back to MuJoCo radians (for replaying datasets and evaluating policies in sim)."""
    v = np.asarray(v, dtype=np.float64)
    out = np.radians(v)
    lo, hi = GRIPPER_RANGE
    out[5] = lo + v[5] / 100.0 * (hi - lo)
    return out
