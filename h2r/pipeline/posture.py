"""Robot body posture for the job: bend the knee-like torso joints so the work surface sits at a real height."""
from __future__ import annotations

import json

import numpy as np

SQUAT = {"torso_1": 1.0, "torso_2": -2.0, "torso_3": 1.0}  # keeps the upper body upright while lowering it
MAX_SQUAT = np.radians(70.0)                              # torso_2 range ends at -140 deg
TIPS = [4, 8, 12, 16, 20]


def lean_joints(deg):
    """Standing posture: legs straight, upper body leaned forward at the hip (torso_3) by deg, head pitched back by
    the same angle so the head camera keeps its view direction."""
    a = float(np.radians(deg or 0.0))
    return {"torso_3": a, "head_1": -a} if a else {}


def squat_joints(a):
    return {k: float(v * a) for k, v in SQUAT.items()}


def apply(spec, posture):
    """Update spec.home with the posture's joint values (in place) and return spec."""
    if posture:
        spec.home = dict(spec.home, **posture.get("joints", {}))
    return spec


def load(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def upper_pos(rm, a):
    """World position of link_torso_5 (the upper body, which carries the arms and the head) at squat angle a."""
    rm.reset()
    rm.set(list(SQUAT), list(squat_joints(a).values()))
    rm.forward()
    p = rm.pos("link_torso_5")
    rm.reset()
    return p


def shift(rm, a0, a1):
    """How the upper body moves (world vector) going from squat a0 to a1. The upper body keeps its orientation,
    so the arms, hands and head camera all move by this same vector."""
    return upper_pos(rm, a1) - upper_pos(rm, a0)


def head_drop(rm, a):
    """How far the upper body goes down for squat angle a (metres)."""
    return float(-shift(rm, 0.0, a)[2])


def solve_squat(rm, drop):
    """Squat angle that lowers the upper body by `drop` metres (bisection, clipped to the joint ranges)."""
    if drop <= 0:
        return 0.0
    hi_drop = head_drop(rm, MAX_SQUAT)
    if drop >= hi_drop:
        return float(MAX_SQUAT)
    lo, hi = 0.0, float(MAX_SQUAT)
    for _ in range(40):
        mid = (lo + hi) / 2
        if head_drop(rm, mid) < drop:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def robot_work_height(rm, names, qs, valid, pct=10):
    """work_height for the robot's own fingertips (DG-5F tip bodies) along a solved trajectory."""
    z = []
    for side, v in valid.items():
        tips = [f"{side[0]}l_dg_{f}_tip" for f in range(1, 6)]
        for i in np.nonzero(v)[0][::2]:
            rm.set(names, qs[i])
            rm.forward()
            z.append(min(rm.pos(t)[2] for t in tips))
    rm.reset()
    return float(np.percentile(z, pct)) if z else None


def work_height(Pw, valid, pct=10):
    """Where the hands touch the work surface: a low percentile, over tracked frames, of each hand's lowest
    fingertip (world z). Lower percentiles follow depth outliers; on the test clips 10 % matched the board."""
    z = [Pw[s][valid[s]][:, TIPS, 2].min(axis=1) for s in Pw if valid[s].any()]
    if not z:
        return None
    return float(np.percentile(np.concatenate(z), pct))
