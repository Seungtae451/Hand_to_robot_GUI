"""Human hand trajectory -> RB-Y1 arm joints + DG-5F finger joints.

Own implementation (no mink/qpsolvers, which pulls LGPL code): damped least squares on MuJoCo Jacobians with joint
limit clamping, warm-started frame to frame.
- Arm (7 joints per side): the robot hand frame (same definition as the human one, geometry.hand_frame) tracks the
  human wrist position and hand orientation.
- Fingers (20 joints per side): joint centres and fingertips track the human keypoints, expressed in the hand frame
  and scaled by robot hand size / human hand size.
"""
from __future__ import annotations

import numpy as np

from .geometry import apply_T, hand_frame, rot_log
from .robot import DG5F_FRAME, DG5F_KEYPOINTS, RobotModel

FINGER_W = {4: 1.0, 8: 1.0, 12: 1.0, 16: 1.0, 20: 1.0}


class Side:
    def __init__(self, rm: RobotModel, side: str):
        p = rm.spec.arms[side]["prefix"]
        self.side = side
        self.arm = list(rm.spec.arms[side]["joints"])
        self.hand = rm.hand_joints(side)
        self.arm_dofs = np.array([rm.dadr[n] for n in self.arm])
        self.hand_dofs = np.array([rm.dadr[n] for n in self.hand])
        self.arm_lim = rm.limits(self.arm)
        self.hand_lim = rm.limits(self.hand)
        self.kp_idx = np.array([k for k, _ in DG5F_KEYPOINTS])
        self.kp_body = [rm.body(b.format(p=p)) for _, b in DG5F_KEYPOINTS]
        self.kp_w = np.array([FINGER_W.get(k, 0.5) for k in self.kp_idx])
        self.frame_body = {k: rm.body(v.format(p=p)) for k, v in DG5F_FRAME.items()}
        self.palm = rm.body(f"{p}l_dg_palm")
        rm.forward()
        Rf = self.robot_frame(rm)
        self.C = rm.rot(self.palm).T @ Rf  # hand frame expressed in the palm frame (constant)
        fb = self.frame_body
        self.size = float(np.linalg.norm(rm.pos(fb["middle"]) - rm.pos(fb["wrist"])))

    def robot_frame(self, rm):
        fb = self.frame_body
        return hand_frame(rm.pos(fb["wrist"]), rm.pos(fb["index"]), rm.pos(fb["middle"]), rm.pos(fb["ring"]))

    def frame_pose(self, rm):
        return rm.pos(self.frame_body["wrist"]), rm.rot(self.palm) @ self.C


def _dls(J, e, lam):
    JJ = J @ J.T
    return J.T @ np.linalg.solve(JJ + lam * lam * np.eye(len(JJ)), e)


class Retargeter:
    def __init__(self, rm: RobotModel):
        self.rm = rm
        self.sides = {s: Side(rm, s) for s in rm.spec.arms}

    # ---- arm
    def solve_arm(self, side, p_t, R_t, iters=60, w_rot=0.35, lam=0.05, tol=1e-3):
        rm, S = self.rm, self.sides[side]
        q = rm.get(S.arm)
        for _ in range(iters):
            rm.forward()
            p, R = S.frame_pose(rm)
            ep = p_t - p
            er = rot_log(R_t @ R.T)
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < tol * 5:
                break
            jp, _ = rm.jac(S.frame_body["wrist"])
            _, jr = rm.jac(S.palm)
            J = np.vstack([jp[:, S.arm_dofs], w_rot * jr[:, S.arm_dofs]])
            dq = _dls(J, np.concatenate([ep, w_rot * er]), lam)
            dq = np.clip(dq, -0.25, 0.25)
            q = np.clip(q + dq, S.arm_lim[:, 0], S.arm_lim[:, 1])
            rm.set(S.arm, q)
        rm.forward()
        p, R = S.frame_pose(rm)
        return float(np.linalg.norm(p_t - p)), float(np.linalg.norm(rot_log(R_t @ R.T)))

    # ---- fingers
    def solve_fingers(self, side, local_t, iters=40, lam=0.01):
        """local_t: (15,3) targets in the robot hand frame (metres), order of DG5F_KEYPOINTS."""
        rm, S = self.rm, self.sides[side]
        q = rm.get(S.hand)
        W = np.repeat(S.kp_w, 3)
        for _ in range(iters):
            rm.forward()
            o = rm.pos(S.frame_body["wrist"])
            R = rm.rot(S.palm) @ S.C
            cur = np.array([R.T @ (rm.data.xpos[b] - o) for b in S.kp_body])
            e = (local_t - cur).reshape(-1)
            if np.abs(e).max() < 5e-4:
                break
            J = np.zeros((3 * len(S.kp_body), len(S.hand_dofs)))
            for k, b in enumerate(S.kp_body):
                jp, _ = rm.jac(b)
                J[3 * k:3 * k + 3] = R.T @ jp[:, S.hand_dofs]
            dq = _dls(W[:, None] * J, W * e, lam)
            dq = np.clip(dq, -0.3, 0.3)
            q = np.clip(q + dq, S.hand_lim[:, 0], S.hand_lim[:, 1])
            rm.set(S.hand, q)
        rm.forward()
        o = rm.pos(S.frame_body["wrist"])
        R = rm.rot(S.palm) @ S.C
        cur = np.array([R.T @ (rm.data.xpos[b] - o) for b in S.kp_body])
        tips = [i for i, k in enumerate(S.kp_idx) if k in FINGER_W]
        return float(np.linalg.norm(local_t[tips] - cur[tips], axis=1).mean())


def human_targets(P, scale):
    """P: (21,3) human keypoints in the robot world frame. Returns (wrist, R_hand, local finger targets)."""
    R = hand_frame(P[0], P[5], P[9], P[13])
    local = (P[[k for k, _ in DG5F_KEYPOINTS]] - P[0]) @ R * scale
    return P[0], R, local


REST = {"right_arm_1": -0.15, "left_arm_1": 0.15}


def solve_sequence(rm: RobotModel, P_world: dict, valid: dict, progress=None, rest_unused=True):
    """P_world: side -> (N,21,3) keypoints in the robot base frame; valid: side -> (N,) bool.

    Returns dict with q (N, len(state_joints)), names, per-side errors.
    """
    rt = Retargeter(rm)
    names = rm.spec.state_joints
    n = len(next(iter(valid.values())))
    rm.reset()
    for s, S in rt.sides.items():
        if rest_unused and not valid.get(s, np.zeros(n, bool)).any():
            rm.set(S.arm, [REST.get(j, 0.0) for j in S.arm])
    scales = {}
    for s, S in rt.sides.items():
        v = valid.get(s)
        if v is not None and v.any():
            hs = np.linalg.norm(P_world[s][v, 9] - P_world[s][v, 0], axis=1)
            scales[s] = S.size / max(float(np.median(hs)), 1e-3)
    qs = np.zeros((n, len(names)))
    err = {s: {"pos": np.full(n, np.nan), "rot": np.full(n, np.nan), "tip": np.full(n, np.nan)} for s in rt.sides}
    for s, S in rt.sides.items():  # seed: solve the first valid frame with more iterations
        v = valid.get(s)
        if v is not None and v.any():
            i0 = int(np.argmax(v))
            p, R, loc = human_targets(P_world[s][i0], scales[s])
            for _ in range(3):
                rt.solve_arm(s, p, R, iters=200)
            rt.solve_fingers(s, loc, iters=150)
    for i in range(n):
        for s in rt.sides:
            v = valid.get(s)
            if v is None or not v[i]:
                continue
            p, R, loc = human_targets(P_world[s][i], scales[s])
            ep, er = rt.solve_arm(s, p, R)
            et = rt.solve_fingers(s, loc)
            err[s]["pos"][i], err[s]["rot"][i], err[s]["tip"][i] = ep, er, et
        qs[i] = rm.get(names)
        if progress and (i % 10 == 0 or i == n - 1):
            progress((i + 1) / n)
    return {"q": qs, "names": names, "err": err, "scales": scales}


def placement_cost(rm: RobotModel, P_world: dict, valid: dict, frames_idx):
    """Mean arm error over a few frames (metres + 0.1 m/rad) for a candidate camera placement."""
    rt = Retargeter(rm)
    rm.reset()
    total, cnt = 0.0, 0
    for s in rt.sides:
        v = valid.get(s)
        if v is None:
            continue
        idx = [i for i in frames_idx if v[i]]
        for i in idx:
            p, R, _ = human_targets(P_world[s][i], 1.0)
            ep, er = rt.solve_arm(s, p, R, iters=80)
            total += ep + 0.1 * er
            cnt += 1
    return total / max(cnt, 1)


def refine_camera(rm, T_world_cam0, P_cam: dict, valid: dict, cam_traj, search=(0.25, 0.25, 0.2), steps=3,
                  progress=None):
    """Grid search a translation offset of the camera so that the human hand trajectory is reachable."""
    n = len(cam_traj)
    any_valid = np.zeros(n, bool)
    for v in valid.values():
        any_valid |= v
    idx = np.nonzero(any_valid)[0]
    if len(idx) == 0:
        return T_world_cam0, 0.0
    sample = idx[np.linspace(0, len(idx) - 1, min(8, len(idx))).round().astype(int)]
    best = (np.inf, np.zeros(3))
    grid = [np.linspace(-r, r, steps) if r > 0 else np.zeros(1) for r in search]
    cands = [np.array([a, b, c]) for a in grid[0] for b in grid[1] for c in grid[2]]
    for k, off in enumerate(cands):
        T = T_world_cam0.copy()
        T[:3, 3] += off
        Pw = {s: world_points(T, cam_traj, P_cam[s]) for s in P_cam}
        c = placement_cost(rm, Pw, valid, sample)
        if c < best[0]:
            best = (c, off)
        if progress:
            progress((k + 1) / len(cands))
    T = T_world_cam0.copy()
    T[:3, 3] += best[1]
    return T, best[0]


def world_points(T_world_cam0, cam_traj, P_cam):
    """P_cam (N,21,3) in each frame's camera -> robot world frame. cam_traj: (N,4,4) T_cam0_camt."""
    out = np.zeros_like(P_cam)
    for i in range(len(P_cam)):
        out[i] = apply_T(T_world_cam0 @ cam_traj[i], P_cam[i])
    return out
