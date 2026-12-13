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
        self.prefix = p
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
        # per finger (1 = thumb .. 5 = little): flexion base in the hand frame and base->tip chain length (zero pose)
        q0 = rm.get(self.hand)
        rm.set(self.hand, np.zeros(len(self.hand)))
        rm.forward()
        o, Rr = rm.pos(fb["wrist"]), self.robot_frame(rm)
        self.finger_base, self.finger_len = {}, {}
        for f in range(1, 6):
            chain = [rm.pos(rm.body(f"{p}l_dg_{f}_{k}")) for k in (2, 3, 4)] + [rm.pos(rm.body(f"{p}l_dg_{f}_tip"))]
            self.finger_base[f] = (chain[0] - o) @ Rr
            self.finger_len[f] = float(sum(np.linalg.norm(b - a) for a, b in zip(chain, chain[1:])))
        rm.set(self.hand, q0)
        rm.forward()

    def robot_frame(self, rm):
        fb = self.frame_body
        return hand_frame(rm.pos(fb["wrist"]), rm.pos(fb["index"]), rm.pos(fb["middle"]), rm.pos(fb["ring"]))

    def frame_pose(self, rm):
        return rm.pos(self.frame_body["wrist"]), rm.rot(self.palm) @ self.C


def _dls(J, e, lam):
    JJ = J @ J.T
    return J.T @ np.linalg.solve(JJ + lam * lam * np.eye(len(JJ)), e)


def _dls_limits(J, e, lam, q, lim, passes=3):
    """DLS step that drops joints sitting at a limit and pushing into it, then re-solves with the rest, so one
    blocked joint does not stall the whole chain (plain clipping does)."""
    free = np.ones(J.shape[1], bool)
    dq = np.zeros(J.shape[1])
    for _ in range(passes):
        dq = np.zeros(J.shape[1])
        dq[free] = _dls(J[:, free], e, lam)
        blocked = ((q <= lim[:, 0] + 1e-6) & (dq < 0)) | ((q >= lim[:, 1] - 1e-6) & (dq > 0))
        if not (blocked & free).any():
            break
        free &= ~blocked
        if not free.any():
            break
    return dq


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
            dq = _dls_limits(J, np.concatenate([ep, w_rot * er]), lam, q, S.arm_lim)
            dq = np.clip(dq, -0.25, 0.25)
            q = np.clip(q + dq, S.arm_lim[:, 0], S.arm_lim[:, 1])
            rm.set(S.arm, q)
        rm.forward()
        p, R = S.frame_pose(rm)
        return float(np.linalg.norm(p_t - p)), float(np.linalg.norm(rot_log(R_t @ R.T)))

    # ---- arm + fingers together, fingertips first
    def solve_contact(self, side, p_t, R_t, kp_t, iters=40, lam=0.02, w_tip=1.0, w_mid=0.25, w_pinch=2.0,
                      w_wrist=0.3, w_rot=0.15, kp_pinch=None, cam=None, along_ray=0.3):
        """Refine all 27 joints of one side so the fingertips land where the (robot-scaled) human fingertips are.
        Tasks, by weight: fingertip world positions; thumb-to-finger vectors for pairs that touch in the human hand
        (weight grows as they close, so pinches and touches are kept); the other finger joints; and a weak pull to
        the wrist pose so the arm stays where the human arm is.
        kp_pinch: targets the thumb-to-finger vectors come from (default kp_t). cam: camera centre (world); when given,
        keypoint errors along the camera ray count only `along_ray` as much, so the fit is mostly on the screen."""
        rm, S = self.rm, self.sides[side]
        kp_pinch = kp_t if kp_pinch is None else kp_pinch
        dofs = np.concatenate([S.arm_dofs, S.hand_dofs])
        names = S.arm + S.hand
        lim = np.vstack([S.arm_lim, S.hand_lim])
        q = rm.get(names)
        tr = _kp_rows(S, TIP_K)
        w_kp = np.full(len(S.kp_body), w_mid)
        w_kp[tr] = w_tip * np.array(TIP_W)
        pairs = []
        proj = [np.eye(3)] * len(S.kp_body)
        if cam is not None:
            proj = []
            for k in range(len(S.kp_body)):
                u = kp_t[k] - cam
                u = u / max(np.linalg.norm(u), 1e-6)
                proj.append(np.eye(3) - (1 - along_ray) * np.outer(u, u))
        for r in tr[1:]:
            dh = np.linalg.norm(kp_pinch[tr[0]] - kp_pinch[r])
            if dh < 2 * PINCH_NEAR:
                pairs.append((r, w_pinch * float(np.clip(2 - dh / PINCH_NEAR, 0, 1))))
        for _ in range(iters):
            rm.forward()
            cur = _robot_kp(rm, S)
            rows_J, rows_e = [], []
            Jk = []
            for k, b in enumerate(S.kp_body):
                jp, _ = rm.jac(b)
                Jk.append(jp[:, dofs])
                rows_J.append(w_kp[k] * proj[k] @ Jk[-1])
                rows_e.append(w_kp[k] * proj[k] @ (kp_t[k] - cur[k]))
            for r, w in pairs:  # relative thumb -> finger vector
                rows_J.append(w * (Jk[r] - Jk[tr[0]]))
                rows_e.append(w * ((kp_pinch[r] - kp_pinch[tr[0]]) - (cur[r] - cur[tr[0]])))
            p, R = S.frame_pose(rm)
            jp, _ = rm.jac(S.frame_body["wrist"])
            _, jr = rm.jac(S.palm)
            rows_J += [w_wrist * jp[:, dofs], w_rot * jr[:, dofs]]
            rows_e += [w_wrist * (p_t - p), w_rot * rot_log(R_t @ R.T)]
            J, e = np.vstack(rows_J), np.concatenate(rows_e)
            if np.abs(e).max() < 3e-4:
                break
            dq = _dls_limits(J, e, lam, q, lim)
            q = np.clip(q + np.clip(dq, -0.2, 0.2), lim[:, 0], lim[:, 1])
            rm.set(names, q)
        rm.forward()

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
            dq = _dls_limits(W[:, None] * J, W * e, lam, q, S.hand_lim)
            dq = np.clip(dq, -0.3, 0.3)
            q = np.clip(q + dq, S.hand_lim[:, 0], S.hand_lim[:, 1])
            rm.set(S.hand, q)
        rm.forward()
        o = rm.pos(S.frame_body["wrist"])
        R = rm.rot(S.palm) @ S.C
        cur = np.array([R.T @ (rm.data.xpos[b] - o) for b in S.kp_body])
        tips = [i for i, k in enumerate(S.kp_idx) if k in FINGER_W]
        return float(np.linalg.norm(local_t[tips] - cur[tips], axis=1).mean())


TIP_K = [4, 8, 12, 16, 20]          # thumb, index, middle, ring, little fingertips (MediaPipe ids)
TIP_W = [1.2, 1.0, 1.0, 0.6, 0.3]   # contact priority: thumb, index, middle first (the DG-5F little finger sits
                                    # lower on the palm than a human one and often cannot reach the same point)
PINCH_NEAR = 0.04                   # thumb-to-fingertip distance (robot-scaled metres) treated as a touch


def _kp_rows(S, ks):
    return [int(np.nonzero(S.kp_idx == k)[0][0]) for k in ks]


def _robot_kp(rm, S):
    return np.array([rm.data.xpos[b] for b in S.kp_body])


def contact_metrics(rm, S, kp_t):
    """kp_t: (15,3) world targets (DG5F_KEYPOINTS order). Returns (mean fingertip error, mean pinch-distance error
    over thumb-finger pairs that touch in the human hand (nan if none), number of touching pairs)."""
    cur = _robot_kp(rm, S)
    tr = _kp_rows(S, TIP_K)
    tip = float(np.linalg.norm(cur[tr] - kp_t[tr], axis=1).mean())
    errs = []
    for r in tr[1:]:
        dh = np.linalg.norm(kp_t[tr[0]] - kp_t[r])
        if dh < PINCH_NEAR:
            errs.append(abs(np.linalg.norm(cur[tr[0]] - cur[r]) - dh))
    return tip, (float(np.mean(errs)) if errs else np.nan), len(errs)


def human_targets(P, scale):
    """P: (21,3) human keypoints in the robot world frame. Returns (wrist, R_hand, local finger targets)."""
    R = hand_frame(P[0], P[5], P[9], P[13])
    local = (P[[k for k, _ in DG5F_KEYPOINTS]] - P[0]) @ R * scale
    return P[0], R, local


REST = {"right_arm_1": -0.15, "left_arm_1": 0.15}


FINGER_BASE = {1: 1, 2: 5, 3: 9, 4: 13, 5: 17}   # human landmark at the robot's flexion base (_2) of each finger


def human_finger_len(P, valid):
    """Median base->tip chain length of each finger, (N,21,3) world points -> {finger: metres}."""
    V = P[valid]
    return {f: float(np.median(sum(np.linalg.norm(V[:, b + j + 1] - V[:, b + j], axis=1) for j in range(3))))
            for f, b in FINGER_BASE.items()}


def pose_targets(S, P, p, R, hlen):
    """Keypoint targets that copy the shape of each human finger: the finger, relative to its own base and scaled by
    robot finger length / human finger length, is re-attached at the robot finger's base (hand frame)."""
    out = np.zeros((len(S.kp_body), 3))
    for f, b in FINGER_BASE.items():
        sf = S.finger_len[f] / max(hlen[f], 1e-3)
        for j in range(3):
            k = b + j + 1
            row = int(np.nonzero(S.kp_idx == k)[0][0])
            loc = S.finger_base[f] + ((P[k] - P[b]) @ R) * sf
            out[row] = p + R @ loc
    return out


def pose_angle(rm, S, P, R_h):
    """Mean angle (rad) between corresponding finger bones of the human (P, hand frame R_h) and the robot."""
    Rr = S.robot_frame(rm)
    pre = S.prefix
    angs = []
    for f, b in FINGER_BASE.items():
        rb = [rm.pos(rm.body(f"{pre}l_dg_{f}_{k}")) for k in (2, 3, 4)] + [rm.pos(rm.body(f"{pre}l_dg_{f}_tip"))]
        for j in range(3):
            hv = (P[b + j + 1] - P[b + j]) @ R_h
            rv = (rb[j + 1] - rb[j]) @ Rr
            c = hv @ rv / max(np.linalg.norm(hv) * np.linalg.norm(rv), 1e-9)
            angs.append(np.arccos(np.clip(c, -1, 1)))
    return float(np.mean(angs))


def screen_err(rm, S, kp_t, cam, fx):
    """Mean fingertip error on the image (pixels): distance across the camera ray / depth * fx."""
    cur = _robot_kp(rm, S)
    errs = []
    for r in _kp_rows(S, TIP_K):
        u = kp_t[r] - cam
        z = np.linalg.norm(u)
        u = u / max(z, 1e-6)
        d = cur[r] - kp_t[r]
        errs.append(np.linalg.norm(d - (d @ u) * u) / max(z, 1e-3) * fx)
    return float(np.mean(errs))


def contact_targets(p, R, loc):
    """World positions of the scaled human finger keypoints (wrist + hand frame)."""
    return p + loc @ R.T


METRICS = ("pos", "rot", "tip", "tip_abs", "pinch", "touch", "tip_px", "pose")


def _record(rm, S, i, tg, err, fx):
    p, R = tg["p"], tg["R"]
    pp, RR = S.frame_pose(rm)
    err["pos"][i] = float(np.linalg.norm(p - pp))
    err["rot"][i] = float(np.linalg.norm(rot_log(R @ RR.T)))
    err["tip_abs"][i], err["pinch"][i], err["touch"][i] = contact_metrics(rm, S, tg["kp_c"])
    if tg["cam"] is not None and fx:
        err["tip_px"][i] = screen_err(rm, S, tg["kp_c"], tg["cam"], fx)
    err["pose"][i] = pose_angle(rm, S, tg["P"], R)


def solve_sequence(rm: RobotModel, P_world: dict, valid: dict, progress=None, rest_unused=True, contact=True,
                   smooth_win=9, pose_weight=0.0, cams=None, fx=None, screen_align=True, vmax=None):
    """P_world: side -> (N,21,3) keypoints in the robot base frame; valid: side -> (N,) bool.
    pose_weight 0..1: 0 = fingertips go where the human fingertips are; 1 = each robot finger copies the shape of the
    human finger (length-normalised, from its own base). Thumb-to-finger touches are kept either way.
    cams: (N,3) camera centres in the world; with screen_align the fit is weighted towards the image (errors along
    the camera ray count less). fx: focal length in pixels, for the on-screen fingertip error.
    vmax: (len(names),) largest joint step per frame (URDF velocity limit / fps); the trajectory is made to respect
    it, then the fingertips are pulled back onto their targets within that budget.

    Returns dict with q (N, len(state_joints)), names, per-side errors.
    """
    rt = Retargeter(rm)
    names = rm.spec.state_joints
    n = len(next(iter(valid.values())))
    rm.reset()
    for s, S in rt.sides.items():
        if rest_unused and not valid.get(s, np.zeros(n, bool)).any():
            rm.set(S.arm, [REST.get(j, 0.0) for j in S.arm])
    scales, hlen = {}, {}
    for s, S in rt.sides.items():
        v = valid.get(s)
        if v is not None and v.any():
            hs = np.linalg.norm(P_world[s][v, 9] - P_world[s][v, 0], axis=1)
            scales[s] = S.size / max(float(np.median(hs)), 1e-3)
            hlen[s] = human_finger_len(P_world[s], v)
    qs = np.zeros((n, len(names)))
    err = {s: {k: np.full(n, np.nan) for k in METRICS} for s in rt.sides}
    targets = {s: {} for s in rt.sides}
    for s, S in rt.sides.items():  # seed: solve the first valid frame with more iterations
        v = valid.get(s)
        if v is not None and v.any():
            i0 = int(np.argmax(v))
            p, R, loc = human_targets(P_world[s][i0], scales[s])
            for _ in range(3):
                rt.solve_arm(s, p, R, iters=200)
            rt.solve_fingers(s, loc, iters=150)
    w = float(np.clip(pose_weight, 0, 1))
    for i in range(n):
        for s in rt.sides:
            v = valid.get(s)
            if v is None or not v[i]:
                continue
            S = rt.sides[s]
            P = P_world[s][i]
            p, R, loc = human_targets(P, scales[s])
            ep, er = rt.solve_arm(s, p, R)
            et = rt.solve_fingers(s, loc)
            kp_c = contact_targets(p, R, loc)
            kp_t = kp_c if w == 0 else (1 - w) * kp_c + w * pose_targets(S, P, p, R, hlen[s])
            cam = None if cams is None else np.asarray(cams[i])
            tg = targets[s][i] = {"p": p, "R": R, "kp_t": kp_t, "kp_c": kp_c, "P": P, "cam": cam}
            if contact:
                rt.solve_contact(s, p, R, kp_t, kp_pinch=kp_c, cam=cam if screen_align else None)
            err[s]["tip"][i] = et
            _record(rm, S, i, tg, err[s], fx)
            if not contact:
                err[s]["pos"][i], err[s]["rot"][i] = ep, er
        qs[i] = rm.get(names)
        if progress and (i % 10 == 0 or i == n - 1):
            progress((i + 1) / n)
    if contact and smooth_win and smooth_win >= 5 and n > smooth_win:
        qs = _smooth_and_refine(rt, qs, names, targets, err, smooth_win, fx, screen_align)
    if vmax is not None:
        qs = _speed_limit_and_refine(rt, qs, names, targets, err, np.asarray(vmax, float), fx, screen_align)
    return {"q": qs, "names": names, "err": err, "scales": scales}


def _smooth_and_refine(rt, qs, names, targets, err, win, fx=None, screen_align=True, iters=3):
    """Second pass against MediaPipe jitter: smooth every joint over time (Savitzky-Golay, `win` frames), then a few
    contact iterations per frame from the smoothed pose pull the fingertips back onto their targets. On the test
    clips this halves joint acceleration at the same fingertip error."""
    from scipy.signal import savgol_filter

    rm = rt.rm
    qs = savgol_filter(qs, win | 1, 2, axis=0)
    for s, S in rt.sides.items():
        cols = [names.index(j) for j in S.arm + S.hand]
        for i, tg in targets[s].items():
            rm.set(names, qs[i])
            rt.solve_contact(s, tg["p"], tg["R"], tg["kp_t"], iters=iters, kp_pinch=tg["kp_c"],
                             cam=tg["cam"] if screen_align else None)
            qs[i, cols] = rm.get(S.arm + S.hand)
            _record(rm, S, i, tg, err[s], fx)
    return qs


def limit_speed(qs, vmax):
    """Make every joint step at most vmax per frame. The mean of a forward pass (the robot arrives late) and a
    backward pass (it leaves early) is centred on the original motion and still respects the limit."""
    n = len(qs)
    f, b = qs.copy(), qs.copy()
    for i in range(1, n):
        f[i] = f[i - 1] + np.clip(qs[i] - f[i - 1], -vmax, vmax)
    for i in range(n - 2, -1, -1):
        b[i] = b[i + 1] + np.clip(qs[i] - b[i + 1], -vmax, vmax)
    return (f + b) / 2


def _speed_limit_and_refine(rt, qs, names, targets, err, vmax, fx=None, screen_align=True, rounds=2):
    """Physical speed: limit joint speeds, let the fingertips catch up within one frame's speed budget, repeat."""
    rm = rt.rm
    for _ in range(rounds):
        qs = limit_speed(qs, vmax)
        prev = qs.copy()
        for s, S in rt.sides.items():
            cols = [names.index(j) for j in S.arm + S.hand]
            for i, tg in targets[s].items():
                rm.set(names, qs[i])
                rt.solve_contact(s, tg["p"], tg["R"], tg["kp_t"], iters=2, kp_pinch=tg["kp_c"],
                                 cam=tg["cam"] if screen_align else None)
                qs[i, cols] = np.clip(rm.get(S.arm + S.hand), prev[i, cols] - vmax[cols], prev[i, cols] + vmax[cols])
    qs = limit_speed(qs, vmax)
    for s, S in rt.sides.items():
        for i, tg in targets[s].items():
            rm.set(names, qs[i])
            rm.forward()
            _record(rm, S, i, tg, err[s], fx)
    return qs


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
