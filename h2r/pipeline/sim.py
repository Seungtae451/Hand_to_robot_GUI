"""Third-person simulation view of the whole robot following the human, plus physical plausibility checks.

The robot (RB-Y1 + DG-5F-M or -S from the URDF, real size, base on the floor) is shown with the joint trajectory found by
the retarget stage, from a fixed 3/4 front camera, on a floor with a table top at the height where the hands work.
The video camera is drawn as a frustum so you can see where the human's view sits on the robot.

Checks (no physics engine stepping, the trajectory is kinematic):
- joint limits: frames where an arm joint is within 1 degree of its limit
- joint speed: peak |dq/dt| against the URDF <limit velocity>
- self collision: arm/hand geometry touching the torso, head, base or the other arm (mesh convex hulls; pairs that
  already touch in the home pose are ignored, finger-finger contact is allowed)
- table: fingertips going more than 2 cm below the estimated table top
"""
from __future__ import annotations

import re

import numpy as np

from .robot import convert

SIM_W, SIM_H = 640, 480
VIEWS = {  # eye, target (robot faces +x, left is +y)
    "back": ([-0.7, -1.5, 1.8], [0.3, 0.0, 0.62]),       # behind the right shoulder: hands, table and whole body
    "front": ([1.7, -1.5, 1.5], [0.3, 0.0, 0.65]),
    "side": ([0.45, -2.6, 1.3], [0.35, 0.0, 0.8]),
}
EYE, TARGET = (np.array(v) for v in VIEWS["back"])
FONTS = ["/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
         "/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "C:/Windows/Fonts/malgun.ttf",
         "/System/Library/Fonts/AppleSDGothicNeo.ttc"]
TIP_BODIES = [f"{{p}}l_dg_{f}_tip" for f in range(1, 6)]


def _urdf_velocity_limits(urdf_path):
    from lxml import etree

    out = {}
    for j in etree.parse(str(urdf_path)).getroot().iter("joint"):
        lim = j.find("limit")
        if lim is not None and lim.get("velocity"):
            out[j.get("name")] = float(lim.get("velocity"))
    return out


def _flat_meshes(s, base):
    """Names of meshes whose vertices all lie in one plane (MuJoCo cannot build their convex hull)."""
    import trimesh

    flat = set()
    for msh in s.meshes:
        f = base / s.compiler.meshdir / msh.file if s.compiler.meshdir else base / msh.file
        try:
            v = np.asarray(trimesh.load(str(f), process=False).vertices)
        except Exception:  # noqa: BLE001
            continue
        if len(v) < 4 or np.linalg.svd(v - v.mean(0), compute_uv=False)[-1] < 1e-6 * max(1.0, len(v)) ** 0.5:
            flat.add(msh.name)
    return flat


class SimView:
    def __init__(self, spec, width=SIM_W, height=SIM_H, view="back"):
        import mujoco

        self.mj = mujoco
        self.spec = spec
        urdf = convert(spec)
        self.vel_lim = _urdf_velocity_limits(spec.urdf)
        s = mujoco.MjSpec.from_file(str(urdf))
        s.compiler.fusestatic = False
        for msh in s.meshes:  # visual meshes only: thin parts (DG-5F-S base) have no volume, mass comes from the URDF
            msh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        s.visual.global_.offwidth = max(width, 640)
        s.visual.global_.offheight = max(height, 480)
        s.visual.headlight.ambient = [0.4, 0.4, 0.4]
        s.visual.headlight.diffuse = [0.5, 0.5, 0.5]
        tex = s.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                            builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, rgb1=[0.86, 0.87, 0.89],
                            rgb2=[0.78, 0.79, 0.82], width=512, height=512)
        s.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                      rgb1=[0.93, 0.95, 0.98], rgb2=[0.62, 0.68, 0.76], width=256, height=256)
        mat = s.add_material(name="grid")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = tex.name
        mat.texrepeat = [8, 8]
        s.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[4, 4, 0.05], material="grid",
                             contype=0, conaffinity=0)
        s.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.3, 0.45, 0.01],
                             pos=[0.6, 0, -1], rgba=[0.72, 0.55, 0.38, 0.55], contype=0, conaffinity=0)
        s.worldbody.add_light(pos=[1.5, -1.5, 3], dir=[-0.4, 0.4, -1], diffuse=[0.5, 0.5, 0.5], castshadow=True)
        s.worldbody.add_light(pos=[-1, 1, 3], dir=[0.3, -0.3, -1], diffuse=[0.3, 0.3, 0.3], castshadow=False)
        s.worldbody.add_camera(name="view", pos=EYE.tolist())
        s.worldbody.add_camera(name="video_cam", pos=[2, 0, 1.2])
        # every robot geom takes part in the self-collision check (convex hulls of the visual meshes)
        flat = _flat_meshes(s, urdf.parent)
        for g in s.geoms:
            if g.name not in ("floor", "table") and g.meshname not in flat:
                g.contype, g.conaffinity = 1, 1
        for msh in s.meshes:  # a flat part (decal) has no convex hull: keep it visual only
            if msh.name in flat:
                msh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        self.model = s.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.jid = {m.joint(i).name: i for i in range(m.njnt)}
        self.qadr = {n: int(m.jnt_qposadr[i]) for n, i in self.jid.items()}
        self.view_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "view")
        self.vcam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "video_cam")
        self.table_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        eye, target = VIEWS.get(view, VIEWS["back"])
        self._look(np.array(eye, float), np.array(target, float))
        self.rgba0 = m.geom_rgba.copy()
        self.r = mujoco.Renderer(m, height, width)
        self.opt = mujoco.MjvOption()
        self.opt.flags[mujoco.mjtVisFlag.mjVIS_CAMERA] = 1
        self.w, self.h = width, height
        self.group = self._groups()
        self.reset()
        self.baseline = self._pairs()

    # ---- setup
    def _look(self, eye, target):
        f = target - eye
        f = f / np.linalg.norm(f)
        right = np.cross(f, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, f)
        R = np.stack([right, up, -f], axis=1)  # MuJoCo camera: x right, y up, looks along -z
        q = np.zeros(4)
        self.mj.mju_mat2Quat(q, R.reshape(-1))
        self.model.cam_pos[self.view_id] = eye
        self.model.cam_quat[self.view_id] = q
        self.model.cam_fovy[self.view_id] = 42.0

    def _groups(self):
        """Body id -> 'r_arm' / 'l_arm' / 'r_hand' / 'l_hand' / 'body' (torso, head, base, wheels)."""
        m = self.model
        out = {}
        for b in range(m.nbody):
            n = m.body(b).name
            if re.match(r"^rl_dg_|^rj_dg_", n):
                out[b] = "r_hand"
            elif re.match(r"^ll_dg_|^lj_dg_", n):
                out[b] = "l_hand"
            elif "right_arm" in n:
                out[b] = "r_arm"
            elif "left_arm" in n:
                out[b] = "l_arm"
            elif b == 0:
                out[b] = "world"
            else:
                out[b] = "body"
        return out

    def reset(self):
        self.data.qpos[:] = 0
        for n, v in self.spec.home.items():
            if n in self.qadr:
                self.data.qpos[self.qadr[n]] = v
        self.mj.mj_forward(self.model, self.data)

    def set(self, names, q):
        for n, v in zip(names, q):
            if n in self.qadr:
                self.data.qpos[self.qadr[n]] = v
        self.mj.mj_forward(self.model, self.data)

    def set_table(self, center_xy, half_xy, top_z):
        m = self.model
        m.geom_size[self.table_id] = [half_xy[0], half_xy[1], 0.015]
        m.geom_pos[self.table_id] = [center_xy[0], center_xy[1], top_z - 0.015]

    def set_video_cam(self, T_world_cam):
        R = T_world_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])
        q = np.zeros(4)
        self.mj.mju_mat2Quat(q, R.reshape(-1))
        self.model.cam_pos[self.vcam_id] = T_world_cam[:3, 3]
        self.model.cam_quat[self.vcam_id] = q

    # ---- checks
    def _pairs(self, depth=0.0):
        """Set of (group_a, group_b, body_a, body_b) for robot contacts deeper than `depth` metres."""
        m, d = self.model, self.data
        out = set()
        for c in d.contact[:d.ncon]:
            if c.dist > -depth:
                continue
            ba, bb = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            ga, gb = self.group.get(ba), self.group.get(bb)
            if "world" in (ga, gb):
                continue
            out.add((ga, gb, min(ba, bb), max(ba, bb)))
        return out

    def collisions(self, depth=0.005):
        """Robot self-contacts that matter: arm/hand vs body or vs the other side (not finger-finger, not the
        pairs that already touch at home)."""
        bad = []
        for ga, gb, ba, bb in self._pairs(depth):
            if (ga, gb, ba, bb) in self.baseline or (gb, ga, ba, bb) in self.baseline:
                continue
            gs = {ga, gb}
            if gs <= {"r_hand"} or gs <= {"l_hand"} or gs <= {"r_arm", "r_hand"} or gs <= {"l_arm", "l_hand"}:
                continue
            if gs == {"body"}:
                continue
            bad.append((self.model.body(ba).name, self.model.body(bb).name))
        return bad

    def tips(self, side_prefix):
        m = self.model
        out = []
        for t in TIP_BODIES:
            b = self.mj.mj_name2id(m, self.mj.mjtObj.mjOBJ_BODY, t.format(p=side_prefix))
            if b >= 0:
                out.append(self.data.xpos[b].copy())
        return np.array(out)

    def highlight(self, body_names, rgba=(0.95, 0.15, 0.1, 1.0)):
        """Paint the geoms of these bodies (e.g. colliding links) red until the next call."""
        m = self.model
        m.geom_rgba[:] = self.rgba0
        for n in body_names:
            b = self.mj.mj_name2id(m, self.mj.mjtObj.mjOBJ_BODY, n)
            if b >= 0:
                m.geom_rgba[m.geom_bodyid == b] = rgba

    # ---- render
    def render(self):
        self.r.update_scene(self.data, camera=self.view_id, scene_option=self.opt)
        return self.r.render().copy()

    def close(self):
        self.r.close()


def estimate_table(sv, qs, names, vside):
    """Table under the hands. vside: {"r": (N,) bool, "l": ...} frames where that hand is tracked. Top = a low
    percentile of each tracked hand's lowest fingertip; extent = where the fingertips go, in front of the body."""
    pts = []
    any_v = np.any(list(vside.values()), axis=0)
    for i in np.nonzero(any_v)[0][::3]:
        sv.set(names, qs[i])
        for p, v in vside.items():
            t = sv.tips(p)
            if len(t) and v[i]:
                pts.append(t)
    if not pts:
        return None
    top = float(np.percentile([t[:, 2].min() for t in pts], 10))
    P = np.concatenate(pts)
    on = P[np.abs(P[:, 2] - top) < 0.06]           # where the fingertips work on the surface
    P = on if len(on) >= 10 else P
    lo, hi = np.percentile(P[:, :2], 2, axis=0), np.percentile(P[:, :2], 98, axis=0)
    x0 = max(0.25, lo[0] - 0.1)                      # near edge in front of the robot's body
    x1 = max(x0 + 0.45, hi[0] + 0.25)
    y0, y1 = min(-0.35, lo[1] - 0.15), max(0.35, hi[1] + 0.15)
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2]), np.array([(x1 - x0) / 2, (y1 - y0) / 2]), top


def side_by_side(left, right, height=SIM_H):
    """Resize the video frame to `height` and put the simulation on its right."""
    from PIL import Image

    h, w = left.shape[:2]
    lw = int(round(w * height / h)) // 2 * 2
    a = np.asarray(Image.fromarray(left).resize((lw, height), Image.BILINEAR))
    b = right if right.shape[0] == height else np.asarray(
        Image.fromarray(right).resize((int(right.shape[1] * height / right.shape[0]), height), Image.BILINEAR))
    sep = np.full((height, 4, 3), 30, np.uint8)
    return np.concatenate([a, sep, b], axis=1)


def head_angles(R_home, R_t):
    """Head yaw (head_0, about z) and pitch (head_1, about y, + = down) that turn the camera from its home view
    direction to the current one. Rotation matrices are OpenCV camera -> world (z = view direction)."""
    def yp(f):
        return np.arctan2(f[1], f[0]), np.arctan2(-f[2], np.hypot(f[0], f[1]))
    y0, p0 = yp(R_home[:, 2])
    y1, p1 = yp(R_t[:, 2])
    dy = (y1 - y0 + np.pi) % (2 * np.pi) - np.pi
    return float(dy), float(p1 - p0)


def _ranges(ids, fps):
    """Frame ids -> [[start s, end s], ...] of consecutive runs, for the report."""
    out = []
    for i in ids:
        if out and i == out[-1][1] + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [[round(a / fps, 2), round((b + 1) / fps, 2)] for a, b in out]


def label(img, lines, color=(30, 30, 30)):
    """Draw text lines in the top-left corner (Korean font if the system has one)."""
    from PIL import Image, ImageDraw, ImageFont

    font = None
    for f in FONTS:
        try:
            font = ImageFont.truetype(f, 16)
            break
        except OSError:
            continue
    if font is None:
        return img
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for k, (t, c) in enumerate(lines):
        d.text((10, 8 + 20 * k), t, fill=c or color, font=font)
    return np.asarray(im)


def run(job, spec, z, frames, posture=None, view="back", progress=None, log=print):
    """Render the whole-robot simulation for a retargeted job and check physical plausibility.

    z: retarget.npz contents; frames: the job's video frames (left panel). Returns (sim frames, side by side
    frames, report dict)."""
    names = [str(x) for x in z["names"]]
    title = "RB-Y1 + DG-5F-S" if spec.id == "rby1_dg5fs" else "RB-Y1 + DG-5F-M"
    q = np.asarray(z["q"])
    n = min(len(q), len(frames))
    fps = float(job.meta()["fps"]) if job is not None else 30.0
    sv = SimView(spec, view=view)
    try:
        vside = {s[0]: np.asarray(z[f"valid_{s}"])[:n] for s in ("right", "left") if f"valid_{s}" in z}
        tab = estimate_table(sv, q[:n], names, vside)
        th = (posture or {}).get("table_height")
        if tab is not None:
            center, half, top = tab
            if th is not None and top > th - 0.05:
                top = th  # the posture put the hands' working level on the real table height
            sv.set_table(center, half, top)
        else:
            top = None
        # joint limits / speed
        arm = [nm for nm in names if re.match(r"^(right|left)_arm_\d+$", nm)]
        ai = [names.index(nm) for nm in arm]
        lim = np.array([sv.model.jnt_range[sv.jid[nm]] for nm in arm])
        near = np.minimum(q[:n, ai] - lim[:, 0], lim[:, 1] - q[:n, ai]) < np.radians(1.0)
        vel = np.abs(np.gradient(q[:n], axis=0)) * fps if n > 1 else np.zeros_like(q[:n])
        vlim = np.array([sv.vel_lim.get(nm, np.inf) for nm in names])
        over = vel > vlim * 1.01
        T0 = np.asarray(z["T0"])
        traj = np.asarray(z["traj"])
        head = "head_0" in sv.qadr and job is not None and job.cfg.get("camera_preset") == "head"
        sims, sbs = [], []
        coll_frames, below_frames, worst_below = 0, 0, 0.0
        pairs, coll_ids = {}, []
        for i in range(n):
            nm, qq = list(names), list(q[i])
            if head:
                dy, dp = head_angles(T0[:3, :3], (T0 @ traj[i])[:3, :3])
                nm += ["head_0", "head_1"]
                hj = (posture or {}).get("joints", {})  # standing lean pitches the head back: keep that as zero
                qq += [dy + hj.get("head_0", 0.0), dp + hj.get("head_1", 0.0)]
            sv.set(nm, qq)
            sv.set_video_cam(T0 @ traj[i])
            bad = sv.collisions()
            if bad:
                coll_frames += 1
                coll_ids.append(i)
                for p in bad:
                    pairs[p] = pairs.get(p, 0) + 1
            low = 0.0
            if top is not None:
                c, hx = sv.model.geom_pos[sv.table_id][:2], sv.model.geom_size[sv.table_id][:2]
                for p, v in vside.items():
                    t = sv.tips(p)
                    if len(t) and v[i]:
                        t = t[np.all(np.abs(t[:, :2] - c) <= hx, axis=1)]  # only over the table top
                        if len(t):
                            low = max(low, top - float(t[:, 2].min()))
            if low > 0.02:
                below_frames += 1
                worst_below = max(worst_below, low)
            sv.highlight({b for p in bad for b in p})
            img = sv.render()
            st = []
            if bad:
                st.append((f"자기 충돌: {bad[0][0]} - {bad[0][1]}", (200, 30, 20)))
            if low > 0.02:
                st.append((f"손끝이 작업대 아래 {low * 100:.0f} cm", (200, 30, 20)))
            if near[i].any():
                st.append(("관절 한계 근처: " + ", ".join(a for a, k in zip(arm, near[i]) if k), (190, 110, 0)))
            if over[i].any():
                st.append(("관절 속도 초과", (200, 30, 20)))
            img = label(img, [(f"{title}  {i / fps:5.2f}s", None)] + st)
            sims.append(img)
            sbs.append(side_by_side(frames[i], img))
            if progress and (i % 10 == 0 or i == n - 1):
                progress((i + 1) / n)
        rep = {
            "frames": n,
            "table_top_m": None if top is None else round(float(top), 3),
            "self_collision_frames": coll_frames,
            "self_collision_ranges_s": _ranges(coll_ids, fps),
            "self_collision_pairs": {f"{a} - {b}": k for (a, b), k in sorted(pairs.items(), key=lambda x: -x[1])[:8]},
            "fingertips_below_table_frames": below_frames,
            "fingertips_below_table_max_cm": round(worst_below * 100, 1),
            "arm_joint_at_limit_frames": int(near.any(axis=1).sum()),
            "arm_joints_at_limit": {a: int(near[:, k].sum()) for k, a in enumerate(arm) if near[:, k].any()},
            "joint_speed_over_limit_frames": int(over.any(axis=1).sum()),
            "peak_speed_ratio": round(float(np.max(vel / vlim)) if np.isfinite(vlim).any() else 0.0, 2),
            "peak_speed_joint": names[int(np.unravel_index(np.argmax(vel / vlim), vel.shape)[1])] if n > 1 else None,
        }
        return sims, sbs, rep
    finally:
        sv.close()
