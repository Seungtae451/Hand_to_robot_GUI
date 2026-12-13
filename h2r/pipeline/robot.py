"""Robot model: URDF -> MuJoCo model with colours, hand keypoint sites and a video camera.

The URDF (robots/rby1_dg5f/rby1_dg5f.urdf, from the Real_to_sim repository) is converted once into a cache folder:
- every visual mesh (.dae/.stl) is split into its coloured parts and written as .obj (MuJoCo cannot read .dae);
- the non-standard <capsule> collision shapes of the RB-Y1 URDF are dropped (collisions are not used here);
- fixed links are kept as bodies (fusestatic off), so hand links such as rl_dg_palm and rl_dg_2_tip exist.
At load time a camera "video_cam" is added to the world; its pose and intrinsics are set per frame.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROBOTS = ROOT / "robots"
CACHE = ROOT / "cache" / "robots"

# MediaPipe 21-point hand indices.
WRIST = 0
MCP = {"thumb": 1, "index": 5, "middle": 9, "ring": 13, "pinky": 17}
TIP = {"thumb": 4, "index": 8, "middle": 12, "ring": 16, "pinky": 20}

# Human keypoint -> robot body, per side prefix ("r" or "l"). DG-5F finger 1 = thumb ... 5 = pinky.
# Body origins are joint centres; *_tip are the fixed fingertip frames of the DG-5F URDF.
DG5F_KEYPOINTS = [
    (2, "{p}l_dg_1_3"), (3, "{p}l_dg_1_4"), (4, "{p}l_dg_1_tip"),
    (6, "{p}l_dg_2_3"), (7, "{p}l_dg_2_4"), (8, "{p}l_dg_2_tip"),
    (10, "{p}l_dg_3_3"), (11, "{p}l_dg_3_4"), (12, "{p}l_dg_3_tip"),
    (14, "{p}l_dg_4_3"), (15, "{p}l_dg_4_4"), (16, "{p}l_dg_4_tip"),
    (18, "{p}l_dg_5_3"), (19, "{p}l_dg_5_4"), (20, "{p}l_dg_5_tip"),
]
# Points that define the hand frame (same formula for human and robot, see geometry.hand_frame).
DG5F_FRAME = {"wrist": "{p}l_dg_base", "index": "{p}l_dg_2_1", "middle": "{p}l_dg_3_1", "ring": "{p}l_dg_4_1"}


@dataclass
class RobotSpec:
    id: str
    label: str
    urdf: Path
    arms: dict = field(default_factory=dict)       # side -> {"joints": [...], "hand_joints": regex, "prefix": "r"}
    torso_joints: list = field(default_factory=list)
    head_joints: list = field(default_factory=list)
    home: dict = field(default_factory=dict)
    head_camera_body: str = "link_head_2"
    state_joints: list = field(default_factory=list)


def load_spec(robot_id: str = "rby1_dg5f") -> RobotSpec:
    d = ROBOTS / robot_id
    meta = json.loads((d / "robot.json").read_text())
    spec = meta["spec"]
    arms = {}
    for side, a in spec["arms"].items():
        arms[side] = {"joints": a["ik_joints"], "hand_joints": a["ee"]["joints"], "prefix": side[0]}
    urdf_text = (d / meta["urdf"]).read_text()
    joints = re.findall(r'<joint name="([^"]+)" type="(revolute|continuous|prismatic)"', urdf_text)
    names = [j for j, _ in joints]
    torso = [n for n in names if n.startswith("torso_")]
    head = [n for n in names if n.startswith("head_")]
    state = []
    for side in ("right", "left"):
        if side in arms:
            state += arms[side]["joints"] + [n for n in names if re.match(arms[side]["hand_joints"], n)]
    return RobotSpec(id=robot_id, label=meta.get("label", robot_id), urdf=d / meta["urdf"], arms=arms,
                     torso_joints=torso, head_joints=head, home=spec.get("home", {}), state_joints=state)


def _digest(urdf: Path) -> str:
    h = hashlib.sha1(urdf.read_bytes())
    h.update(b"v3")
    return h.hexdigest()[:12]


def convert(spec: RobotSpec, force: bool = False) -> Path:
    """Write cache/robots/<id>-<hash>/robot.urdf with .obj meshes; return its path."""
    import trimesh
    from lxml import etree

    out = CACHE / f"{spec.id}-{_digest(spec.urdf)}"
    target = out / "robot.urdf"
    if target.is_file() and not force:
        return target
    (out / "meshes").mkdir(parents=True, exist_ok=True)
    base = spec.urdf.parent
    tree = etree.parse(str(spec.urdf))
    root = tree.getroot()
    for col in list(root.iter("collision")):
        col.getparent().remove(col)
    done: dict[str, list] = {}
    for vis in list(root.iter("visual")):
        mesh = vis.find("geometry/mesh")
        if mesh is None:
            continue
        src = (base / mesh.get("filename")).resolve()
        key = re.sub(r"[^A-Za-z0-9_]", "_", str(src.relative_to(ROBOTS)).rsplit(".", 1)[0])
        if key not in done:
            parts = []
            loaded = trimesh.load(str(src))
            geoms = loaded.dump() if isinstance(loaded, trimesh.Scene) else [loaded]
            for i, g in enumerate(geoms):
                if len(g.faces) == 0:
                    continue
                rgba = [0.75, 0.75, 0.75, 1.0]
                mat = getattr(g.visual, "material", None)
                col = getattr(mat, "main_color", None) if mat is not None else None
                if col is None and getattr(g.visual, "kind", None) == "face":
                    col = np.asarray(g.visual.face_colors).mean(0)
                if col is not None:
                    rgba = [round(float(c) / 255.0, 3) for c in col[:4]]
                name = f"{key}_{i}.obj"
                trimesh.Trimesh(g.vertices, g.faces, process=False).export(str(out / "meshes" / name))
                parts.append((name, rgba))
            done[key] = parts
        parts = done[key]
        scale = mesh.get("scale")
        parent = vis.getparent()
        idx = parent.index(vis)
        origin = vis.find("origin")
        urdf_mat = vis.find("material/color")
        parent.remove(vis)
        for j, (name, rgba) in enumerate(parts):
            v = etree.Element("visual")
            if origin is not None:
                v.append(etree.fromstring(etree.tostring(origin)))
            g = etree.SubElement(v, "geometry")
            m = etree.SubElement(g, "mesh", filename=name)
            if scale:
                m.set("scale", scale)
            if len(parts) == 1 and urdf_mat is not None and urdf_mat.get("rgba"):
                rgba = [float(x) for x in urdf_mat.get("rgba").split()]
            mt = etree.SubElement(v, "material", name=f"{name[:-4]}_m{j}")
            etree.SubElement(mt, "color", rgba=" ".join(str(x) for x in rgba))
            parent.insert(idx + j, v)
    for old in root.findall("mujoco"):
        root.remove(old)
    mj = etree.SubElement(root, "mujoco")
    etree.SubElement(mj, "compiler", meshdir="meshes", balanceinertia="true", discardvisual="false",
                     fusestatic="false", strippath="false")
    tree.write(str(target), pretty_print=True)
    return target


class RobotModel:
    """MuJoCo model of the robot plus helpers for IK and rendering."""

    def __init__(self, spec: RobotSpec | None = None, width: int = 640, height: int = 480):
        import mujoco

        self.mj = mujoco
        self.spec = spec or load_spec()
        urdf = convert(self.spec)
        s = mujoco.MjSpec.from_file(str(urdf))
        s.compiler.fusestatic = False
        for msh in s.meshes:  # visual meshes only: thin parts (DG-5F-S base) have no volume, mass comes from the URDF
            msh.inertia = mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL
        # Light and camera. The camera intrinsics are set from the video (set_camera).
        s.worldbody.add_light(pos=[0, 0, 3], dir=[0, 0, -1], diffuse=[0.6, 0.6, 0.6], specular=[0.2, 0.2, 0.2])
        s.worldbody.add_light(pos=[2, 0, 2], dir=[-1, 0, -0.6], diffuse=[0.4, 0.4, 0.4], specular=[0.1, 0.1, 0.1])
        s.worldbody.add_camera(name="video_cam", pos=[2, 0, 1.2])
        s.visual.global_.offwidth = max(width, 640)
        s.visual.global_.offheight = max(height, 480)
        s.visual.headlight.ambient = [0.35, 0.35, 0.35]
        s.visual.headlight.diffuse = [0.45, 0.45, 0.45]
        self.mjspec = s
        self.model = s.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "video_cam")
        self.jid = {m.joint(i).name: i for i in range(m.njnt)}
        self.qadr = {n: int(m.jnt_qposadr[i]) for n, i in self.jid.items()}
        self.dadr = {n: int(m.jnt_dofadr[i]) for n, i in self.jid.items()}
        self.body = lambda name: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)
        self.reset()

    # ---- state
    def reset(self):
        self.data.qpos[:] = 0
        for n, v in self.spec.home.items():
            if n in self.qadr:
                self.data.qpos[self.qadr[n]] = v
        self.forward()

    def forward(self):
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)
        self.mj.mj_camlight(self.model, self.data)

    def get(self, names):
        return np.array([self.data.qpos[self.qadr[n]] for n in names])

    def set(self, names, values):
        for n, v in zip(names, values):
            self.data.qpos[self.qadr[n]] = v

    def limits(self, names):
        r = np.array([self.model.jnt_range[self.jid[n]] for n in names], dtype=float)
        lim = np.array([self.model.jnt_limited[self.jid[n]] for n in names], dtype=bool)
        r[~lim] = [-np.pi, np.pi]
        return r

    def hand_joints(self, side):
        rx = re.compile(self.spec.arms[side]["hand_joints"])
        return [n for n in self.jid if rx.match(n)]

    def pos(self, body):
        return self.data.xpos[self.body(body) if isinstance(body, str) else body].copy()

    def rot(self, body):
        return self.data.xmat[self.body(body) if isinstance(body, str) else body].reshape(3, 3).copy()

    def jac(self, body, point=None):
        b = self.body(body) if isinstance(body, str) else body
        jp = np.zeros((3, self.model.nv))
        jr = np.zeros((3, self.model.nv))
        p = self.data.xpos[b] if point is None else point
        self.mj.mj_jac(self.model, self.data, jp, jr, p, b)
        return jp, jr

    # ---- camera
    def set_camera(self, T_world_cam: np.ndarray, K: np.ndarray, width: int, height: int):
        """Place video_cam with an OpenCV-style pose (x right, y down, z forward) and pinhole intrinsics."""
        m = self.model
        R = T_world_cam[:3, :3] @ np.diag([1.0, -1.0, -1.0])  # MuJoCo cameras look along -z with y up
        q = np.zeros(4)
        self.mj.mju_mat2Quat(q, R.reshape(-1))
        m.cam_pos[self.cam_id] = T_world_cam[:3, 3]
        m.cam_quat[self.cam_id] = q
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        m.cam_fovy[self.cam_id] = np.degrees(2 * np.arctan(height / (2 * fy)))
        # Sensor-based intrinsics (MuJoCo >= 3.0): sensorsize in pixels, focal in pixels, principal offset.
        m.cam_sensorsize[self.cam_id] = [width, height]
        # Principal point offsets as measured with MuJoCo 3.x/4.x rendering: +x shifts the image left, +y up.
        m.cam_intrinsic[self.cam_id] = [fx, fy, width / 2.0 - cx, height / 2.0 - cy]
        m.cam_resolution[self.cam_id] = [width, height]
        self.forward()
