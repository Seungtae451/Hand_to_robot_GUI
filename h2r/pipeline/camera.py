"""Camera intrinsics, camera trajectory and where the camera sits relative to the robot.

World frame = robot base frame (x forward, y left, z up, floor at z=0). The robot stands where the person was.
Placement presets (all adjustable in the GUI):
- front : fixed camera on the far side of the table, looking back at the person (robot).
- head  : camera on the person's head = the robot's head camera.
- behind: fixed camera above and behind the person, looking over the shoulder.
Camera motion (head-mounted) needs per-frame camera poses; without a pose estimator the camera is treated as fixed.
"""
from __future__ import annotations

import numpy as np

from .geometry import make_T, rot_z

PRESETS = {
    # position (m) in the robot frame, yaw (deg, 0 = looking along +x), pitch down (deg)
    "front": {"pos": [1.25, 0.0, 1.35], "yaw": 180.0, "pitch": 35.0, "label": "책상 맞은편 고정 카메라"},
    "head": {"pos": None, "yaw": 0.0, "pitch": 50.0, "label": "머리 착용 카메라 (1인칭)"},
    "behind": {"pos": [-0.25, 0.0, 1.75], "yaw": 0.0, "pitch": 50.0, "label": "어깨 너머 고정 카메라"},
}
HEAD_OFFSET = np.array([0.08, 0.0, 0.06])  # from link_head_2 origin; adjust to the real head camera
WORKSPACE = np.array([0.45, 0.0, 1.05])   # where the hands' median position is put for fixed cameras (robot frame)


def look(pos, yaw_deg, pitch_deg):
    """OpenCV camera pose (x right, y down, z forward) at pos, looking along yaw, tilted down by pitch."""
    yaw, pitch = np.radians(yaw_deg), np.radians(pitch_deg)
    f = rot_z(yaw) @ np.array([np.cos(pitch), 0.0, -np.sin(pitch)])
    x = np.cross(f, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(f, x)
    return make_T(np.stack([x, y, f], axis=1), np.asarray(pos, dtype=float))


def initial_pose(rm, preset="front", pos=None, yaw=None, pitch=None):
    p = PRESETS[preset]
    if pos is None:
        pos = p["pos"]
        if pos is None:  # head camera: from the robot's head link at the home pose
            rm.reset()
            pos = rm.pos("link_head_2") + rm.rot("link_head_2") @ HEAD_OFFSET
    return look(pos, p["yaw"] if yaw is None else yaw, p["pitch"] if pitch is None else pitch)


def center_on_hands(T, hand_cam_points):
    """Fixed cameras: keep the preset's view direction, move the camera so the median hand position lands in the
    robot's comfortable workspace. The real distance between camera and person is unknown, the hands are not."""
    if len(hand_cam_points) == 0:
        return T
    T = T.copy()
    T[:3, 3] = WORKSPACE - T[:3, :3] @ np.median(hand_cam_points, axis=0)
    return T


def fixed_trajectory(n):
    return np.repeat(np.eye(4)[None], n, axis=0)
