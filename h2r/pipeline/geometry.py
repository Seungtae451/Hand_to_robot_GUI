"""Small geometry helpers: rotations, hand lifting to 3D, hand frames, smoothing."""
from __future__ import annotations

import numpy as np


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def make_T(R=None, t=None):
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if t is not None:
        T[:3, 3] = t
    return T


def inv_T(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def apply_T(T, p):
    p = np.asarray(p, dtype=float)
    return p @ T[:3, :3].T + T[:3, 3]


def rot_log(R):
    """Rotation matrix -> rotation vector."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    a = np.arccos(c)
    if a < 1e-7:
        return np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / 2
    if a > np.pi - 1e-5:
        # near pi: use the symmetric part
        w, v = np.linalg.eigh((R + np.eye(3)) / 2)
        axis = v[:, np.argmax(w)]
        return axis * a
    return a / (2 * np.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def rot_exp(w):
    a = np.linalg.norm(w)
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * Kx + (1 - np.cos(a)) * Kx @ Kx


def camera_K(width, height, hfov_deg=None, fx=None, fy=None, cx=None, cy=None):
    if fx is None:
        fx = width / (2 * np.tan(np.radians(hfov_deg or 65.0) / 2))
    fy = fy or fx
    return np.array([[fx, 0, width / 2 if cx is None else cx], [0, fy, height / 2 if cy is None else cy], [0, 0, 1.0]])


def lift_hand(px, world, K, depth_hint=None):
    """Place MediaPipe world landmarks (metres, hand-centred, camera-aligned) in the camera frame.

    Solves the translation t so that (world + t) projects onto the 2D landmarks px (21x2, pixels):
        (u - cx)/fx * (Z + tz) = X + tx   ->  tx - a*tz = a*Z - X   (same for y)
    The metric size comes from MediaPipe's hand model, so depth is only as good as the person's hand size matches
    the average hand. depth_hint (metres) optionally rescales the hand so its wrist sits at that depth.
    Returns 21x3 points in the camera frame (OpenCV: x right, y down, z forward).
    """
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    a = (px[:, 0] - cx) / fx
    b = (px[:, 1] - cy) / fy
    X, Y, Z = world[:, 0], world[:, 1], world[:, 2]
    n = len(px)
    A = np.zeros((2 * n, 3))
    rhs = np.zeros(2 * n)
    A[:n, 0] = 1
    A[:n, 2] = -a
    rhs[:n] = a * Z - X
    A[n:, 1] = 1
    A[n:, 2] = -b
    rhs[n:] = b * Z - Y
    t, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    P = world + t
    if depth_hint is not None and np.isfinite(depth_hint) and depth_hint > 0.05 and P[0, 2] > 0.05:
        P = P * (depth_hint / P[0, 2])
    return P


def hand_frame(wrist, index_mcp, middle_mcp, ring_mcp):
    """Hand frame: x from wrist to middle knuckle, z = palm normal, origin at the wrist.

    Works for points of shape (3,) or (N,3). The same formula is used for the human and the robot hand, so the
    robot's palm can be given the human's orientation by matching these frames.
    """
    x = middle_mcp - wrist
    x = x / np.linalg.norm(x, axis=-1, keepdims=True)
    z = np.cross(index_mcp - wrist, ring_mcp - wrist)
    z = z - (z * x).sum(-1, keepdims=True) * x
    z = z / np.linalg.norm(z, axis=-1, keepdims=True)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=-1)


def fill_gaps(valid, values, max_gap):
    """Linear interpolation over gaps of at most max_gap frames. Returns (values, valid)."""
    values = values.copy()
    valid = valid.copy()
    idx = np.nonzero(valid)[0]
    if len(idx) == 0:
        return values, valid
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            for k in range(a + 1, b):
                w = (k - a) / (b - a)
                values[k] = (1 - w) * values[a] + w * values[b]
                valid[k] = True
    return values, valid


def smooth(values, valid, window):
    """Savitzky-Golay smoothing on each valid run (window in frames, odd)."""
    from scipy.signal import savgol_filter

    out = values.copy()
    if window < 5:
        return out
    n = len(valid)
    i = 0
    while i < n:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n and valid[j]:
            j += 1
        seg = values[i:j]
        w = min(window, (j - i) if (j - i) % 2 else (j - i) - 1)
        if w >= 5:
            out[i:j] = savgol_filter(seg, w, 2, axis=0)
        i = j
    return out
