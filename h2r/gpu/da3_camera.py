"""Camera motion for head-mounted video with Depth Anything 3 (DA3-BASE: code and weights Apache-2.0).

DA3 estimates every key frame's camera pose (OpenCV world-to-camera) and intrinsics, up to an unknown scale.
The scale is fixed with the hands: MediaPipe gives each hand's distance in metres (from the average hand size), DA3
gives the depth at the same pixels in its own units; the median ratio converts DA3 units to metres.
Key frames are spread evenly over the clip (max_views); the other frames get interpolated poses (slerp + linear).
DA3 gets the original frames (with the hands), because the scale is read at the hand pixels; the hands cover a
small part of the image, so they barely affect the camera poses.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .. import ROOT

MODEL_DIR = ROOT / "models" / "DA3-BASE"
HF_REPO = "depth-anything/DA3-BASE"


def available():
    import importlib.util

    if importlib.util.find_spec("depth_anything_3") is None or importlib.util.find_spec("torch") is None:
        return False, "depth_anything_3/torch 미설치 (bash scripts/setup_gpu.sh)"
    from .sam2_mask import random_weights

    if not (MODEL_DIR / "config.json").is_file() and not random_weights():
        return False, f"가중치 없음: {MODEL_DIR}"
    return True, str(MODEL_DIR)


def _to44(E):
    E = np.asarray(E, dtype=np.float64)
    if E.shape[-2:] == (3, 4):
        pad = np.zeros(E.shape[:-2] + (1, 4))
        pad[..., 0, 3] = 1
        E = np.concatenate([E, pad], axis=-2)
    return E


def interpolate_poses(key_idx, T_keys, n):
    """T_keys: (k,4,4) poses at frames key_idx -> (n,4,4)."""
    from scipy.spatial.transform import Rotation, Slerp

    key_idx = np.asarray(key_idx)
    if len(key_idx) == 1:
        return np.repeat(T_keys[:1], n, axis=0)
    rots = Rotation.from_matrix(T_keys[:, :3, :3])
    slerp = Slerp(key_idx, rots)
    t = np.clip(np.arange(n), key_idx[0], key_idx[-1])
    out = np.repeat(np.eye(4)[None], n, axis=0)
    out[:, :3, :3] = slerp(t).as_matrix()
    for k in range(3):
        out[:, k, 3] = np.interp(t, key_idx, T_keys[:, k, 3])
    return out


def estimate(frames, hand_px=None, hand_depth_m=None, max_views=48, process_res=504, device=None, progress=None,
             log=print, model_dir=None):
    """frames: list of RGB uint8 (original frames, hands visible).
    hand_px: (N, k, 2) pixel positions of hand points per frame (NaN where unseen); hand_depth_m: (N, k) metres.
    Returns dict(traj=(N,4,4) T_cam0_cami in metres, K=(3,3) at frame size, scale=float, key_idx=list).
    """
    from . import shims

    shims.install()
    import torch
    from depth_anything_3.api import DepthAnything3

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    n = len(frames)
    h, w = frames[0].shape[:2]
    key = np.unique(np.linspace(0, n - 1, min(n, max_views)).round().astype(int))
    log(f"DA3-BASE ({device}): 키 프레임 {len(key)}개로 카메라 위치 추정")
    from .sam2_mask import random_weights

    if model_dir == "random" or (model_dir is None and random_weights()):  # untrained model, only for the self-check code path
        model = DepthAnything3(model_name="da3-base").to(device)
    else:
        model = DepthAnything3.from_pretrained(str(model_dir or MODEL_DIR)).to(device)
    model.eval()
    if progress:
        progress(0.2)
    pred = model.inference([frames[i] for i in key], process_res=process_res)
    if progress:
        progress(0.8)
    E = _to44(pred.extrinsics)                      # world -> camera (OpenCV)
    T_wc = np.linalg.inv(E)                          # camera -> world
    T_c0 = np.linalg.inv(T_wc[0]) @ T_wc             # relative to the first key frame
    ph, pw = pred.depth.shape[1:3]
    Ks = np.asarray(pred.intrinsics, dtype=np.float64).copy()
    Ks[:, 0, :] *= w / pw
    Ks[:, 1, :] *= h / ph
    K = np.median(Ks, axis=0)
    K[0, 1] = 0.0
    K[2] = [0, 0, 1]
    scale, samples = 1.0, []
    if hand_px is not None and hand_depth_m is not None:
        for j, i in enumerate(key):
            px, zm = hand_px[i], hand_depth_m[i]
            ok = np.isfinite(px).all(axis=1) & np.isfinite(zm) & (zm > 0.05)
            for (u, v), z in zip(px[ok], zm[ok]):
                uu, vv = int(np.clip(u * pw / w, 0, pw - 1)), int(np.clip(v * ph / h, 0, ph - 1))
                d = float(pred.depth[j, vv, uu])
                if d > 1e-6:
                    samples.append(z / d)
        if len(samples) >= 3:
            scale = float(np.median(samples))
            log(f"DA3 스케일: 손 {len(samples)}점 기준 1 단위 = {scale:.3f} m")
        else:
            log("DA3 스케일: 손 기준점이 부족해 스케일을 1로 둡니다 (카메라 이동 거리가 틀릴 수 있음).")
    T_c0[:, :3, 3] *= scale
    traj = interpolate_poses(key, T_c0, n)
    traj = np.linalg.inv(traj[0]) @ traj  # exactly identity at frame 0
    del model, pred
    if device == "cuda":
        torch.cuda.empty_cache()
    return {"traj": traj, "K": K, "scale": scale, "key_idx": key.tolist(), "samples": len(samples)}


def download():
    from huggingface_hub import snapshot_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(HF_REPO, local_dir=str(MODEL_DIR))
    return Path(MODEL_DIR)


def scene_depth(frames, clean, hand_px, hand_z, chunk=12, process_res=504, device=None, progress=None, log=print,
                model_dir=None):
    """Metric depth of the hand-free scene for every frame (for robot-behind-object occlusion).

    Each chunk sends the original frames and the matching hand-free frames to DA3 together, so both get the same
    (unknown) scale. That scale is fixed per chunk with the hand points: hand_px (N, k, 2) pixels and hand_z (N, k)
    metres in the robot's camera frame (after hand-size / ray scaling), NaN where unseen. Chunks without a hand reuse
    the last scale. Returns float32 (N, H, W) metres, or None for frames that could not be scaled.
    """
    from . import shims

    shims.install()
    import torch
    import torch.nn.functional as F
    from depth_anything_3.api import DepthAnything3

    from .sam2_mask import random_weights

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if model_dir == "random" or (model_dir is None and random_weights()):
        model = DepthAnything3(model_name="da3-base").to(device)
    else:
        model = DepthAnything3.from_pretrained(str(model_dir or MODEL_DIR)).to(device)
    model.eval()
    n = len(frames)
    h, w = frames[0].shape[:2]
    out = [None] * n
    scale = None
    log(f"DA3-BASE 깊이 ({device}): {n} 프레임, 구간 {chunk}")
    for s in range(0, n, chunk):
        idx = list(range(s, min(n, s + chunk)))
        pred = model.inference([frames[i] for i in idx] + [clean[i] for i in idx], process_res=process_res)
        d = torch.from_numpy(np.asarray(pred.depth, dtype=np.float32))[:, None]
        d = F.interpolate(d, size=(h, w), mode="bilinear", align_corners=False)[:, 0].numpy()
        d_orig, d_clean = d[:len(idx)], d[len(idx):]
        samples = []
        for j, i in enumerate(idx):
            ok = np.isfinite(hand_px[i]).all(axis=1) & np.isfinite(hand_z[i]) & (hand_z[i] > 0.05)
            for (u, v), z in zip(hand_px[i][ok], hand_z[i][ok]):
                dd = d_orig[j, int(np.clip(v, 0, h - 1)), int(np.clip(u, 0, w - 1))]
                if dd > 1e-6:
                    samples.append(z / dd)
        if len(samples) >= 3:
            scale = float(np.median(samples))
        if scale is not None:
            for j, i in enumerate(idx):
                out[i] = (d_clean[j] * scale).astype(np.float32)
        if progress:
            progress(min(1.0, (s + len(idx)) / n))
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return out
