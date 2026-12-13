"""Run the pipeline for one job folder.

    python -m h2r.pipeline.run runs/<id> [--from STAGE] [--only STAGE]

Job folder:
  config.json            settings from the GUI
  input/<video>          source video
  work/                  intermediate files (hands.npz, masks.npz, clean.mp4, retarget.npz, ...)
  output/                robot.mp4 (result), preview_*.mp4, episode.npz (state/action), summary.json
  status.json, log.txt   progress for the GUI
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

STAGES = ["ingest", "hands", "mask", "inpaint", "camera", "retarget", "render", "sim"]
LABELS = {"ingest": "영상 읽기", "hands": "손 21점 검출", "mask": "손·팔 마스크", "inpaint": "손 지우기",
          "camera": "카메라 움직임",
          "retarget": "로봇 동작 계산 (IK)", "render": "로봇 합성",
          "sim": "로봇 시뮬레이션 (전신)"}

DEFAULTS = {
    "fps": 30, "max_side": 640, "start": 0.0, "end": None, "mirrored": False, "min_conf": 0.3, "enhance": True,
    "hfov": 70.0, "fx": None, "camera_preset": "front", "camera_pos": None, "camera_yaw": None,
    "camera_pitch": None, "auto_place": True, "mask_dilate": 8, "mask_scale": 1.0,
    "max_gap_s": 0.5, "smooth_s": 0.25, "robot": "rby1_dg5f", "task": "",
    # GPU stages; "auto" = use the GPU method when its packages, weights and a CUDA GPU are present, else the CPU one
    "mask_method": "auto",      # auto | sam2 | keypoints
    "sam2_size": "base_plus",   # tiny | small | base_plus | large
    "inpaint": "auto",          # auto | vace | plate
    "vace_steps": 20, "vace_prompt": "",
    "camera_method": "auto",    # auto (DA3 for the head camera, fixed otherwise) | da3 | fixed
    "fx_source": "input",       # input (GUI field of view / fx) | da3 (DA3's focal length estimate, head camera)
    "hand_length_cm": None,     # the person's wrist-to-middle-fingertip length; None = MediaPipe's average hand
    "contact_refine": True,
    "joint_smooth_s": 0.3,
    "pose_weight": 0.0,         # 0 = fingertips where the human fingertips are, 1 = copy each finger's shape
    "screen_align": False,      # fit fingertips on the image first (errors along the camera ray count 30%)
    "occlusion": "auto",        # auto | depth | off: hide robot parts that are behind objects (DA3 depth, GPU)      # joint-space smoothing window (s) before the final fingertip pass; 0 = off     # refine arm + fingers together so fingertips and thumb pinches match the human
    "speed_limit": True,        # keep every joint under its URDF velocity limit (the robot cannot move faster)
    "sim_view": "back",         # back | front | side: camera of the whole-robot simulation panel
    "table_height": 0.85,       # real height (m) of the surface the hands work on (None = wherever the hands are)
    "posture": "stand",         # stand: legs straight, the hands are moved along their camera rays down to the table
                                # squat: the robot bends its legs (torso_1/2/3) so its hands reach the table
    "stand_lean_deg": "auto",   # stand: forward lean at the hip (torso_3), head pitched back to keep the camera view;
                                # auto = the smallest lean that brings the hands within RAY_MAX_DIST of the head camera
    "ray_scale": "auto",        # push the hands k times farther along their camera rays (pixels unchanged):
                                # auto = robot hand / human hand for the head camera, 1 otherwise; or a number
}


def _cuda():
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:  # noqa: BLE001
        return False


def choose(job, key, gpu_name, cpu_name, available, applies=True):
    """Resolve an auto / GPU / CPU option. auto uses the GPU method only with a CUDA GPU and falls back otherwise;
    an explicit GPU choice that cannot run is an error (an explicit choice without CUDA runs on the CPU, slowly)."""
    want = job.cfg[key]
    if want == cpu_name or (want == "auto" and not applies):
        return cpu_name
    ok, why = available()
    if ok and want == "auto" and not _cuda():
        ok, why = False, "CUDA GPU 없음"
    if ok:
        if not _cuda():
            job.log(f"{gpu_name}: CUDA GPU가 없어 CPU로 실행합니다 (느림).")
        return gpu_name
    if want == gpu_name:
        raise RuntimeError(f"{gpu_name}를 쓸 수 없습니다: {why}")
    job.log(f"{gpu_name} 대신 {cpu_name} 사용 ({why})")
    return cpu_name
    ok, why = available()
    if ok and (gpu_name != "vace" and gpu_name != "da3" and gpu_name != "sam2" or True):
        if want in ("auto", gpu_name):
            if gpu_name != "vace" and not _cuda():
                job.log(f"{gpu_name}: CUDA GPU가 없어 CPU로 실행합니다 (느림).")
            return gpu_name
    if want == gpu_name:
        raise RuntimeError(f"{gpu_name}를 쓸 수 없습니다: {why}")
    job.log(f"{gpu_name} 대신 {cpu_name} 사용 ({why})")
    return cpu_name


class Job:
    def __init__(self, d):
        self.d = Path(d)
        self.work = self.d / "work"
        self.out = self.d / "output"
        self.work.mkdir(parents=True, exist_ok=True)
        self.out.mkdir(parents=True, exist_ok=True)
        self.cfg = dict(DEFAULTS, **json.loads((self.d / "config.json").read_text()))
        self.status = {"state": "running", "stage": None, "progress": 0.0, "done": [], "error": None,
                       "started": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": None}
        old = self.d / "status.json"
        if old.is_file():
            try:
                self.status["done"] = json.loads(old.read_text()).get("done", [])
            except ValueError:
                pass

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.d / "log.txt", "a") as f:
            f.write(line + "\n")

    def save_status(self, **kw):
        self.status.update(kw)
        tmp = self.d / "status.json.tmp"
        tmp.write_text(json.dumps(self.status, ensure_ascii=False))
        tmp.replace(self.d / "status.json")

    def progress(self, x):
        self.save_status(progress=round(float(x), 3))

    def video(self):
        vids = sorted((self.d / "input").iterdir())
        if not vids:
            raise FileNotFoundError("input/ 폴더에 영상이 없습니다.")
        return vids[0]

    def meta(self):
        return json.loads((self.work / "meta.json").read_text())

    def frames(self):
        from .video import read_frames

        c = self.cfg
        f, _ = read_frames(self.video(), fps=c["fps"], max_side=c["max_side"], start=c["start"] or 0.0, end=c["end"])
        return f


# ---------------------------------------------------------------- stages
def st_ingest(job):
    from .geometry import camera_K
    from .video import probe, read_frames

    c = job.cfg
    info = probe(job.video())
    job.log(f"입력: {job.video().name} {info['width']}x{info['height']} {info['fps']:.2f}fps {info['duration']:.1f}s "
            f"({info['codec']})")
    frames, fps = read_frames(job.video(), fps=c["fps"], max_side=c["max_side"], start=c["start"] or 0.0, end=c["end"])
    if not frames:
        raise ValueError("영상에서 프레임을 읽지 못했습니다.")
    h, w = frames[0].shape[:2]
    K = camera_K(w, h, hfov_deg=c["hfov"], fx=(c["fx"] * w / info["width"]) if c["fx"] else None)
    meta = {"n": len(frames), "fps": fps, "width": w, "height": h, "K": K.tolist(), "source": info}
    (job.work / "meta.json").write_text(json.dumps(meta, indent=1))
    job.log(f"프레임 {len(frames)}장, {w}x{h}, {fps:g}fps, fx={K[0, 0]:.0f}px")


def st_hands(job):
    from . import hands as H
    from .video import write_video

    m = job.meta()
    frames = job.frames()
    hs = H.detect(frames, m["fps"], mirrored=job.cfg["mirrored"], min_conf=job.cfg["min_conf"],
                  enhance_contrast=job.cfg["enhance"], progress=job.progress)
    H.save(job.work / "hands.npz", hs)
    for s in ("right", "left"):
        job.log(f"{'오른손' if s == 'right' else '왼손'}: {int(hs[s]['valid'].sum())}/{m['n']} 프레임에서 검출")
    write_video(job.out / "preview_hands.mp4", [H.draw(f, hs, i) for i, f in enumerate(frames)], m["fps"])


def st_mask(job):
    from . import hands as H
    from . import mask as M
    from .video import write_video

    m = job.meta()
    frames = job.frames()
    hs = H.load(job.work / "hands.npz")
    from ..gpu import sam2_mask

    size = job.cfg["sam2_size"]
    method = choose(job, "mask_method", "sam2", "keypoints", lambda: sam2_mask.available(size))
    if method == "sam2":
        from scipy.ndimage import binary_dilation

        seg = sam2_mask.segment(frames, hs, size=size, progress=lambda x: job.progress(0.8 * x), log=job.log)
        # keep a thin keypoint mask too, so fingers that SAM2 misses are still removed
        thin = M.make_masks(frames, hs, dilate_px=2, scale=job.cfg["mask_scale"])
        d = max(1, int(job.cfg["mask_dilate"]) // 2)
        masks = [binary_dilation(a, iterations=d) | b for a, b in zip(seg, thin)]
        job.progress(1.0)
    else:
        masks = M.make_masks(frames, hs, dilate_px=job.cfg["mask_dilate"], scale=job.cfg["mask_scale"],
                             progress=job.progress)
    job.log(f"마스크 방식: {method}")
    np.savez_compressed(job.work / "masks.npz", bits=np.packbits(np.stack(masks), axis=-1),
                        shape=np.array(masks[0].shape))
    write_video(job.out / "preview_mask.mp4", [M.overlay(f, k) for f, k in zip(frames, masks)], m["fps"])
    job.log(f"마스크 평균 면적 {np.mean([k.mean() for k in masks]) * 100:.1f}%")


def load_masks(job):
    z = np.load(job.work / "masks.npz")
    w = int(z["shape"][1])
    return list(np.unpackbits(z["bits"], axis=-1)[..., :w].astype(bool))


def st_inpaint(job):
    from PIL import Image

    from . import inpaint as I
    from .video import write_video

    m = job.meta()
    frames = job.frames()
    masks = load_masks(job)
    from ..gpu import vace_inpaint

    method = choose(job, "inpaint", "vace", "plate", vace_inpaint.available)
    job.log(f"손 지우기 방식: {method}")
    if method == "vace":
        clean = vace_inpaint.inpaint(frames, masks, prompt=job.cfg["vace_prompt"] or vace_inpaint.PROMPT,
                                     steps=int(job.cfg["vace_steps"]), progress=job.progress, log=job.log)
    else:
        if job.cfg["camera_preset"] == "head":
            job.log("주의: 머리 착용 카메라는 화면이 움직여서 plate 방식의 품질이 떨어집니다 (GPU의 VACE 권장).")
        plate, hole = I.background_plate(frames, masks)
        Image.fromarray(plate).save(job.work / "plate.png")
        if hole.any():
            job.log(f"모든 프레임에서 가려진 영역 {hole.mean() * 100:.1f}%는 주변 색으로 채웠습니다.")
        clean = I.fill_with_plate(frames, masks, plate, progress=job.progress)
    write_video(job.work / "clean.mp4", clean, m["fps"], crf=18)
    write_video(job.out / "preview_clean.mp4", clean, m["fps"])


HAND_KP = [0, 5, 9, 13, 17]


def st_camera(job):
    """Per-frame camera motion: identity for a fixed camera, DA3-BASE poses for a moving (head) camera."""
    from ..gpu import da3_camera
    from . import camera as C
    from . import hands as H
    from .geometry import lift_hand

    c, m = job.cfg, job.meta()
    n = m["n"]
    K = np.array(m["K"])
    method = choose(job, "camera_method", "da3", "fixed", da3_camera.available, applies=c["camera_preset"] == "head")
    if method == "fixed":
        job.log("카메라 고정으로 가정합니다.")
        np.savez_compressed(job.work / "camera.npz", traj=C.fixed_trajectory(n), K=K, method="fixed")
        return
    frames = job.frames()
    hs = H.load(job.work / "hands.npz")
    # hand points + their metric depth (from the average hand size) fix DA3's unknown scale
    px = np.full((n, 2 * len(HAND_KP), 2), np.nan)
    zm = np.full((n, 2 * len(HAND_KP)), np.nan)
    for j, s in enumerate(("right", "left")):
        h = hs[s]
        for i in np.nonzero(h["valid"])[0]:
            P = lift_hand(h["px"][i], h["world"][i], K)
            sl = slice(j * len(HAND_KP), (j + 1) * len(HAND_KP))
            px[i, sl] = h["px"][i][HAND_KP]
            zm[i, sl] = P[HAND_KP, 2]
    r = da3_camera.estimate(frames, px, zm, progress=job.progress, log=job.log)
    # the hand depths above used the guessed focal length; correct them with DA3's estimate (depth ~ fx).
    # A focal length the user typed wins, and an implausible DA3 estimate (over 3x off the guess) is ignored.
    r_fx = r["K"][0, 0] / K[0, 0]
    K_use = r["K"]
    if c["fx"] or c.get("fx_source", "input") != "da3":
        # default: the field of view / fx given in the GUI. DA3 assumes a pinhole camera and tends to read a long
        # focal length off wide-angle (GoPro-like) footage; on the owner's GPU self-check its fx pushed the hands
        # out of reach (fingertips 55 mm vs 18 mm with the given 100 deg)
        job.log(f"입력한 화각의 fx {K[0, 0]:.0f}px를 씁니다 (DA3 추정 {r['K'][0, 0]:.0f}px, 쓰려면 fx_source=da3).")
        r_fx, K_use = 1.0, K
    elif not 1 / 3 < r_fx < 3:
        job.log(f"!! DA3 초점거리 {r['K'][0, 0]:.0f}px가 화각 기준 {K[0, 0]:.0f}px와 너무 달라 쓰지 않습니다.")
        r_fx, K_use = 1.0, K
    traj = r["traj"].copy()
    traj[:, :3, 3] *= r_fx
    step = np.linalg.norm(np.diff(traj[:, :3, 3], axis=0), axis=1)
    ang = [np.degrees(np.arccos(np.clip((np.trace(traj[i, :3, :3]) - 1) / 2, -1, 1))) for i in range(n)]
    job.log(f"DA3: fx {K_use[0, 0]:.0f}px, 카메라 이동 합계 {step.sum():.2f} m, 최대 회전 {max(ang):.0f}°")
    np.savez_compressed(job.work / "camera.npz", traj=traj, K=K_use, method="da3", key_idx=r["key_idx"])


def load_camera(job, n, K):
    from . import camera as C

    f = job.work / "camera.npz"
    if not f.is_file():
        return C.fixed_trajectory(n), K
    z = np.load(f)
    return z["traj"][:n], z["K"]


MIDDLE_CHAIN = [0, 9, 10, 11, 12]
RAY_MAX_DIST = 0.5   # auto ray scale: median wrist distance from the head camera at most this (RB-Y1 reach)


def _rescale_hands(job, rm, P_cam, valid):
    """Scale the lifted hands about the camera centre (the image stays exactly the same):
    1) to the person's real hand length, 2) by the ray scale k, so the robot hand covers the human hand's pixels
    and the robot's arms work at a robot-like distance instead of 25-40 cm in front of the camera."""
    from .retarget import Retargeter

    c = job.cfg
    sides = [s for s in P_cam if valid[s].any()]
    if not sides:
        return
    if c["hand_length_cm"]:
        for s in sides:
            P = P_cam[s][valid[s]]
            L = float(np.median(np.linalg.norm(np.diff(P[:, MIDDLE_CHAIN], axis=1), axis=2).sum(axis=1)))
            f = float(c["hand_length_cm"]) / 100.0 / max(L, 1e-3)
            P_cam[s] *= f
            job.log(f"{s}: 손 길이 {L * 100:.1f} cm (MediaPipe 평균 손) → {float(c['hand_length_cm']):.1f} cm, 거리 ×{f:.2f}")
    k = c["ray_scale"]
    if k in (None, "", "auto"):
        if c["camera_preset"] != "head" or _standing(c):
            return  # standing at a table: the distance comes from the table height (_stand_scale)
        rt = Retargeter(rm)
        robot = np.mean([rt.sides[s].size for s in sides])
        human = float(np.median(np.concatenate(
            [np.linalg.norm(P_cam[s][valid[s], 9] - P_cam[s][valid[s], 0], axis=1) for s in sides])))
        k = robot / max(human, 1e-3)
        z0 = float(np.median(np.concatenate([P_cam[s][valid[s], 0, 2] for s in sides])))
        if k * z0 > RAY_MAX_DIST:  # keep the hands within what the robot arms can reach from the head camera
            # also below 1: with a long focal length (e.g. DA3's estimate) the lifted hands can already be out of
            # reach; moving them along their rays keeps the picture and brings them back to the arms
            job.log(f"광선 스케일 ×{k:.2f}이면 손이 {k * z0:.2f} m로 팔이 닿지 않아 {RAY_MAX_DIST:.2f} m까지로 줄입니다.")
            k = RAY_MAX_DIST / max(z0, 1e-3)
    k = float(k)
    if abs(k - 1) < 1e-3:
        return
    for s in P_cam:
        P_cam[s] *= k
    z = np.concatenate([P_cam[s][valid[s], 0, 2] for s in sides])
    job.log(f"광선 스케일 ×{k:.2f}: 로봇 손이 화면에서 사람 손 크기로 보이게 손 거리를 {np.median(z):.2f} m로 옮김")


def st_retarget(job):
    from . import camera as C
    from . import hands as H
    from .geometry import fill_gaps, lift_hand, smooth
    from .retarget import refine_camera, solve_sequence, world_points
    from .robot import RobotModel, load_spec

    c, m = job.cfg, job.meta()
    n, fps = m["n"], m["fps"]
    traj, K = load_camera(job, n, np.array(m["K"]))
    hs = H.load(job.work / "hands.npz")
    rm = RobotModel(load_spec(c["robot"]), m["width"], m["height"])
    P_cam, valid = {}, {}
    for s in ("right", "left"):
        h = hs[s]
        P = np.zeros((n, 21, 3))
        for i in range(n):
            if h["valid"][i]:
                P[i] = lift_hand(h["px"][i], h["world"][i], K)
        flat = P.reshape(n, -1)
        flat, v = fill_gaps(h["valid"], flat, int(round(c["max_gap_s"] * fps)))
        win = int(round(c["smooth_s"] * fps)) | 1
        flat = smooth(flat, v, win)
        P_cam[s], valid[s] = flat.reshape(n, 21, 3), v
        if v.any():
            z = P_cam[s][v, 0, 2]
            job.log(f"{s}: 손목 거리 {np.median(z):.2f} m (범위 {z.min():.2f}~{z.max():.2f})")
    _rescale_hands(job, rm, P_cam, valid)
    if _standing(c):
        T0, k = _stand_place(job, rm, P_cam, valid, traj)
        for s in P_cam:
            P_cam[s] *= k
    else:
        T0 = C.initial_pose(rm, c["camera_preset"], pos=c["camera_pos"], yaw=c["camera_yaw"], pitch=c["camera_pitch"])
        if c["auto_place"] and c["camera_preset"] != "head" and c["camera_pos"] is None:
            pts = np.concatenate([P_cam[s][valid[s], 0] for s in P_cam if valid[s].any()] or [np.zeros((0, 3))])
            T0 = C.center_on_hands(T0, pts)
        T0 = _fit_height(job, rm, T0, P_cam, valid, traj)
    if c["auto_place"]:
        fixed_z = c.get("table_height") not in (None, "", "none")  # height already set by the table
        search = (0.06, 0.06, 0.06) if c["camera_preset"] == "head" else (0.15, 0.15, 0.0 if fixed_z else 0.15)
        T0, cost = refine_camera(rm, T0, P_cam, valid, traj, search=search, progress=lambda x: job.progress(0.3 * x))
        job.log(f"카메라 위치 자동 보정: {np.round(T0[:3, 3], 3).tolist()} (팔 오차 {cost * 1000:.0f} mm)")
    Pw = {s: world_points(T0, traj, P_cam[s]) for s in P_cam}
    cams = np.array([(T0 @ traj[i])[:3, 3] for i in range(n)])
    vmax = None
    if c.get("speed_limit", True):
        from .sim import _urdf_velocity_limits

        vl = _urdf_velocity_limits(rm.spec.urdf)
        vmax = np.array([vl.get(j, np.inf) for j in rm.spec.state_joints]) / fps
    res = solve_sequence(rm, Pw, valid, vmax=vmax, progress=lambda x: job.progress(0.3 + 0.7 * x), contact=bool(c["contact_refine"]),
                         pose_weight=float(c["pose_weight"] or 0), cams=cams, fx=float(K[0, 0]),
                         screen_align=bool(c["screen_align"]),
                         smooth_win=(int(round(c["joint_smooth_s"] * fps)) | 1) if c["joint_smooth_s"] else 0)
    T0 = _fit_height_final(job, rm, T0, res["q"], res["names"], valid)
    for s, e in res["err"].items():
        if valid[s].any():
            job.log(f"{s}: 손목 위치 오차 평균 {np.nanmean(e['pos']) * 1000:.0f} mm, 방향 {np.degrees(np.nanmean(e['rot'])):.0f}°, "
                    f"손끝 {np.nanmean(e['tip']) * 1000:.0f} mm")
            t = e["touch"][valid[s]]
            pin = e["pinch"][np.isfinite(e["pinch"])]
            job.log(f"{s}: 손끝 실제 위치 오차 {np.nanmean(e['tip_abs']) * 1000:.0f} mm (화면 {np.nanmean(e['tip_px']):.1f} px), "
                    f"손가락 뼈 방향 차이 {np.degrees(np.nanmean(e['pose'])):.0f}°, 엄지 집기 {int((t > 0).sum())}프레임"
                    + (f" (집기 거리 오차 {pin.mean() * 1000:.0f} mm)" if len(pin) else ""))
    if n > 2:
        job.log(f"관절 떨림 (평균 각가속도): {np.abs(np.diff(res['q'], 2, axis=0)).mean() * fps * fps:.0f} rad/s²")
    np.savez_compressed(job.work / "retarget.npz", q=res["q"], names=np.array(res["names"]), T0=T0, traj=traj, K=K,
                        **{f"err_{s}_{k}": v for s, e in res["err"].items() for k, v in e.items()},
                        **{f"valid_{s}": v for s, v in valid.items()},
                        **{f"pcam_{s}": P_cam[s].astype(np.float32) for s in P_cam})


def _standing(c):
    return (c.get("posture") or "stand") == "stand" and c.get("table_height") not in (None, "", "none")


STAND_PITCH = 65.0   # head camera pitch (deg down) when standing at a table: people look steeply down at their hands
MAX_LEAN = 60.0
STAND_FRONT = 0.40   # auto lean: the hands' median position at least this far in front of the robot base (m)


def _stand_pose(job, rm, lean):
    """Standing posture: put the hip lean into the robot's home pose before the head camera is placed."""
    from . import posture as PO

    joints = PO.lean_joints(lean)
    rm.spec.home = {k: v for k, v in rm.spec.home.items() if k not in ("torso_3", "head_1")}
    PO.apply(rm.spec, {"joints": joints})
    rm.reset()
    (job.work / "posture.json").write_text(json.dumps({
        "mode": "stand", "joints": joints, "lean_deg": float(lean), "squat": 0.0,
        "squat_deg": 0.0, "drop": 0.0, "table_height": float(job.cfg["table_height"])}))


def _stand_place(job, rm, P_cam, valid, traj):
    """Standing robot at a table of known height. Head camera: for a hip lean, place the head camera, then move
    the hands along their camera rays (the picture stays the same) until their working level is at table_height.
    With lean auto, the smallest lean whose hands end within RAY_MAX_DIST of the camera (so the arms reach) and at
    least STAND_FRONT in front of the robot (so the arms do not fold into the torso).
    Fixed cameras: no lean, the camera is moved up or down instead. Returns (camera pose, hand scale k)."""
    from . import camera as C
    from . import posture as PO
    from .retarget import world_points

    c = job.cfg
    th = float(c["table_height"])
    sides = [s for s in P_cam if valid[s].any()]
    head = c["camera_preset"] == "head"
    pitch = c["camera_pitch"] if c["camera_pitch"] is not None else (STAND_PITCH if head else None)

    def place(lean):
        _stand_pose(job, rm, lean)
        T0 = C.initial_pose(rm, c["camera_preset"], pos=c["camera_pos"], yaw=c["camera_yaw"], pitch=pitch)
        if c["auto_place"] and not head and c["camera_pos"] is None:
            pts = np.concatenate([P_cam[s][valid[s], 0] for s in sides] or [np.zeros((0, 3))])
            T0 = C.center_on_hands(T0, pts)
        return T0

    def hz(T0, k):
        return PO.work_height({s: world_points(T0, traj, P_cam[s] * k) for s in P_cam}, valid)

    def scale(T0):
        if c.get("ray_scale") not in (None, "", "auto"):
            return 1.0  # already applied by _rescale_hands
        lo, hi = 0.2, 6.0
        if hz(T0, hi) > th:
            return hi
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if hz(T0, mid) > th else (lo, mid)
        return (lo + hi) / 2

    def dist(k):
        return float(np.median(np.concatenate([P_cam[s][valid[s], 0, 2] for s in sides]))) * k

    def reach_ok(lean):
        """Hands within RAY_MAX_DIST of the head camera and at least STAND_FRONT in front of the robot (not
        inside its torso)."""
        T0 = place(lean)
        k = scale(T0)
        front = float(np.median(np.concatenate(
            [world_points(T0, traj, P_cam[s] * k)[valid[s], 0, 0] for s in sides])))
        return dist(k) <= RAY_MAX_DIST and front >= STAND_FRONT

    if not sides:
        return place(0.0), 1.0
    if not head:
        T0 = place(0.0)
        T0 = T0.copy()
        T0[2, 3] += th - hz(T0, 1.0)
        job.log(f"실제 높이: 로봇은 선 자세, 카메라를 옮겨 손이 작업대 {th:.2f} m에서 일하게 함")
        return T0, 1.0
    lean = c.get("stand_lean_deg")
    if lean in (None, "", "auto"):
        lo, hi = 0.0, MAX_LEAN
        if reach_ok(lo):
            lean = lo
        else:
            if reach_ok(hi):
                for _ in range(12):
                    mid = (lo + hi) / 2
                    lo, hi = (lo, mid) if reach_ok(mid) else (mid, hi)
            lean = hi
    lean = float(lean)
    T0 = place(lean)
    k = scale(T0)
    job.log(f"실제 높이: 로봇은 선 자세 (허리 {lean:.0f}° 숙임, 머리 카메라 {pitch:.0f}° 아래), 손이 작업대 {th:.2f} m에 "
            f"닿도록 손 거리를 머리 카메라에서 {dist(k):.2f} m로 옮김 (광선 스케일 ×{k:.2f})")
    if not reach_ok(lean):
        place(lean)
        job.log(f"주의: 허리를 {MAX_LEAN:.0f}°까지 숙여도 손이 팔이 편한 위치에 오지 않습니다 (머리 카메라에서 {dist(k):.2f} m)")
    return T0, k


def _spec(job):
    """Robot spec with this job's body posture (torso bend for the table height) applied."""
    from . import posture
    from .robot import load_spec

    return posture.apply(load_spec(job.cfg["robot"]), posture.load(job.work / "posture.json"))


def _fit_height(job, rm, T0, P_cam, valid, traj):
    """Put the work surface at its real height: the robot (true URDF size, wheels on the floor) bends its torso so
    that the hands' working level (lowest fingertips) ends up at table_height. The upper body keeps its
    orientation, so the head camera (and a fixed camera, which is moved along) keeps its view of the hands.
    First guess from the human fingertips; _fit_height_final corrects it with the robot's own fingertips."""
    from . import posture as PO
    from .retarget import world_points

    th = job.cfg.get("table_height")
    path = job.work / "posture.json"
    Pw = {s: world_points(T0, traj, P_cam[s]) for s in P_cam}
    hz = PO.work_height(Pw, valid)
    if th in (None, "", "none") or hz is None:
        path.write_text(json.dumps({"joints": {}, "squat": 0.0, "drop": 0.0, "table_height": None}))
        return T0
    a = PO.solve_squat(rm, hz - float(th))
    return _set_squat(job, rm, T0, 0.0, a, float(th))


def _set_squat(job, rm, T0, a0, a1, th):
    from . import posture as PO

    d = PO.shift(rm, a0, a1)
    joints = PO.squat_joints(a1) if a1 > 0 else {}
    rm.spec.home = {k: v for k, v in rm.spec.home.items() if k not in PO.SQUAT}
    PO.apply(rm.spec, {"joints": joints})
    rm.reset()
    T0 = T0.copy()
    T0[:3, 3] += d
    (job.work / "posture.json").write_text(json.dumps({"joints": joints, "squat": a1, "squat_deg": float(np.degrees(a1)),
                                                        "drop": PO.head_drop(rm, a1), "table_height": th}))
    return T0


def _fit_height_final(job, rm, T0, q, names, valid):
    """Second step: measure the robot's fingertips on the solved motion and bend a little more or less so they
    work at table_height. Arms, hands and camera move together, so the solved joints stay valid."""
    from . import posture as PO

    po = PO.load(job.work / "posture.json") or {}
    th = po.get("table_height")
    if po.get("mode") == "stand":
        hz = PO.robot_work_height(rm, names, q, valid)
        if hz is not None:
            po["work_height"] = hz
            (job.work / "posture.json").write_text(json.dumps(po))
            job.log(f"실제 높이: 선 자세에서 로봇 손끝 작업 높이 {hz:.2f} m (작업대 {th:.2f} m)")
        return T0
    if th is None:
        hz = PO.robot_work_height(rm, names, q, valid)
        if hz is not None:
            job.log(f"실제 높이: 로봇은 선 자세, 손끝 작업 높이 {hz:.2f} m")
        return T0
    a0 = po.get("squat", 0.0)
    hz = PO.robot_work_height(rm, names, q, valid)
    if hz is None:
        return T0
    a1 = PO.solve_squat(rm, PO.head_drop(rm, a0) + hz - th)
    T0 = _set_squat(job, rm, T0, a0, a1, th)
    hz2 = PO.robot_work_height(rm, names, q, valid)
    po = PO.load(job.work / "posture.json")
    po["work_height"] = hz2
    (job.work / "posture.json").write_text(json.dumps(po))
    msg = (f"실제 높이: 로봇 손끝이 작업대 {th:.2f} m에서 일하도록 몸통을 {np.degrees(a1):.0f}° 굽힘 "
           f"(상체 {po['drop'] * 100:.0f} cm 내려감, 손끝 작업 높이 {hz2:.2f} m)")
    if hz2 > th + 0.02:
        msg += ". 더 굽힐 수 없어 손이 작업대보다 높음"
    elif a1 == 0 and hz2 < th - 0.02:
        msg += ". 손이 작업대보다 낮게 찍혀 로봇은 선 자세"
    job.log(msg)
    return T0


def _scene_depth(job, clean, z):
    """Metric scene depth per frame for occlusion, or None (off / not available)."""
    from ..gpu import da3_camera
    from . import hands as H

    if not any(f"pcam_{s}" in z for s in ("right", "left")):
        return None
    method = choose(job, "occlusion", "depth", "off", da3_camera.available)
    if method == "off":
        return None
    n = len(clean)
    hs = H.load(job.work / "hands.npz")
    px = np.full((n, 2 * len(HAND_KP), 2), np.nan)
    zz = np.full((n, 2 * len(HAND_KP)), np.nan)
    for j, s in enumerate(("right", "left")):
        if f"pcam_{s}" not in z:
            continue
        v = z[f"valid_{s}"] & hs[s]["valid"][:len(z[f"valid_{s}"])]
        sl = slice(j * len(HAND_KP), (j + 1) * len(HAND_KP))
        for i in np.nonzero(v[:n])[0]:
            px[i, sl] = hs[s]["px"][i][HAND_KP]
            zz[i, sl] = z[f"pcam_{s}"][i][HAND_KP, 2]
    return da3_camera.scene_depth(job.frames()[:n], clean, px, zz, progress=lambda x: job.progress(0.5 * x),
                                  log=job.log)


def st_render(job):
    from .render import Compositor
    from .robot import RobotModel
    from .video import read_frames, write_video

    c, m = job.cfg, job.meta()
    z = np.load(job.work / "retarget.npz")
    names = [str(x) for x in z["names"]]
    rm = RobotModel(_spec(job), m["width"], m["height"])
    clean, _ = read_frames(job.work / "clean.mp4", fps=None, max_side=0)
    clean = clean[:m["n"]]
    hide = ["link_head_0", "link_head_1", "link_head_2", "link_torso_5"] if c["camera_preset"] == "head" else []
    comp = Compositor(rm, m["width"], m["height"], hide=hide)
    depth = _scene_depth(job, clean, z)
    hidden_px = 0
    out = []
    for i, bg in enumerate(clean):
        rgb, mask = comp.render(z["q"][i], names, z["T0"] @ z["traj"][i], z["K"])
        if depth is not None and depth[i] is not None:
            m2 = comp.occlude(mask, comp.render_depth(), depth[i])
            hidden_px += int(mask.sum() - m2.sum())
            mask = m2
        out.append(comp.composite(bg, rgb, mask))
        if i % 10 == 0 or i == len(clean) - 1:
            job.progress((i + 1) / len(clean))
    comp.close()
    if depth is not None:
        job.log(f"가림 처리: 물체 뒤로 숨은 로봇 화소 프레임당 평균 {hidden_px / max(1, len(out)):.0f}개")
    codec = write_video(job.out / "robot.mp4", out, m["fps"])
    q = z["q"][: len(out)]
    action = np.vstack([q[1:], q[-1:]])  # absolute joint targets: the next frame's state
    np.savez_compressed(job.out / "episode.npz", state=q.astype(np.float32), action=action.astype(np.float32),
                        names=np.array(names), fps=m["fps"])
    summary = {"frames": len(out), "fps": m["fps"], "size": [m["width"], m["height"]], "codec": codec,
               "robot": c["robot"], "task": c["task"], "state_names": names,
               "camera_T_world": np.asarray(z["T0"]).round(4).tolist(), "K": np.asarray(z["K"]).round(2).tolist()}
    for s in ("right", "left"):
        if f"err_{s}_pos" in z and np.isfinite(z[f"err_{s}_pos"]).any():
            summary[f"{s}_wrist_err_mm"] = round(float(np.nanmean(z[f"err_{s}_pos"]) * 1000), 1)
            summary[f"{s}_tip_err_mm"] = round(float(np.nanmean(z[f"err_{s}_tip"]) * 1000), 1)
            if f"err_{s}_tip_abs" in z:
                summary[f"{s}_fingertip_world_err_mm"] = round(float(np.nanmean(z[f"err_{s}_tip_abs"]) * 1000), 1)
                pin = z[f"err_{s}_pinch"][np.isfinite(z[f"err_{s}_pinch"])]
                if len(pin):
                    summary[f"{s}_pinch_err_mm"] = round(float(pin.mean() * 1000), 1)
            if f"err_{s}_tip_px" in z:
                summary[f"{s}_fingertip_screen_err_px"] = round(float(np.nanmean(z[f"err_{s}_tip_px"])), 1)
                summary[f"{s}_finger_bone_angle_deg"] = round(float(np.degrees(np.nanmean(z[f"err_{s}_pose"]))), 1)
    (job.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    job.log(f"결과: output/robot.mp4 ({len(out)} 프레임, {codec})")


def st_sim(job):
    """Whole robot in a simple 3D scene at real size, moving like the person; human video | robot side by side."""
    from . import posture as PO
    from . import sim
    from .video import write_video

    m = job.meta()
    z = dict(np.load(job.work / "retarget.npz"))
    po = PO.load(job.work / "posture.json")
    frames = job.frames()[:m["n"]]
    sims, sbs, rep = sim.run(job, _spec(job), z, frames, posture=po, view=job.cfg.get("sim_view") or "back",
                             progress=job.progress, log=job.log)
    write_video(job.out / "sim.mp4", sims, m["fps"])
    write_video(job.out / "side_by_side.mp4", sbs, m["fps"])
    if po:
        rep["posture"] = {"mode": po.get("mode", "squat"), "lean_deg": round(po.get("lean_deg", 0.0), 1),
                          "squat_deg": round(po.get("squat_deg", 0.0), 1), "head_drop_m": round(po.get("drop", 0.0), 3),
                          "table_height_m": po.get("table_height")}
    job.log(f"작업대 높이 {rep['table_top_m']} m, 자기 충돌 {rep['self_collision_frames']}프레임, "
            f"손끝이 작업대 아래로 2 cm 넘게 {rep['fingertips_below_table_frames']}프레임 (최대 {rep['fingertips_below_table_max_cm']} cm), "
            f"팔 관절 한계 근처 {rep['arm_joint_at_limit_frames']}프레임, 속도 한계 초과 {rep['joint_speed_over_limit_frames']}프레임 "
            f"(최대 {rep['peak_speed_ratio']:.0%}, {rep['peak_speed_joint']})")
    sp = job.out / "summary.json"
    summary = json.loads(sp.read_text()) if sp.exists() else {}
    summary["physical_check"] = rep
    sp.write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    job.log("결과: output/sim.mp4, output/side_by_side.mp4 (왼쪽 사람 영상, 오른쪽 로봇 시뮬레이션)")


FUNCS = {"ingest": st_ingest, "hands": st_hands, "mask": st_mask, "inpaint": st_inpaint, "camera": st_camera,
         "retarget": st_retarget,
         "render": st_render, "sim": st_sim}


def run(job_dir, start=None, only=None):
    job = Job(job_dir)
    import os

    job.save_status(pid=os.getpid())
    stages = [only] if only else STAGES[STAGES.index(start):] if start else STAGES
    done = [s for s in job.status["done"] if s not in stages]
    try:
        for s in stages:
            job.save_status(stage=s, progress=0.0, done=done)
            job.log(f"▶ {LABELS[s]}")
            t = time.time()
            FUNCS[s](job)
            done.append(s)
            job.save_status(done=done, progress=1.0)
            job.log(f"✓ {LABELS[s]} ({time.time() - t:.1f}s)")
        job.save_status(state="done", stage=None, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        return 0
    except Exception as exc:  # noqa: BLE001 - reported to the GUI
        job.log("✗ " + "".join(traceback.format_exception_only(type(exc), exc)).strip())
        with open(job.d / "log.txt", "a") as f:
            f.write(traceback.format_exc())
        job.save_status(state="failed", error=f"{type(exc).__name__}: {exc}")
        return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("job")
    ap.add_argument("--from", dest="start", choices=STAGES)
    ap.add_argument("--only", choices=STAGES)
    a = ap.parse_args(argv)
    return run(a.job, a.start, a.only)


if __name__ == "__main__":
    sys.exit(main())
