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

STAGES = ["ingest", "hands", "mask", "inpaint", "retarget", "render"]
LABELS = {"ingest": "영상 읽기", "hands": "손 21점 검출", "mask": "손·팔 마스크", "inpaint": "손 지우기",
          "retarget": "로봇 동작 계산 (IK)", "render": "로봇 합성"}

DEFAULTS = {
    "fps": 30, "max_side": 640, "start": 0.0, "end": None, "mirrored": False, "min_conf": 0.3, "enhance": True,
    "hfov": 70.0, "fx": None, "camera_preset": "front", "camera_pos": None, "camera_yaw": None,
    "camera_pitch": None, "auto_place": True, "mask_dilate": 8, "mask_scale": 1.0, "inpaint": "plate",
    "max_gap_s": 0.5, "smooth_s": 0.25, "robot": "rby1_dg5f", "task": "",
}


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
    masks = M.make_masks(frames, hs, dilate_px=job.cfg["mask_dilate"], scale=job.cfg["mask_scale"],
                         progress=job.progress)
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
    method = job.cfg["inpaint"]
    if method != "plate":
        raise NotImplementedError(f"인페인팅 방식 '{method}'은 아직 없습니다 (지금은 plate만).")
    if job.cfg["camera_preset"] == "head":
        job.log("주의: 머리 착용 카메라는 화면이 움직여서 plate 방식의 품질이 떨어집니다 (VACE 연결 예정).")
    plate, hole = I.background_plate(frames, masks)
    Image.fromarray(plate).save(job.work / "plate.png")
    if hole.any():
        job.log(f"모든 프레임에서 가려진 영역 {hole.mean() * 100:.1f}%는 주변 색으로 채웠습니다.")
    clean = I.fill_with_plate(frames, masks, plate, progress=job.progress)
    write_video(job.work / "clean.mp4", clean, m["fps"], crf=18)
    write_video(job.out / "preview_clean.mp4", clean, m["fps"])


def st_retarget(job):
    from . import camera as C
    from . import hands as H
    from .geometry import fill_gaps, lift_hand, smooth
    from .retarget import refine_camera, solve_sequence, world_points
    from .robot import RobotModel, load_spec

    c, m = job.cfg, job.meta()
    K = np.array(m["K"])
    n, fps = m["n"], m["fps"]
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
    traj = C.fixed_trajectory(n)
    T0 = C.initial_pose(rm, c["camera_preset"], pos=c["camera_pos"], yaw=c["camera_yaw"], pitch=c["camera_pitch"])
    if c["auto_place"] and c["camera_preset"] != "head" and c["camera_pos"] is None:
        pts = np.concatenate([P_cam[s][valid[s], 0] for s in P_cam if valid[s].any()] or [np.zeros((0, 3))])
        T0 = C.center_on_hands(T0, pts)
    if c["auto_place"]:
        search = (0.06, 0.06, 0.06) if c["camera_preset"] == "head" else (0.15, 0.15, 0.15)
        T0, cost = refine_camera(rm, T0, P_cam, valid, traj, search=search, progress=lambda x: job.progress(0.3 * x))
        job.log(f"카메라 위치 자동 보정: {np.round(T0[:3, 3], 3).tolist()} (팔 오차 {cost * 1000:.0f} mm)")
    Pw = {s: world_points(T0, traj, P_cam[s]) for s in P_cam}
    res = solve_sequence(rm, Pw, valid, progress=lambda x: job.progress(0.3 + 0.7 * x))
    for s, e in res["err"].items():
        if valid[s].any():
            job.log(f"{s}: 손목 위치 오차 평균 {np.nanmean(e['pos']) * 1000:.0f} mm, 방향 {np.degrees(np.nanmean(e['rot'])):.0f}°, "
                    f"손끝 {np.nanmean(e['tip']) * 1000:.0f} mm")
    np.savez_compressed(job.work / "retarget.npz", q=res["q"], names=np.array(res["names"]), T0=T0, traj=traj, K=K,
                        **{f"err_{s}_{k}": v for s, e in res["err"].items() for k, v in e.items()},
                        **{f"valid_{s}": v for s, v in valid.items()})


def st_render(job):
    from .render import Compositor
    from .robot import RobotModel, load_spec
    from .video import read_frames, write_video

    c, m = job.cfg, job.meta()
    z = np.load(job.work / "retarget.npz")
    names = [str(x) for x in z["names"]]
    rm = RobotModel(load_spec(c["robot"]), m["width"], m["height"])
    clean, _ = read_frames(job.work / "clean.mp4", fps=None, max_side=0)
    clean = clean[:m["n"]]
    hide = ["link_head_0", "link_head_1", "link_head_2", "link_torso_5"] if c["camera_preset"] == "head" else []
    comp = Compositor(rm, m["width"], m["height"], hide=hide)
    out = []
    for i, bg in enumerate(clean):
        rgb, mask = comp.render(z["q"][i], names, z["T0"] @ z["traj"][i], z["K"])
        out.append(comp.composite(bg, rgb, mask))
        if i % 10 == 0 or i == len(clean) - 1:
            job.progress((i + 1) / len(clean))
    comp.close()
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
    (job.out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    job.log(f"결과: output/robot.mp4 ({len(out)} 프레임, {codec})")


FUNCS = {"ingest": st_ingest, "hands": st_hands, "mask": st_mask, "inpaint": st_inpaint, "retarget": st_retarget,
         "render": st_render}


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
