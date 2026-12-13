#!/usr/bin/env python3
"""Check the GPU stages on this machine and write a short report you can send back.

    .venv/bin/python scripts/gpu_selfcheck.py                     # quick: each model on a small synthetic clip
    .venv/bin/python scripts/gpu_selfcheck.py --video clip.mp4    # + the full pipeline on your clip, GPU methods forced
    .venv/bin/python scripts/gpu_selfcheck.py --video clip.mp4 --preset head

The report goes to selfcheck_report.txt (and the screen). It contains the GPU name, versions, timings, peak GPU
memory and any error; no video content.
"""
from __future__ import annotations

import argparse
import json
import re
import os
import platform
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MUJOCO_GL", "egl")

LINES = []


ERRORS = []   # first failures, for the one-line summary code
MESSAGES = []  # their messages (second line to type)


def out(msg=""):
    print(msg, flush=True)
    LINES.append(msg)


def synthetic_clip(n=33, w=640, h=480):
    """A textured table seen by a slowly panning camera, with a skin-coloured 'hand' blob moving across it."""
    import numpy as np

    rng = np.random.default_rng(0)
    big = (rng.random((h // 8, (w + 4 * n) // 8, 3)) * 255).astype(np.uint8)
    from PIL import Image

    big = np.asarray(Image.fromarray(big).resize(((w + 4 * n), h), Image.BICUBIC))
    frames, masks, centers = [], [], []
    yy, xx = np.mgrid[:h, :w]
    for i in range(n):
        f = big[:, 2 * i: 2 * i + w].copy()                    # camera pans 2 px per frame
        cx, cy = 200 + 6 * i, 260
        m = ((xx - cx) / 70) ** 2 + ((yy - cy) / 50) ** 2 < 1
        f[m] = (205, 160, 130)
        frames.append(f)
        masks.append(m)
        centers.append((cx, cy))
    return frames, masks, np.array(centers, float)


def fake_hands(centers, n):
    """MediaPipe-like hand dict with all 21 points spread over the blob (for SAM2 prompts)."""
    import numpy as np

    px = np.zeros((n, 21, 2))
    ang = np.linspace(0, 2 * np.pi, 21, endpoint=False)
    for i, (cx, cy) in enumerate(centers):
        px[i, :, 0] = cx + 35 * np.cos(ang) * np.linspace(0, 1, 21)
        px[i, :, 1] = cy + 25 * np.sin(ang) * np.linspace(0, 1, 21)
    hand = {"valid": np.ones(n, bool), "px": px, "world": np.zeros((n, 21, 3)), "score": np.ones(n)}
    empty = {"valid": np.zeros(n, bool), "px": np.zeros((n, 21, 2)), "world": np.zeros((n, 21, 3)),
             "score": np.zeros(n)}
    return {"right": hand, "left": empty}


def timed(name, fn):
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t = time.time()
    try:
        r = fn()
        ok = True
    except Exception as exc:  # noqa: BLE001
        r, ok = exc, False
        out(f"!!  {name}: {type(exc).__name__}: {exc}")
        ERRORS.append(f"{name.split()[0]}:{type(exc).__name__}")
        MESSAGES.append(f"{type(exc).__name__}: {exc}"[:90])
        out("    " + traceback.format_exc().strip().replace("\n", "\n    ")[-2500:])
    dt = time.time() - t
    mem = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0
    if ok:
        out(f"ok  {name}: {dt:.1f}s, peak GPU memory {mem:.1f} GB")
    return ok, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="also run the full pipeline on this clip with the GPU methods forced")
    ap.add_argument("--preset", default=None, choices=["front", "head", "behind"],
                    help="camera preset for --video (default: head, so DA3 runs)")
    ap.add_argument("--seconds", type=float, default=6.0, help="only use the first N seconds of --video")
    ap.add_argument("--hfov", type=float, default=None, help="camera horizontal field of view in degrees "
                    "(GoPro wide: about 100; default: the app's 70)")
    ap.add_argument("--skip-vace", action="store_true")
    ap.add_argument("--robot", default=None, help="robot id for --video, e.g. rby1_dg5fs (default: the app's rby1_dg5f)")
    a = ap.parse_args()

    out(f"Hand to Robot GUI GPU self-check, {time.strftime('%Y-%m-%d %H:%M')}")
    out(f"python {platform.python_version()}, {platform.platform()}")
    try:
        smi = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip()
        out(f"nvidia-smi: {smi}")
    except Exception as exc:  # noqa: BLE001
        out(f"!!  nvidia-smi: {exc}")
    try:
        import torch
    except ImportError:
        out("!!  torch is not installed: bash scripts/setup_gpu.sh")
        return finish(1)
    cuda = torch.cuda.is_available()
    out(f"torch {torch.__version__}, CUDA build {torch.version.cuda}, GPU visible: {cuda}")
    if cuda:
        p = torch.cuda.get_device_properties(0)
        out(f"GPU 0: {p.name}, {p.total_memory / 2 ** 30:.0f} GB, compute capability {p.major}.{p.minor}, "
            f"bf16 {'yes' if torch.cuda.is_bf16_supported() else 'NO (slow emulation)'}")
    else:
        if torch.version.cuda is None:
            out("!!  This torch is a CPU-only build (CUDA build None). Get the CUDA 12.8 build (same as Real_to_sim):")
            out("    git pull && bash scripts/setup_gpu.sh     # or TORCH_INDEX=<company PyTorch cu128 mirror> bash ...")
        else:
            out("!!  torch does not see a GPU. Check nvidia-smi (driver >= 570 for CUDA 12.8) and CUDA_VISIBLE_DEVICES.")

    from h2r.gpu import da3_camera, sam2_mask, shims, vace_inpaint

    shims.install()
    for name, f in (("sam2", sam2_mask.available), ("vace", vace_inpaint.available), ("da3", da3_camera.available)):
        ok, why = f()
        out(f"{'ok' if ok else '!!'}  {name} ready: {why}")
    if cuda and _has("wan"):
        try:
            if shims.patch_wan_attention():
                out("    (flash-attn not installed: Wan uses PyTorch SDPA attention, same result, a bit slower)")
        except Exception as exc:  # noqa: BLE001
            out(f"!!  importing wan failed: {exc}")

    results = {}
    frames, masks, centers = synthetic_clip()
    n = len(frames)
    if sam2_mask.available()[0]:
        ok, r = timed("SAM2 base_plus, 33 synthetic frames",
                      lambda: sam2_mask.segment(frames, fake_hands(centers, n), log=out))
        if ok:
            import numpy as np

            iou = np.mean([(m & g).sum() / max(1, (m | g).sum()) for m, g in zip(r, masks)])
            out(f"    mask IoU with the true blob: {iou:.2f} (expect > 0.7)")
            results["sam2_iou"] = float(iou)
        results["sam2"] = ok
    if vace_inpaint.available()[0] and not a.skip_vace:
        ok, r = timed("VACE 1.3B, 33 synthetic frames, 20 steps",
                      lambda: vace_inpaint.inpaint(frames, masks, steps=20, log=out))
        if ok:
            import numpy as np

            # the hole should no longer be skin-coloured
            skin = np.array([205, 160, 130], float)
            d = np.mean([np.abs(o[m].astype(float) - skin).mean() for o, m in zip(r, masks)])
            out(f"    mean colour distance from the removed blob: {d:.0f} (expect > 30)")
            results["vace_dist"] = float(d)
            from PIL import Image

            Image.fromarray(np.hstack([frames[16], r[16]])).save(ROOT / "selfcheck_vace.png")
            out("    before/after picture: selfcheck_vace.png")
        results["vace"] = ok
    if da3_camera.available()[0]:
        ok, r = timed("DA3-BASE, 33 synthetic frames", lambda: da3_camera.estimate(frames, max_views=12, log=out))
        if ok:
            import numpy as np

            T = r["traj"][-1]
            t = T[:3, 3]
            # The picture slides left (camera pans right). A pan can be explained as a turn or as a sideways move,
            # so check what matters: where a point straight ahead of the first camera shows up in the last frame.
            side = []
            for depth in (1.0, 5.0):
                p = np.linalg.inv(T) @ np.array([0.0, 0.0, depth, 1.0])
                side.append("L" if p[0] / p[2] < 0 else "R")
            out(f"    camera moved {t.round(3).tolist()}, rotation {np.degrees(np.arccos(np.clip((np.trace(T[:3, :3]) - 1) / 2, -1, 1))):.1f} deg; "
                f"centre point moved {'/'.join(side)} on screen (expect L/L)")
            results["da3_dir"] = side[0] if side[0] == side[1] else "?"
        results["da3"] = ok

    if a.video:
        results["pipeline"] = run_video(a.video, a.preset or "head", a.seconds, a.skip_vace, a.hfov, a.robot)
    out("\nsummary: " + json.dumps(results))
    code = summary_code(torch, cuda, results)
    out("")
    out("=" * 60)
    out("요약 코드 (이 한 줄만 보내 주세요 / type just this line):")
    out("  " + code)
    if MESSAGES:
        out("오류 메시지 (가능하면 이 줄도 / and this line if you can):")
        out("  " + MESSAGES[0])
    out("=" * 60)
    return finish(0 if all(bool(v) for k, v in results.items() if k in ("sam2", "vace", "da3", "pipeline")) else 1)


def summary_code(torch, cuda, r):
    """One short line the owner can type by hand from a company PC.

    H2R G<gpu 0/1><GB> C<torch CUDA build> S<SAM2 IoU x100> V<VACE colour distance> D<DA3 main axis> P<pipeline s>
    F<GPU stages that fell back to CPU> T<fingertip error mm> E<first error>
    '-' = not run, '!' = failed."""
    gb = ""
    if cuda:
        gb = f"/{torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f}"
    parts = ["H2R", f"G{int(bool(cuda))}{gb}", f"C{torch.version.cuda or 'cpu'}"]
    for key, tag, val in (("sam2", "S", lambda: f"{r['sam2_iou'] * 100:.0f}"),
                          ("vace", "V", lambda: f"{r['vace_dist']:.0f}"),
                          ("da3", "D", lambda: r["da3_dir"])):
        parts.append(tag + ("-" if key not in r else "!" if not r[key] else val()))
    p = r.get("pipeline")
    if p is None:
        parts.append("P-")
    elif not p:
        parts.append("P!")
    else:
        parts += [f"P{p['seconds']:.0f}", f"F{p['fallbacks']}"]
        if p.get("tip_mm") is not None:
            parts.append(f"T{p['tip_mm']:.0f}")
    parts.append("E" + (ERRORS[0] if ERRORS else "-"))
    return " ".join(parts)


def _has(mod):
    import importlib.util

    return importlib.util.find_spec(mod) is not None


def run_video(video, preset, seconds, skip_vace, hfov=None, robot=None):
    """Run the whole pipeline on the clip in runs/selfcheck_<time>, GPU methods forced."""
    d = ROOT / "runs" / f"selfcheck_{time.strftime('%m%d_%H%M%S')}"
    (d / "input").mkdir(parents=True)
    src = Path(video).expanduser().resolve()
    shutil.copy2(src, d / "input" / ("source" + src.suffix.lower()))
    cfg = {"name": d.name, "camera_preset": preset, "end": seconds, "mask_method": "sam2",
           "inpaint": "plate" if skip_vace else "vace", "camera_method": "da3" if preset == "head" else "fixed", "occlusion": "depth",
           "task": "self-check"}
    if hfov:
        cfg["hfov"] = hfov
    if robot:
        cfg["robot"] = robot
    (d / "config.json").write_text(json.dumps(cfg, indent=1))
    out(f"\nfull pipeline on {src.name} (first {seconds:g}s, preset {preset}) -> {d.relative_to(ROOT)}")
    t = time.time()
    p = subprocess.run([sys.executable, "-m", "h2r.pipeline.run", str(d)], cwd=ROOT, capture_output=True, text=True)
    log = (d / "log.txt").read_text() if (d / "log.txt").is_file() else ""
    for line in log.splitlines():
        if "✓" in line or "!!" in line or "오류" in line or "error" in line.lower() or "오차" in line \
                or "방식" in line or "가림" in line or "떨림" in line or "DA3" in line or "VACE" in line or "SAM2" in line:
            out("    " + line)
    if p.returncode != 0:
        out("!!  pipeline failed:\n    " + (p.stderr or p.stdout)[-3000:].replace("\n", "\n    "))
        st = {}
        try:
            st = json.loads((d / "status.json").read_text())
        except (OSError, ValueError):
            pass
        # traceback frames in log.txt: our deepest one (h2r/...) and the deepest one overall
        frames_ = re.findall(r'File "([^"]+)", line (\d+)', log)
        ours = [f for f in frames_ if "/h2r/" in f[0].replace("\\", "/")]
        where = "".join(f"@{Path(f).name}:{n}" for f, n in dict.fromkeys(x for x in (ours[-1:] + frames_[-1:])))
        err = st.get("error") or "fail"
        ERRORS.append(f"pipe.{st.get('stage') or '?'}:{err.split(':')[0]}{where}")
        MESSAGES.append(err[:90])
        return False
    out(f"ok  full pipeline {time.time() - t:.0f}s. Videos: {d.relative_to(ROOT)}/output/ (robot.mp4, side_by_side.mp4)")
    fallbacks = sum(1 for line in log.splitlines() if " 대신 " in line)  # choose(): "<gpu> 대신 <cpu> 사용"
    tip = None
    try:
        sm = json.loads((d / "output" / "summary.json").read_text())
        v = [sm[k] for k in ("right_fingertip_world_err_mm", "left_fingertip_world_err_mm") if k in sm]
        tip = sum(v) / len(v) if v else None
    except (OSError, ValueError):
        pass
    return {"seconds": time.time() - t, "fallbacks": fallbacks, "tip_mm": tip}


def finish(code):
    (ROOT / "selfcheck_report.txt").write_text("\n".join(LINES) + "\n")
    print(f"\nreport: {ROOT / 'selfcheck_report.txt'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
