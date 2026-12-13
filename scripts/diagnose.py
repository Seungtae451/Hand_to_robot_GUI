#!/usr/bin/env python3
"""Why is a job's fingertip error high, and where does the time go? Prints one line to type back.

    .venv/bin/python scripts/diagnose.py                 # newest runs/selfcheck_*
    .venv/bin/python scripts/diagnose.py runs/<job>

Re-runs only the retarget stage (CPU, about 20 s each) on copies of the job with one thing changed:
  base  as the job was run
  ns    URDF joint speed limit off
  noT   DA3 focal length kept, camera motion removed (camera treated as fixed)
  fix   camera fully fixed (no DA3: guessed focal length, no motion)
Output, e.g.:  DG t=in3,ha20,ma40,ip500,ca60,re30,rn90,si70 cam=r0.8/2.1,t12 T=b54,ns20,noT15,fix14
  t=   seconds per stage   cam= DA3 rotation step deg mean/p95 per frame, translation step mm mean   T= fingertip mm
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SHORT = {"ingest": "in", "hands": "ha", "mask": "ma", "inpaint": "ip", "camera": "ca", "retarget": "re",
         "render": "rn", "sim": "si"}


def stage_times(job):
    from h2r.pipeline.run import LABELS

    inv = {v: k for k, v in LABELS.items()}
    out = {}
    log = (job / "log.txt").read_text() if (job / "log.txt").is_file() else ""
    for label, sec in re.findall(r"✓ (.+?) \(([\d.]+)s\)", log):
        if label in inv:
            out[inv[label]] = float(sec)   # the last run of each stage wins
    return ",".join(f"{SHORT[k]}{v:.0f}" for k, v in out.items())


def camera_stats(job):
    f = job / "work" / "camera.npz"
    if not f.is_file():
        return "none"
    z = np.load(f)
    T = z["traj"]
    if len(T) < 2 or str(z.get("method", "")) == "fixed":
        return "fixed"
    rel = [np.linalg.inv(T[i]) @ T[i + 1] for i in range(len(T) - 1)]
    rot = np.array([np.degrees(np.arccos(np.clip((np.trace(r[:3, :3]) - 1) / 2, -1, 1))) for r in rel])
    tr = np.array([np.linalg.norm(r[:3, 3]) for r in rel]) * 1000
    return f"r{rot.mean():.1f}/{np.percentile(rot, 95):.1f},t{tr.mean():.0f}"


def tip_error(job):
    z = np.load(job / "work" / "retarget.npz")
    v = [np.nanmean(z[f"err_{s}_tip_abs"]) * 1000 for s in ("right", "left")
         if f"err_{s}_tip_abs" in z and np.isfinite(z[f"err_{s}_tip_abs"]).any()]
    return float(np.mean(v)) if v else float("nan")


def variant(job, tmp, name, cfg_change, camera):
    d = Path(tmp) / name
    shutil.copytree(job, d, ignore=shutil.ignore_patterns("output", "*.mp4"))
    shutil.copytree(job / "input", d / "input", dirs_exist_ok=True)
    cfg = json.loads((d / "config.json").read_text())
    cfg.update(cfg_change)
    (d / "config.json").write_text(json.dumps(cfg))
    cam = d / "work" / "camera.npz"
    if camera != "keep" and cam.is_file():
        z = dict(np.load(cam))
        n = len(z["traj"])
        z["traj"] = np.repeat(np.eye(4)[None], n, axis=0)
        if camera == "fixed":
            meta = json.loads((d / "work" / "meta.json").read_text())
            z["K"] = np.array(meta["K"])
        z["method"] = "fixed"
        np.savez_compressed(cam, **z)
    env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
    p = subprocess.run([sys.executable, "-m", "h2r.pipeline.run", str(d), "--only", "retarget"], cwd=ROOT,
                       capture_output=True, text=True, env=env)
    if p.returncode != 0:
        print(f"{name} failed:\n{(p.stderr or p.stdout)[-1500:]}", file=sys.stderr)
        return float("nan")
    return tip_error(d)


def main():
    sys.path.insert(0, str(ROOT))
    if len(sys.argv) > 1:
        job = Path(sys.argv[1]).resolve()
    else:
        jobs = sorted((ROOT / "runs").glob("selfcheck_*"), key=lambda p: p.stat().st_mtime)
        if not jobs:
            sys.exit("no runs/selfcheck_* job; give the job folder")
        job = jobs[-1]
    if not (job / "work" / "hands.npz").is_file():
        sys.exit(f"{job}: the hands stage has not run")
    print(f"job {job.name}", file=sys.stderr)
    res = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, change, cam in (("b", {}, "keep"), ("ns", {"speed_limit": False}, "keep"),
                                  ("noT", {}, "notraj"), ("fix", {}, "fixed")):
            print(f"  retarget variant {name} ...", file=sys.stderr)
            res[name] = variant(job, tmp, name, change, cam)
    T = ",".join(f"{k}{v:.0f}" for k, v in res.items())
    print()
    print("=" * 60)
    print("진단 코드 (이 한 줄만 보내 주세요):")
    print(f"  DG t={stage_times(job)} cam={camera_stats(job)} T={T}")
    print("=" * 60)


if __name__ == "__main__":
    main()
