"""Write finished jobs as one LeRobot v3.0 dataset (without the lerobot package, which pulls OpenCV and torch).

Layout (LeRobot codebase v3.0):
  meta/info.json, meta/stats.json, meta/tasks.parquet, meta/episodes/chunk-000/file-000.parquet
  data/chunk-000/file-000.parquet
  videos/observation.images.main/chunk-000/file-000.mp4   (all episodes back to back, AV1)
observation.state = joint positions of the frame; action = joint positions of the next frame (absolute targets).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

VIDEO_KEY = "observation.images.main"
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)


def stats(a):
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[:, None]
    out = {"min": a.min(0).tolist(), "max": a.max(0).tolist(), "mean": a.mean(0).tolist(),
           "std": a.std(0).tolist(), "count": [int(len(a))]}
    for q in QUANTILES:
        out[f"q{int(round(q * 100)):02d}"] = np.quantile(a, q, axis=0).tolist()
    return out


def image_stats(frames, sample=60):
    idx = np.linspace(0, len(frames) - 1, min(sample, len(frames))).round().astype(int)
    x = np.stack([frames[i] for i in idx]).astype(np.float64) / 255.0  # (n,h,w,3)
    per = x.reshape(-1, 3)
    out = {}
    for k, fn in (("min", np.min), ("max", np.max), ("mean", np.mean), ("std", np.std)):
        out[k] = [[[float(v)]] for v in fn(per, axis=0)]
    for q in QUANTILES:
        out[f"q{int(round(q * 100)):02d}"] = [[[float(v)]] for v in np.quantile(per[:: max(1, len(per) // 200000)], q, axis=0)]
    out["count"] = [int(len(idx))]
    return out


def merge_image_stats(lst):
    cnt = np.array([s["count"][0] for s in lst], dtype=float)
    out = {"count": [int(cnt.sum())]}
    for k in lst[0]:
        if k == "count":
            continue
        v = np.stack([np.array(s[k]) for s in lst])
        if k == "min":
            out[k] = v.min(0).tolist()
        elif k == "max":
            out[k] = v.max(0).tolist()
        else:
            out[k] = (np.tensordot(cnt / cnt.sum(), v, axes=1)).tolist()
    return out


def build(job_dirs, out_dir, robot_type=None, overwrite=False, progress=None, log=print):
    import pandas as pd
    import pyarrow as pa
    import pyarrow.parquet as pq

    from .video import read_frames, write_video

    out = Path(out_dir)
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"이미 있는 폴더입니다: {out}")
        shutil.rmtree(out)
    eps = []
    for d in job_dirs:
        d = Path(d)
        z = np.load(d / "output" / "episode.npz")
        summ = json.loads((d / "output" / "summary.json").read_text())
        cfg = json.loads((d / "config.json").read_text())
        eps.append({"dir": d, "state": z["state"], "action": z["action"], "names": [str(x) for x in z["names"]],
                    "fps": float(z["fps"]), "task": (cfg.get("task") or "").strip() or "manipulation",
                    "size": summ["size"], "robot": summ.get("robot") or cfg.get("robot") or "rby1_dg5f"})
    if not eps:
        raise ValueError("고른 작업이 없습니다.")
    names, fps, size = eps[0]["names"], eps[0]["fps"], eps[0]["size"]
    for e in eps:
        if e["names"] != names or abs(e["fps"] - fps) > 1e-6 or e["size"] != size:
            raise ValueError(f"{e['dir'].name}: 조인트·fps·해상도가 첫 작업과 달라 한 데이터셋에 넣을 수 없습니다.")
    robots = sorted({e["robot"] for e in eps})
    if len(robots) > 1:
        raise ValueError(f"로봇이 다른 작업이 섞여 있습니다 ({', '.join(robots)}). 한 데이터셋에는 한 로봇만 넣어 주세요.")
    robot_type = robot_type or robots[0]
    tasks = list(dict.fromkeys(e["task"] for e in eps))
    dim = len(names)
    w, h = size
    all_frames, rows, ep_rows, img_stats_l = [], [], [], []
    offset, t_acc = 0, 0.0
    for k, e in enumerate(eps):
        frames, _ = read_frames(e["dir"] / "output" / "robot.mp4", fps=None, max_side=0)
        n = min(len(frames), len(e["state"]))
        frames = frames[:n]
        all_frames += frames
        ti = tasks.index(e["task"])
        st, ac = e["state"][:n], e["action"][:n]
        for i in range(n):
            rows.append((ac[i], st[i], i / fps, i, k, offset + i, ti))
        ist = image_stats(frames)
        img_stats_l.append(ist)
        meta = {"episode_index": k, "tasks": [e["task"]], "length": n, "data/chunk_index": 0, "data/file_index": 0,
                "dataset_from_index": offset, "dataset_to_index": offset + n,
                f"videos/{VIDEO_KEY}/chunk_index": 0, f"videos/{VIDEO_KEY}/file_index": 0,
                f"videos/{VIDEO_KEY}/from_timestamp": t_acc, f"videos/{VIDEO_KEY}/to_timestamp": t_acc + n / fps,
                "meta/episodes/chunk_index": 0, "meta/episodes/file_index": 0, "source/job": e["dir"].name}
        for feat, arr in (("action", ac), ("observation.state", st), ("timestamp", np.arange(n) / fps),
                          ("frame_index", np.arange(n)), ("episode_index", np.full(n, k)),
                          ("index", np.arange(offset, offset + n)), ("task_index", np.full(n, ti))):
            for sk, sv in stats(arr).items():
                meta[f"stats/{feat}/{sk}"] = sv
        for sk, sv in ist.items():
            meta[f"stats/{VIDEO_KEY}/{sk}"] = sv
        ep_rows.append(meta)
        offset += n
        t_acc += n / fps
        if progress:
            progress(0.5 * (k + 1) / len(eps))
    # data
    vt = pa.list_(pa.float32(), dim)
    table = pa.table({
        "action": pa.array([r[0].tolist() for r in rows], type=vt),
        "observation.state": pa.array([r[1].tolist() for r in rows], type=vt),
        "timestamp": pa.array([r[2] for r in rows], type=pa.float32()),
        "frame_index": pa.array([r[3] for r in rows], type=pa.int64()),
        "episode_index": pa.array([r[4] for r in rows], type=pa.int64()),
        "index": pa.array([r[5] for r in rows], type=pa.int64()),
        "task_index": pa.array([r[6] for r in rows], type=pa.int64()),
    })
    (out / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(table, out / "data" / "chunk-000" / "file-000.parquet")
    # video (all episodes in one file, like LeRobot's own writer)
    codec = write_video(out / "videos" / VIDEO_KEY / "chunk-000" / "file-000.mp4", all_frames, fps)
    if progress:
        progress(0.9)
    # meta
    (out / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist(ep_rows), out / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    pd.DataFrame({"task": tasks, "task_index": list(range(len(tasks)))}).set_index("task").to_parquet(
        out / "meta" / "tasks.parquet")
    st_all = np.concatenate([e["state"] for e in eps])
    ac_all = np.concatenate([e["action"] for e in eps])
    n_all = len(rows)
    gstats = {"action": stats(ac_all), "observation.state": stats(st_all), VIDEO_KEY: merge_image_stats(img_stats_l),
              "timestamp": stats([r[2] for r in rows]), "frame_index": stats([r[3] for r in rows]),
              "episode_index": stats([r[4] for r in rows]), "index": stats(np.arange(n_all)),
              "task_index": stats([r[6] for r in rows])}
    (out / "meta" / "stats.json").write_text(json.dumps(gstats, indent=2))
    vid = {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
           "info": {"video.height": h, "video.width": w, "video.codec": codec, "video.pix_fmt": "yuv420p",
                    "video.is_depth_map": False, "video.fps": fps, "video.channels": 3, "has_audio": False}}
    info = {
        "codebase_version": "v3.0", "robot_type": robot_type, "total_episodes": len(eps), "total_frames": n_all,
        "total_tasks": len(tasks), "chunks_size": 1000, "data_files_size_in_mb": 100, "video_files_size_in_mb": 500,
        "fps": fps, "splits": {"train": f"0:{len(eps)}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "action": {"dtype": "float32", "shape": [dim], "names": names},
            "observation.state": {"dtype": "float32", "shape": [dim], "names": names},
            VIDEO_KEY: vid,
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (out / "meta" / "info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    log(f"LeRobot v3.0 데이터셋: {out} (에피소드 {len(eps)}, 프레임 {n_all}, 상태 {dim}차원, 영상 {codec})")
    if progress:
        progress(1.0)
    return out
