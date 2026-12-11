#!/usr/bin/env python3
"""Hand to Robot GUI: a video of your own hands doing a task -> the same video with the robot doing it, plus robot
joint data as a LeRobot dataset.

Run:   bash scripts/run_gui.sh            -> http://127.0.0.1:7890/
The server binds 127.0.0.1 only and makes no network requests. Each job runs `python -m h2r.pipeline.run` in its own
process; its files are in runs/<job>/.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from h2r.pipeline import camera as C  # noqa: E402
from h2r.pipeline.run import DEFAULTS, LABELS, STAGES  # noqa: E402

RUNS = ROOT / "runs"
DATASETS = ROOT / "datasets"
UPLOADS = ROOT / "uploads"
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi"}
MAX_UPLOAD = 20 * 1024 ** 3
LOCK = threading.RLock()
PROCS: dict[str, subprocess.Popen] = {}
ALLOWED: set[str] = set()
DS_JOBS: dict[str, dict] = {}
CHECKS = {"items": [], "busy": False}


def slug(s, fallback="job"):
    s = re.sub(r"[^0-9A-Za-z가-힣_-]+", "_", (s or "").strip()).strip("_")[:40]
    return s or fallback


def safe_child(base: Path, rel: str) -> Path:
    p = (base / rel).resolve()
    if not str(p).startswith(str(base.resolve()) + os.sep):
        raise ValueError("잘못된 경로")
    return p


def robots():
    out = []
    for d in sorted((ROOT / "robots").iterdir()):
        f = d / "robot.json"
        if f.is_file():
            j = json.loads(f.read_text())
            if "arms" in j.get("spec", {}) and all(a.get("ee", {}).get("type") == "dexterous"
                                                   for a in j["spec"]["arms"].values()):
                out.append([j["id"], j.get("label", j["id"])])
    return out


# ------------------------------------------------------------------ jobs
def job_info(d: Path):
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").is_file() else {}
    st = {}
    if (d / "status.json").is_file():
        try:
            st = json.loads((d / "status.json").read_text())
        except ValueError:
            st = {}
    with LOCK:
        p = PROCS.get(d.name)
        running = p is not None and p.poll() is None
    state = st.get("state", "ready")
    if state == "running" and not running:
        state = "stopped"
    return {"id": d.name, "name": cfg.get("name", d.name), "created": cfg.get("created", ""), "state": state,
            "stage": st.get("stage"), "progress": st.get("progress", 0), "done": st.get("done", []),
            "error": st.get("error"), "running": running, "has_result": (d / "output" / "episode.npz").is_file(),
            "task": cfg.get("task", "")}


def list_jobs():
    if not RUNS.is_dir():
        return []
    ds = [d for d in RUNS.iterdir() if (d / "config.json").is_file()]
    return [job_info(d) for d in sorted(ds, key=lambda d: d.stat().st_mtime, reverse=True)]


def create_job(req):
    src = Path(req["video"]).resolve()
    if str(src) not in ALLOWED or not src.is_file():
        raise ValueError("영상을 먼저 올리거나 경로를 추가해 주세요.")
    RUNS.mkdir(exist_ok=True)
    base = time.strftime("%m%d_%H%M%S") + "_" + slug(req.get("name") or src.stem)
    d = RUNS / base
    (d / "input").mkdir(parents=True)
    dst = d / "input" / src.name
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)
    cfg = {k: req[k] for k in DEFAULTS if k in req}
    cfg["name"] = req.get("name") or src.stem
    cfg["created"] = time.strftime("%Y-%m-%d %H:%M")
    (d / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
    return d


def start_job(jid, start=None):
    d = safe_child(RUNS, jid)
    with LOCK:
        p = PROCS.get(jid)
        if p is not None and p.poll() is None:
            raise ValueError("이미 실행 중입니다.")
        cmd = [sys.executable, "-m", "h2r.pipeline.run", str(d)]
        if start:
            cmd += ["--from", start]
        env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"), PYTHONUNBUFFERED="1")
        log = open(d / "process.log", "a")
        PROCS[jid] = subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env,
                                      start_new_session=True)


def stop_job(jid):
    with LOCK:
        p = PROCS.get(jid)
    if p is None or p.poll() is not None:
        return
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(p.pid, sig)
        except ProcessLookupError:
            return
        try:
            p.wait(timeout=4)
            return
        except subprocess.TimeoutExpired:
            continue


def job_detail(jid, log_lines=200):
    d = safe_child(RUNS, jid)
    info = job_info(d)
    info["config"] = json.loads((d / "config.json").read_text())
    log = (d / "log.txt").read_text(errors="replace").splitlines() if (d / "log.txt").is_file() else []
    info["log"] = log[-log_lines:]
    files = []
    for sub in ("output", "work"):
        for f in sorted((d / sub).glob("*")) if (d / sub).is_dir() else []:
            if f.is_file():
                files.append({"rel": f"{sub}/{f.name}", "size": f.stat().st_size,
                              "mtime": int(f.stat().st_mtime)})
    info["files"] = files
    info["input"] = [f"input/{f.name}" for f in sorted((d / "input").iterdir())] if (d / "input").is_dir() else []
    s = d / "output" / "summary.json"
    info["summary"] = json.loads(s.read_text()) if s.is_file() else None
    return info


# ------------------------------------------------------------------ datasets
def build_dataset(req):
    from h2r.pipeline.lerobot import build

    ids = req.get("jobs") or []
    if not ids:
        raise ValueError("데이터셋에 넣을 작업을 고르세요.")
    dirs = [safe_child(RUNS, i) for i in ids]
    for d in dirs:
        if not (d / "output" / "episode.npz").is_file():
            raise ValueError(f"{d.name}: 아직 결과가 없습니다.")
    DATASETS.mkdir(exist_ok=True)
    name = slug(req.get("name"), "dataset")
    out = DATASETS / name
    key = name
    with LOCK:
        if DS_JOBS.get(key, {}).get("state") == "running":
            raise ValueError("같은 이름의 데이터셋을 만드는 중입니다.")
        DS_JOBS[key] = {"name": name, "state": "running", "progress": 0.0, "message": "", "path": str(out)}

    def work():
        try:
            build(dirs, out, overwrite=bool(req.get("overwrite")),
                  progress=lambda x: DS_JOBS[key].update(progress=x),
                  log=lambda m: DS_JOBS[key].update(message=m))
            DS_JOBS[key]["state"] = "done"
        except Exception as exc:  # noqa: BLE001
            DS_JOBS[key].update(state="failed", message=f"{type(exc).__name__}: {exc}")
    threading.Thread(target=work, daemon=True).start()
    return DS_JOBS[key]


def list_datasets():
    out = []
    if DATASETS.is_dir():
        for d in sorted(DATASETS.iterdir()):
            f = d / "meta" / "info.json"
            if f.is_file():
                j = json.loads(f.read_text())
                out.append({"name": d.name, "path": str(d), "episodes": j.get("total_episodes"),
                            "frames": j.get("total_frames"), "fps": j.get("fps")})
    return out


# ------------------------------------------------------------------ environment checks
def run_checks():
    with LOCK:
        if CHECKS["busy"]:
            return
        CHECKS["busy"] = True

    def work():
        code = r"""
import json, importlib, sys, types
res = []
def item(k, label, ok, detail, need="required", hint=""):
    res.append(dict(key=k, label=label, ok=ok, detail=detail, need=need, hint=hint))
for mod, label in [("numpy","numpy"),("scipy","scipy"),("mujoco","MuJoCo"),("trimesh","trimesh"),("lxml","lxml"),
                   ("PIL","Pillow"),("pyarrow","pyarrow"),("pandas","pandas")]:
    try:
        m = importlib.import_module(mod); item(mod, label, True, getattr(m, "__version__", "ok"))
    except Exception as e:
        item(mod, label, False, str(e), hint="bash scripts/setup.sh")
try:
    import av
    enc = [c for c in ("libsvtav1", "libaom-av1", "libvpx-vp9") if c in av.codecs_available]
    gpl = [c for c in ("libx264", "libx265") if c in av.codecs_available]
    item("av", "PyAV (FFmpeg)", bool(enc), f"{av.__version__}, 인코더 {', '.join(enc) or '없음'}"
         + (f" · GPL 코덱 포함: {', '.join(gpl)}" if gpl else " · GPL 코덱 없음"),
         hint="bash scripts/setup.sh")
except Exception as e:
    item("av", "PyAV (FFmpeg)", False, str(e), hint="bash scripts/setup.sh")
try:
    sys.path.insert(0, sys.argv[1])
    from h2r.pipeline.hands import _import_mediapipe
    mp_, _, _ = _import_mediapipe(); item("mediapipe", "MediaPipe", True, getattr(mp_, "__version__", "ok"))
except Exception as e:
    item("mediapipe", "MediaPipe", False, str(e), hint="bash scripts/setup.sh")
from pathlib import Path
mp = Path(sys.argv[1]) / "models" / "hand_landmarker.task"
item("model", "손 모델 (hand_landmarker.task)", mp.is_file(), str(mp), hint="bash scripts/setup.sh")
try:
    import mujoco
    m = mujoco.MjModel.from_xml_string("<mujoco><worldbody><geom size='.1'/></worldbody></mujoco>")
    r = mujoco.Renderer(m, 32, 32); r.update_scene(mujoco.MjData(m)); r.render(); r.close()
    import os; item("gl", "화면 없이 렌더링 (MuJoCo " + os.environ.get("MUJOCO_GL", "") + ")", True, "ok")
except Exception as e:
    item("gl", "화면 없이 렌더링", False, str(e)[:200], hint="sudo apt-get install -y libegl1 libgles2  (또는 MUJOCO_GL=osmesa + libosmesa6)")
# ---- GPU stages (optional)
try:
    import torch
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        item("cuda", "CUDA GPU", True, f"{p.name}, {p.total_memory / 2**30:.0f} GB, torch {torch.__version__}", "optional")
    else:
        item("cuda", "CUDA GPU", False, f"torch {torch.__version__}, GPU 안 보임", "optional", "nvidia-smi 확인, CUDA판 torch 설치 (scripts/setup_gpu.sh)")
except Exception as e:
    item("cuda", "CUDA GPU", False, "torch 미설치", "optional", "bash scripts/setup_gpu.sh")
from h2r.gpu import sam2_mask, vace_inpaint, da3_camera
for k, label, f in [("sam2", "SAM2 손 마스크", lambda: sam2_mask.available()),
                    ("vace", "VACE 손 지우기", vace_inpaint.available),
                    ("da3", "DA3 카메라 움직임", da3_camera.available)]:
    try:
        ok, why = f()
    except Exception as e:
        ok, why = False, str(e)[:200]
    item(k, label, ok, why, "optional", "" if ok else "bash scripts/setup_gpu.sh")
print(json.dumps(res))
"""
        env = dict(os.environ, MUJOCO_GL=os.environ.get("MUJOCO_GL", "egl"))
        try:
            r = subprocess.run([sys.executable, "-c", code, str(ROOT)], capture_output=True, text=True, timeout=120,
                               env=env)
            items = json.loads(r.stdout.strip().splitlines()[-1]) if r.stdout.strip() else [
                {"key": "err", "label": "점검 실패", "ok": False, "detail": r.stderr[-300:], "need": "required"}]
        except Exception as exc:  # noqa: BLE001
            items = [{"key": "err", "label": "점검 실패", "ok": False, "detail": str(exc), "need": "required"}]
        with LOCK:
            CHECKS["items"], CHECKS["busy"] = items, False
    threading.Thread(target=work, daemon=True).start()


def state():
    return {"jobs": list_jobs(), "robots": robots(), "presets": [[k, v["label"]] for k, v in C.PRESETS.items()],
            "defaults": DEFAULTS, "stages": [[s, LABELS[s]] for s in STAGES], "datasets": list_datasets(),
            "ds_jobs": list(DS_JOBS.values()), "checks": CHECKS["items"], "checks_busy": CHECKS["busy"],
            "root": str(ROOT)}


# ------------------------------------------------------------------ HTTP
class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send(self, body, ctype, status=200, extra=None):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def reply(self, data, status=200):
        if status == 403:
            self.close_connection = True
        self.send(json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def host_ok(self):
        return self.headers.get("Host", "").split(":")[0] in ("127.0.0.1", "localhost")

    def send_file(self, path: Path):
        size = path.stat().st_size
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix.lower() in (".txt", ".json", ".log", ".md"):
            ctype = "text/plain; charset=utf-8"
        start, end, status = 0, size - 1, 200
        rng = self.headers.get("Range", "")
        if rng.startswith("bytes="):
            a, _, b = rng[6:].split(",")[0].partition("-")
            if a:
                start, end = int(a), (int(b) if b else size - 1)
            elif b:
                start = max(0, size - int(b))
            end = min(end, size - 1)
            if start > end:
                return self.send(b"", ctype, 416, {"Content-Range": f"bytes */{size}"})
            status = 206
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with open(path, "rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def do_GET(self):
        if not self.host_ok():
            return self.reply({"error": "Forbidden"}, 403)
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                self.send((Path(__file__).parent / "page.html").read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self.reply(state())
            elif url.path == "/api/job":
                self.reply(job_detail(q["id"]))
            elif url.path == "/api/media":
                if "job" in q:
                    p = safe_child(safe_child(RUNS, q["job"]), q["rel"])
                else:
                    p = Path(q["path"]).resolve()
                    if str(p) not in ALLOWED:
                        raise ValueError("허용되지 않은 파일")
                if not p.is_file():
                    return self.reply({"error": "Not found"}, 404)
                self.send_file(p)
            else:
                self.reply({"error": "Not found"}, 404)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:  # noqa: BLE001
            self.reply({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def do_POST(self):
        if not self.host_ok():
            return self.reply({"error": "Forbidden"}, 403)
        path = urlparse(self.path).path
        ctype = self.headers.get("Content-Type", "").split(";")[0]
        try:
            if path == "/api/upload":
                # Raw bytes; the custom header forces a CORS preflight so other sites cannot post here.
                if ctype != "application/octet-stream" or self.headers.get("X-H2R") != "1":
                    return self.reply({"error": "Forbidden"}, 403)
                return self.reply(self.upload())
            if ctype != "application/json":
                return self.reply({"error": "Forbidden"}, 403)
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if path == "/api/addpath":
                p = Path(str(req.get("path", "")).strip()).expanduser().resolve()
                if not p.is_file():
                    raise ValueError(f"파일이 없습니다: {p}")
                if p.suffix.lower() not in VIDEO_EXT:
                    raise ValueError("영상 파일이 아닙니다.")
                ALLOWED.add(str(p))
                return self.reply({"path": str(p), "name": p.name, "size": p.stat().st_size})
            if path == "/api/create":
                d = create_job(req)
                if req.get("start_now", True):
                    start_job(d.name)
                return self.reply({"id": d.name, "jobs": list_jobs()})
            if path == "/api/start":
                start_job(req["id"], req.get("from") or None)
                return self.reply({"ok": True})
            if path == "/api/config":
                d = safe_child(RUNS, req["id"])
                cfg = json.loads((d / "config.json").read_text())
                cfg.update({k: v for k, v in req.get("config", {}).items() if k in DEFAULTS or k == "name"})
                (d / "config.json").write_text(json.dumps(cfg, indent=1, ensure_ascii=False))
                return self.reply({"ok": True})
            if path == "/api/stop":
                stop_job(req["id"])
                return self.reply({"ok": True})
            if path == "/api/delete":
                stop_job(req["id"])
                shutil.rmtree(safe_child(RUNS, req["id"]))
                return self.reply({"jobs": list_jobs()})
            if path == "/api/dataset":
                return self.reply(build_dataset(req))
            if path == "/api/checks":
                run_checks()
                return self.reply({"ok": True})
            self.reply({"error": "Not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            self.reply({"error": f"{type(exc).__name__}: {exc}"}, 400)

    def upload(self):
        name = Path(parse_qs(urlparse(self.path).query).get("name", ["video.mp4"])[0]).name
        if Path(name).suffix.lower() not in VIDEO_EXT:
            raise ValueError("영상 파일만 올릴 수 있습니다 (mp4, mov, mkv, webm, avi).")
        length = int(self.headers.get("Content-Length", 0))
        if length <= 0 or length > MAX_UPLOAD:
            raise ValueError("파일 크기")
        UPLOADS.mkdir(exist_ok=True)
        dst = UPLOADS / f"{time.strftime('%Y%m%d_%H%M%S')}_{slug(Path(name).stem, 'video')}{Path(name).suffix.lower()}"
        tmp = dst.with_suffix(dst.suffix + ".part")
        left = length
        with open(tmp, "wb") as f:
            while left > 0:
                chunk = self.rfile.read(min(1 << 20, left))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left:
            tmp.unlink(missing_ok=True)
            raise ValueError("업로드가 중간에 끊겼습니다.")
        tmp.replace(dst)
        ALLOWED.add(str(dst.resolve()))
        return {"path": str(dst.resolve()), "name": name, "size": dst.stat().st_size}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=7890)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    for d in (UPLOADS,):
        if d.is_dir():
            ALLOWED.update(str(p.resolve()) for p in d.iterdir() if p.suffix.lower() in VIDEO_EXT)
    run_checks()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Hand to Robot GUI: {url}  (이 PC에서만 접속)", flush=True)
    if not a.no_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
