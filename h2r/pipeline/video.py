"""Video in/out with PyAV only (FFmpeg is the one licence exception: used unmodified, through PyAV).

Never calls the libx264/libx265 encoders. Output videos are AV1 (SVT-AV1, then libaom), with VP9 as a last resort.
"""
from __future__ import annotations

import os
from fractions import Fraction
from pathlib import Path

import numpy as np

os.environ.setdefault("SVT_LOG", "1")  # SVT-AV1: errors only
ENCODERS = ("libsvtav1", "libaom-av1", "libvpx-vp9")


def probe(path):
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        fps = float(s.average_rate or s.guessed_rate or 30)
        n = s.frames or 0
        dur = float(s.duration * s.time_base) if s.duration else (float(c.duration) / 1e6 if c.duration else 0.0)
        rot = 0
        try:
            rot = int(s.metadata.get("rotate", 0)) if s.metadata else 0
        except (TypeError, ValueError):
            rot = 0
        return {"fps": fps, "frames": n or int(round(dur * fps)), "duration": dur, "width": s.width,
                "height": s.height, "codec": s.codec_context.name, "rotate": rot}


def _resize(img, max_side):
    from PIL import Image

    h, w = img.shape[:2]
    if max_side and max(h, w) > max_side:
        s = max_side / max(h, w)
        nw, nh = int(round(w * s / 2) * 2), int(round(h * s / 2) * 2)
        return np.asarray(Image.fromarray(img).resize((nw, nh), Image.BILINEAR))
    if w % 2 or h % 2:  # yuv420 needs even sizes
        return img[: h - h % 2, : w - w % 2]
    return img


def read_frames(path, fps=None, max_side=960, start=0.0, end=None):
    """Decode to RGB uint8 frames, resampled to fps (None = source rate). Returns (frames list, fps)."""
    import av

    out = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        src_fps = float(s.average_rate or s.guessed_rate or 30)
        fps = fps or src_fps
        step = 1.0 / fps
        next_t = start
        for frame in c.decode(s):
            if frame.pts is None:
                continue
            t = float(frame.pts * s.time_base)
            if t + 1e-6 < next_t:
                continue
            if end is not None and t > end:
                break
            img = frame.to_ndarray(format="rgb24")
            img = _resize(img, max_side)
            while next_t <= t + 1e-6:
                out.append(img)
                next_t += step
    return out, fps


def write_video(path, frames, fps, crf=30, codec=None):
    """Write RGB frames as AV1 mp4 (yuv420p). Returns the codec used."""
    import av

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [codec] if codec else [c for c in ENCODERS if c in av.codecs_available]
    if not names:
        raise RuntimeError("PyAV에 AV1/VP9 인코더가 없습니다 (libsvtav1, libaom-av1, libvpx-vp9).")
    last = None
    for name in names:
        try:
            with av.open(str(path), "w") as c:
                rate = Fraction(fps).limit_denominator(1001)
                s = c.add_stream(name, rate=rate)
                h, w = frames[0].shape[:2]
                s.width, s.height, s.pix_fmt = w, h, "yuv420p"
                if name == "libsvtav1":
                    s.options = {"crf": str(crf), "preset": "8", "g": "2"}
                elif name == "libaom-av1":
                    s.options = {"crf": str(crf), "cpu-used": "8", "row-mt": "1", "g": "2"}
                else:
                    s.options = {"crf": str(crf), "b": "0", "deadline": "realtime", "cpu-used": "8", "g": "2"}
                for img in frames:
                    for p in s.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(img), format="rgb24")):
                        c.mux(p)
                for p in s.encode():
                    c.mux(p)
            return {"libsvtav1": "av1", "libaom-av1": "av1", "libvpx-vp9": "vp9"}[name]
        except Exception as exc:  # noqa: BLE001 - try the next encoder
            last = exc
            path.unlink(missing_ok=True)
    raise RuntimeError(f"영상 저장 실패: {last}")


def save_npz_frames(path, frames):
    np.savez_compressed(path, frames=np.stack(frames))


def load_npz_frames(path):
    return list(np.load(path)["frames"])
