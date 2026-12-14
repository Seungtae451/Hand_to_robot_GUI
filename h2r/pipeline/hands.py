"""Hand keypoints with MediaPipe Hand Landmarker (code and model: Apache-2.0).

The mediapipe pip package declares opencv-contrib-python (bundles FFmpeg), sounddevice, matplotlib and certifi
(MPL-2.0), but the hand landmarker does not use them. We install mediapipe with --no-deps and stub those modules before import.
Model file: hand_landmarker.task from storage.googleapis.com/mediapipe-models (downloaded by setup.sh).
"""
from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/"
             "hand_landmarker.task")


def _import_mediapipe():
    # Stubs for modules mediapipe imports but the hand landmarker never uses. certifi (MPL-2.0) is only asked for a
    # CA bundle path for downloads; models here are local files.
    for name in ("cv2", "sounddevice", "matplotlib", "matplotlib.pyplot", "certifi"):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                mod = types.ModuleType(name)
                # a real spec: libraries that later ask importlib.util.find_spec(name) (diffusers, transformers, Wan)
                # raise ValueError on a module whose __spec__ is None
                mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
                if name == "certifi":
                    mod.where = lambda: "/etc/ssl/certs/ca-certificates.crt"
                sys.modules[name] = mod
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    return mp, vision, BaseOptions


def enhance(img):
    """Auto contrast + mild gamma. Helps MediaPipe on dark, low-contrast footage (head cameras indoors)."""
    x = img.astype(np.float32)
    lo, hi = np.percentile(x, 1), np.percentile(x, 99.5)
    if hi - lo < 1:
        return img
    x = np.clip((x - lo) / (hi - lo), 0, 1) ** 0.75
    return (x * 255).astype(np.uint8)


def detect(frames, fps, mirrored=False, min_conf=0.3, enhance_contrast=True, progress=None):
    """Run the landmarker in VIDEO mode.

    Returns dict side -> {"px": (N,21,2) pixels, "world": (N,21,3) metres, "score": (N,), "valid": (N,) bool}.
    Checked on a normal (non-mirrored) head-camera video: MediaPipe Tasks' label is the true hand there, so the
    label is only swapped for mirrored (selfie) input. A label that flips while the hand stays in place is fixed
    by keeping each side's track continuous.
    """
    mp, vision, BaseOptions = _import_mediapipe()
    if not MODEL.is_file():
        raise FileNotFoundError(f"손 모델이 없습니다: {MODEL} (setup.sh가 내려받습니다)")
    opt = vision.HandLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(MODEL)), num_hands=2,
                                       running_mode=vision.RunningMode.VIDEO,
                                       min_hand_detection_confidence=min_conf, min_hand_presence_confidence=min_conf,
                                       min_tracking_confidence=min_conf)
    n = len(frames)
    h, w = frames[0].shape[:2]
    out = {s: {"px": np.zeros((n, 21, 2)), "world": np.zeros((n, 21, 3)), "score": np.zeros(n),
               "valid": np.zeros(n, bool)} for s in ("right", "left")}
    dets = []
    with vision.HandLandmarker.create_from_options(opt) as lm:
        for i, img in enumerate(frames):
            src = enhance(img) if enhance_contrast else img
            r = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(src)),
                                    int(round(i * 1000.0 / fps)))
            cur = []
            for k in range(len(r.hand_landmarks)):
                cat = r.handedness[k][0]
                side = cat.category_name.lower()
                if mirrored:
                    side = "left" if side == "right" else "right"
                cur.append({"side": side, "score": cat.score,
                            "px": np.array([[p.x * w, p.y * h] for p in r.hand_landmarks[k]]),
                            "world": np.array([[p.x, p.y, p.z] for p in r.hand_world_landmarks[k]])})
            dets.append(cur)
            if progress and (i % 10 == 0 or i == n - 1):
                progress((i + 1) / n)
    _assign(dets, out, w)
    _merge_ghost_side(out)
    return out


def _merge_ghost_side(out, frac=0.15, min_frames=15):
    """One-handed videos: MediaPipe now and then calls the only hand the other side for a few frames, which made
    the robot's unused arm jump in. A side seen in fewer than `min_frames` frames and fewer than `frac` of the
    other side's frames is a ghost: its frames go to the main side where that side has no detection, and are
    dropped otherwise. Returns the ghost side or None."""
    n = {s: int(out[s]["valid"].sum()) for s in out}
    main = max(n, key=n.get)
    ghost = "left" if main == "right" else "right"
    if n[ghost] == 0 or n[ghost] >= min_frames or n[ghost] >= frac * n[main]:
        return None
    g, m = out[ghost], out[main]
    move = g["valid"] & ~m["valid"]
    for k in ("px", "world", "score"):
        m[k][move] = g[k][move]
    m["valid"][move] = True
    for k in ("px", "world", "score"):
        g[k][:] = 0
    g["valid"][:] = False
    return ghost


def _assign(dets, out, width, look=10):
    """Give each detection a side. MediaPipe's label sometimes flips for a frame or two while the hand stays put,
    so the label is only a prior (cost 0.15 * image width when overruled) next to the distance from where each
    side's wrist was in the last `look` frames."""
    last = {"right": None, "left": None}
    seen = {"right": -10 ** 9, "left": -10 ** 9}
    pen = 0.15 * width

    def cost(d, side, i):
        c = 0.0 if d["side"] == side else pen
        if last[side] is not None and i - seen[side] <= look:
            c += float(np.linalg.norm(d["px"][0] - last[side]))
        return c

    for i, cur in enumerate(dets):
        cur = sorted(cur, key=lambda d: -d["score"])[:2]
        if len(cur) == 1:
            d = cur[0]
            pick = [("right", d)] if cost(d, "right", i) <= cost(d, "left", i) else [("left", d)]
        elif len(cur) == 2:
            a, b = cur
            keep = cost(a, "right", i) + cost(b, "left", i)
            swap = cost(a, "left", i) + cost(b, "right", i)
            pick = [("right", a), ("left", b)] if keep <= swap else [("left", a), ("right", b)]
        else:
            pick = []
        for side, d in pick:
            o = out[side]
            o["px"][i], o["world"][i], o["score"][i], o["valid"][i] = d["px"], d["world"], d["score"], True
            last[side], seen[side] = d["px"][0], i


def save(path, hands):
    flat = {f"{s}_{k}": v for s, d in hands.items() for k, v in d.items()}
    np.savez_compressed(path, **flat)


def load(path):
    z = np.load(path)
    out = {}
    for key in z.files:
        s, k = key.split("_", 1)
        out.setdefault(s, {})[k] = z[key]
    return out


BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def draw(img, hands, i):
    """Overlay keypoints of frame i (for previews)."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    for side, col in (("right", (255, 120, 60)), ("left", (60, 180, 255))):
        hs = hands.get(side)
        if hs is None or not hs["valid"][i]:
            continue
        p = hs["px"][i]
        for a, b in BONES:
            d.line([tuple(p[a]), tuple(p[b])], fill=col, width=2)
        for q in p:
            d.ellipse([q[0] - 2, q[1] - 2, q[0] + 2, q[1] + 2], fill=(255, 255, 255))
    return np.asarray(im)
