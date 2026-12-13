"""Remove the hands with VACE video inpainting: Wan2.1 code + Wan2.1-VACE-1.3B weights (both Apache-2.0).

The masked video is cut into chunks of up to 81 frames (Wan works on 4k+1 frames). Consecutive chunks overlap by a
few frames: the overlap frames are given to the model as already-known (mask 0) frames taken from the previous
chunk's result, so the filled background stays consistent across chunk borders. Frames are scaled to about 480x832
pixels (multiples of 16) for the model, and only the masked area of the original frames is replaced (feathered),
so the rest of the image keeps its full resolution and is never touched by the model.
Needs a CUDA GPU (Wan's code is CUDA-only).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from .. import ROOT

MODEL_DIR = ROOT / "models" / "Wan2.1-VACE-1.3B"
HF_REPO = "Wan-AI/Wan2.1-VACE-1.3B"
NEEDED = ["diffusion_pytorch_model.safetensors", "models_t5_umt5-xxl-enc-bf16.pth", "Wan2.1_VAE.pth", "config.json"]
PROMPT = "an empty scene without people, no hands, no arms, static objects, natural lighting"
NEG_EXTRA = "hand, hands, fingers, arm, arms, person, body parts, blurry, distorted"


def available():
    """(ok, reason)."""
    import importlib.util

    for mod in ("torch", "wan"):
        if importlib.util.find_spec(mod) is None:
            return False, f"{mod} 미설치 (bash scripts/setup_gpu.sh)"
    import torch

    if not torch.cuda.is_available():
        return False, "CUDA GPU 없음 (VACE는 GPU 전용)"
    missing = [f for f in NEEDED if not (MODEL_DIR / f).is_file()]
    if missing:
        return False, f"가중치 없음: {MODEL_DIR}/{missing[0]}"
    return True, str(MODEL_DIR)


FULL_AREA = 480 * 832      # Wan2.1-VACE-1.3B's training resolution
MIN_AREA = int(0.6 * FULL_AREA)


def auto_area(w, h):
    """Model pixel count: the clip's own size (no point upsampling a 360p clip to 480p, and the time grows faster
    than the pixel count), but not much below the model's training resolution."""
    return int(min(FULL_AREA, max(MIN_AREA, w * h)))


def model_size(w, h, area=FULL_AREA, mult=16):
    """Model resolution (W, H) with the clip's aspect ratio, about `area` pixels, multiples of 16."""
    s = math.sqrt(area / (w * h))
    return max(mult, int(round(w * s / mult)) * mult), max(mult, int(round(h * s / mult)) * mult)


def plan_chunks(n, length=81, overlap=8):
    """[(start, end)] covering range(n); each chunk is at most `length` frames and overlaps the previous one."""
    assert (length - 1) % 4 == 0 and 0 <= overlap < length
    if n <= length:
        return [(0, n)]
    out, s = [], 0
    while True:
        e = min(n, s + length)
        out.append((s, e))
        if e == n:
            return out
        s = e - overlap


def _pad41(k):
    """Smallest 4m+1 >= k."""
    return k if (k - 1) % 4 == 0 else k + (4 - (k - 1) % 4)


def _resize(a, size, nearest=False):
    from PIL import Image

    return np.asarray(Image.fromarray(a).resize(size, Image.NEAREST if nearest else Image.BICUBIC))


def _dilate(m, px):
    if px <= 0:
        return m
    from scipy.ndimage import binary_dilation

    return binary_dilation(m, iterations=int(px))


def load_pipe(log=print, t5_cpu=None):
    """Build wan.vace.WanVace on cuda:0. T5 stays on the CPU when the GPU has less than 30 GB."""
    from . import shims

    shims.install()
    shims.patch_wan_attention()
    import torch
    from wan.configs import WAN_CONFIGS
    from wan.vace import WanVace

    if t5_cpu is None:
        t5_cpu = torch.cuda.get_device_properties(0).total_memory < 30 * 2 ** 30
    log(f"VACE 1.3B 불러오는 중 ({torch.cuda.get_device_name(0)}, T5 {'CPU' if t5_cpu else 'GPU'})")
    return WanVace(config=WAN_CONFIGS["vace-1.3B"], checkpoint_dir=str(MODEL_DIR), device_id=0, t5_cpu=t5_cpu)


def inpaint(frames, masks, pipe=None, prompt=PROMPT, steps=25, guide=5.0, seed=0, chunk=81, overlap=8, dilate_px=4,
            feather_px=3, area=None, progress=None, log=print):
    """frames: list of RGB uint8 (H, W, 3); masks: list of bool (H, W), True = remove. Returns list of RGB uint8."""
    import torch

    from ..pipeline.inpaint import feather

    n = len(frames)
    h, w = frames[0].shape[:2]
    W, H = model_size(w, h, area or auto_area(w, h))
    own = pipe is None
    if own:
        pipe = load_pipe(log)
    # moving the DiT and VAE to the CPU after every chunk only helps small GPUs
    offload = not torch.cuda.is_available() or torch.cuda.get_device_properties(0).total_memory < 40 * 2 ** 30
    device = getattr(pipe, "device", torch.device("cpu"))
    neg = (getattr(pipe, "sample_neg_prompt", "") + ", " + NEG_EXTRA).strip(", ")
    chunks = plan_chunks(n, chunk, overlap)
    log(f"VACE: {n} 프레임 → {len(chunks)}개 구간, 모델 해상도 {W}x{H}, {steps} 스텝")
    small = [None] * n          # model-resolution result per frame
    done_upto = 0               # frames [0, done_upto) already have a result
    for ci, (s, e) in enumerate(chunks):
        k = e - s
        F = _pad41(k)
        vid = np.zeros((F, H, W, 3), np.float32)
        msk = np.zeros((F, H, W), np.float32)
        any_hole = False
        for j in range(F):
            i = min(s + j, e - 1)
            if i < done_upto and small[i] is not None:      # overlap with the previous chunk: known frame
                vid[j] = small[i]
                continue
            f = _resize(frames[i], (W, H)).astype(np.float32)
            m = _dilate(_resize(masks[i].astype(np.uint8) * 255, (W, H), nearest=True) > 127, dilate_px)
            any_hole |= bool(m.any())
            f[m] = 127.5                                     # gray in the hole, as in VACE's inpainting inputs
            vid[j], msk[j] = f, m
        if not any_hole:
            for j in range(k):
                if small[s + j] is None:
                    small[s + j] = _resize(frames[s + j], (W, H)).astype(np.float32)
        else:
            src = torch.from_numpy(vid / 127.5 - 1.0).permute(3, 0, 1, 2).contiguous().to(device)
            src_m = torch.from_numpy(msk)[None].to(device)
            with torch.no_grad():
                out = pipe.generate(prompt, [src], [src_m], [None], size=(W, H), frame_num=F, sampling_steps=steps,
                                    guide_scale=guide, n_prompt=neg, seed=seed + ci, offload_model=offload)
            out = ((out.float().clamp(-1, 1) + 1) * 127.5).permute(1, 2, 3, 0).cpu().numpy()  # (F, H, W, 3)
            for j in range(k):
                if s + j >= done_upto:
                    small[s + j] = out[j]
        done_upto = e
        if progress:
            progress(e / n)
    if own:
        del pipe
        torch.cuda.empty_cache()
    result = []
    for i in range(n):
        m = masks[i]
        if not m.any():
            result.append(frames[i])
            continue
        big = _resize(np.clip(small[i], 0, 255).astype(np.uint8), (w, h)).astype(np.float32)
        a = np.maximum(feather(m, feather_px), m.astype(np.float32))[..., None]
        result.append((frames[i] * (1 - a) + big * a).round().astype(np.uint8))
    return result


def download():
    from huggingface_hub import snapshot_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(HF_REPO, local_dir=str(MODEL_DIR), ignore_patterns=["assets/*", "*.mp4", "*.png", "*.jpg"])
    return Path(MODEL_DIR)
