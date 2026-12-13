"""Hand + forearm masks with SAM 2.1 video segmentation (code and weights: Apache-2.0).

Prompts come from the MediaPipe keypoints: on key frames (every `every` frames where a hand is seen, plus the first
and last sighting) each hand gets positive points on the wrist, knuckles, fingertips and the forearm, and SAM2
propagates the two objects through the video. The SAM2 mask is then joined with a thin keypoint mask so fingers that
SAM2 drops still get removed.
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from .. import ROOT

MODELS = ROOT / "models" / "sam2"
CHECKPOINTS = {
    "tiny": ("sam2.1_hiera_tiny.pt", "configs/sam2.1/sam2.1_hiera_t.yaml"),
    "small": ("sam2.1_hiera_small.pt", "configs/sam2.1/sam2.1_hiera_s.yaml"),
    "base_plus": ("sam2.1_hiera_base_plus.pt", "configs/sam2.1/sam2.1_hiera_b+.yaml"),
    "large": ("sam2.1_hiera_large.pt", "configs/sam2.1/sam2.1_hiera_l.yaml"),
}
URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/"
PROMPT_KP = [0, 5, 9, 13, 17, 4, 8, 12, 16, 20]


def random_weights():
    """H2R_RANDOM_WEIGHTS=1: untrained models, only to test the code path without the weights (results are noise)."""
    return os.environ.get("H2R_RANDOM_WEIGHTS") == "1"


def available(size="base_plus"):
    """(ok, reason)."""
    try:
        import importlib.util

        if importlib.util.find_spec("sam2") is None or importlib.util.find_spec("torch") is None:
            return False, "sam2/torch 미설치 (bash scripts/setup_gpu.sh)"
    except Exception as exc:  # noqa: BLE001
        return False, str(exc)
    ck = MODELS / CHECKPOINTS[size][0]
    if not ck.is_file() and not random_weights():
        return False, f"가중치 없음: {ck}"
    return True, str(ck)


def _forearm_point(p, w, h, frac=0.9):
    d = p[0] - p[9]
    q = p[0] + d * frac
    return np.clip(q, [1, 1], [w - 2, h - 2])


def build_prompts(hands, n, w, h, every=15):
    """{frame: {obj_id: (points (k,2), labels (k,))}} with obj 1 = right hand, 2 = left hand."""
    prompts = {}
    for obj, side in ((1, "right"), (2, "left")):
        hs = hands.get(side)
        if hs is None:
            continue
        idx = np.nonzero(hs["valid"])[0]
        if len(idx) == 0:
            continue
        keys = set(idx[::every].tolist()) | {int(idx[0]), int(idx[-1])}
        # also re-prompt where a hand comes back after a gap
        gaps = idx[1:][np.diff(idx) > 3]
        keys |= set(gaps.tolist())
        for i in sorted(keys):
            p = hs["px"][i]
            pts = [p[k] for k in PROMPT_KP] + [_forearm_point(p, w, h)]
            pts = np.clip(np.array(pts, dtype=np.float32), [0, 0], [w - 1, h - 1])
            other = hands.get("left" if side == "right" else "right")
            neg = []
            if other is not None and other["valid"][i]:
                neg = [other["px"][i][9]]  # the other hand's middle knuckle: not this object
            labels = np.array([1] * len(pts) + [0] * len(neg), dtype=np.int32)
            if neg:
                pts = np.vstack([pts, np.array(neg, dtype=np.float32)])
            prompts.setdefault(i, {})[obj] = (pts, labels)
    return prompts


def segment(frames, hands, size="base_plus", every=15, device=None, progress=None, log=print, checkpoint=None):
    """Return a list of boolean masks (union of both hands). checkpoint='random' builds an untrained model (self-check)."""
    from . import shims

    shims.install()
    import torch
    from PIL import Image
    from sam2.build_sam import build_sam2_video_predictor

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck, cfg = CHECKPOINTS[size]
    n = len(frames)
    h, w = frames[0].shape[:2]
    prompts = build_prompts(hands, n, w, h, every)
    out = [np.zeros((h, w), bool) for _ in range(n)]
    if not prompts:
        log("SAM2: 손이 검출된 프레임이 없어 마스크가 비었습니다.")
        return out
    tmp = Path(tempfile.mkdtemp(prefix="h2r_sam2_"))
    try:
        for i, f in enumerate(frames):
            Image.fromarray(f).save(tmp / f"{i:05d}.jpg", quality=95)
        log(f"SAM2 {size} ({device}), 프롬프트 프레임 {len(prompts)}개")
        ckp = None if checkpoint == "random" or (checkpoint is None and random_weights()) else str(checkpoint or MODELS / ck)
        pred = build_sam2_video_predictor(cfg, ckp, device=device)
        # SAM2 keeps its memory bank in bfloat16, so autocast is needed on CPU as well
        ac = torch.autocast("cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16)
        with torch.inference_mode(), ac:
            state = pred.init_state(video_path=str(tmp), offload_video_to_cpu=n > 600,
                                    offload_state_to_cpu=n > 600)
            for i, objs in sorted(prompts.items()):
                for obj, (pts, lab) in objs.items():
                    pred.add_new_points_or_box(state, frame_idx=int(i), obj_id=obj, points=pts, labels=lab)
            first = min(prompts)
            done = 0
            for reverse in (False, True):
                if reverse and first == 0:
                    break
                for fi, obj_ids, logits in pred.propagate_in_video(state, start_frame_idx=first, reverse=reverse):
                    m = (logits > 0.0).any(dim=0)[0].cpu().numpy()
                    out[fi] |= m
                    done += 1
                    if progress and done % 10 == 0:
                        progress(min(1.0, done / n))
        del pred, state
        if device == "cuda":
            torch.cuda.empty_cache()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return out


def download(size="base_plus"):
    import urllib.request

    MODELS.mkdir(parents=True, exist_ok=True)
    name = CHECKPOINTS[size][0]
    dst = MODELS / name
    if not dst.is_file():
        tmp = dst.with_suffix(".part")
        urllib.request.urlretrieve(URL + name, tmp)
        os.replace(tmp, dst)
    return dst
