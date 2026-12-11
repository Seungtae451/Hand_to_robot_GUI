"""Hand + forearm masks.

"keypoints" method (CPU, no model): thick bones, palm polygon and a forearm band from the 21 landmarks.
It over-covers on purpose: the inpainting step fills whatever is masked, and a robot is drawn on top.
SAM2 (Apache-2.0) is planned as the precise method for the GPU version.
"""
from __future__ import annotations

import numpy as np

from .hands import BONES

PALM = [0, 1, 5, 9, 13, 17]


def _forearm_end(p, w, h):
    """Point where the forearm leaves the image: from the wrist, away from the middle knuckle."""
    wr = p[0]
    d = wr - p[9]
    n = np.linalg.norm(d)
    if n < 1e-6:
        return wr
    d = d / n
    ts = []
    for k, lim in ((0, w), (1, h)):
        if d[k] > 1e-6:
            ts.append((lim - wr[k]) / d[k])
        elif d[k] < -1e-6:
            ts.append(-wr[k] / d[k])
    t = max(0.0, min(ts)) if ts else 0.0
    return wr + d * (t + 20)


def keypoint_mask(shape, hands, i, scale=1.0, forearm=True):
    from PIL import Image, ImageDraw

    h, w = shape[:2]
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for side in ("right", "left"):
        hs = hands.get(side)
        if hs is None or not hs["valid"][i]:
            continue
        p = hs["px"][i]
        palm_w = max(np.linalg.norm(p[5] - p[17]), np.linalg.norm(p[0] - p[9]) * 0.6, 8.0)
        fw = int(max(4, 0.45 * palm_w * scale))
        d.polygon([tuple(p[k]) for k in PALM], fill=255)
        for a, b in BONES:
            d.line([tuple(p[a]), tuple(p[b])], fill=255, width=fw)
        for q in p:
            r = fw * 0.6
            d.ellipse([q[0] - r, q[1] - r, q[0] + r, q[1] + r], fill=255)
        if forearm:
            e = _forearm_end(p, w, h)
            d.line([tuple(p[0]), tuple(e)], fill=255, width=int(palm_w * 1.15 * scale))
    return np.asarray(im) > 0


def dilate(mask, px):
    if px <= 0:
        return mask
    from scipy.ndimage import binary_dilation

    yy, xx = np.mgrid[-px:px + 1, -px:px + 1]
    return binary_dilation(mask, structure=(xx ** 2 + yy ** 2) <= px * px)


def make_masks(frames, hands, dilate_px=8, scale=1.0, progress=None):
    out = []
    n = len(frames)
    for i, f in enumerate(frames):
        m = keypoint_mask(f.shape, hands, i, scale=scale)
        out.append(dilate(m, dilate_px))
        if progress and (i % 20 == 0 or i == n - 1):
            progress((i + 1) / n)
    # Hands missed for a frame or two still need masking: union with neighbours.
    stacked = np.stack(out)
    for i in range(n):
        if not stacked[i].any():
            nb = [stacked[j] for j in (i - 1, i + 1, i - 2, i + 2) if 0 <= j < n and stacked[j].any()]
            if nb:
                out[i] = np.logical_or.reduce(nb)
    return out


def overlay(img, mask, color=(255, 60, 60), alpha=0.45):
    o = img.astype(np.float32).copy()
    o[mask] = o[mask] * (1 - alpha) + np.array(color) * alpha
    return o.astype(np.uint8)
