"""Remove the hands from the video.

"plate" (CPU): for a fixed camera, each masked pixel is filled with the temporal median of that pixel over the frames
where it is not masked (the hands move, so the table shows through at some point). Pixels that are covered in every
frame are filled from the nearest uncovered pixel. Fast and exact for static scenes; objects that the hand moves
leave a ghost of their median position, and it is wrong for a moving (head-mounted) camera.
VACE + Wan2.1-VACE-1.3B (Apache-2.0, GPU) is planned as the general method.
"""
from __future__ import annotations

import numpy as np


def background_plate(frames, masks, max_samples=90):
    n = len(frames)
    idx = np.linspace(0, n - 1, min(n, max_samples)).round().astype(int)
    stack = np.stack([frames[i] for i in idx]).astype(np.float32)
    m = np.stack([masks[i] for i in idx])
    stack[m] = np.nan
    with np.errstate(all="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            plate = np.nanmedian(stack, axis=0)
    hole = np.isnan(plate[..., 0])
    if hole.any():
        from scipy.ndimage import distance_transform_edt

        if (~hole).any():
            _, (iy, ix) = distance_transform_edt(hole, return_indices=True)
            plate = plate[iy, ix]
        else:
            plate = np.nan_to_num(plate, nan=128.0)
    return plate.astype(np.uint8), hole


def feather(mask, px=4):
    from scipy.ndimage import gaussian_filter

    return np.clip(gaussian_filter(mask.astype(np.float32), px), 0, 1)


def fill_with_plate(frames, masks, plate, feather_px=3, progress=None):
    out = []
    n = len(frames)
    for i, (f, m) in enumerate(zip(frames, masks)):
        if not m.any():
            out.append(f)
            continue
        a = np.maximum(feather(m, feather_px), m.astype(np.float32))[..., None]
        out.append((f * (1 - a) + plate * a).astype(np.uint8))
        if progress and (i % 20 == 0 or i == n - 1):
            progress((i + 1) / n)
    return out
