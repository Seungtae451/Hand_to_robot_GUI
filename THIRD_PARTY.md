# Third-party code, models and assets

Rule for this repository (owner's decision, 2026-12-11): only permissive licences (MIT, Apache-2.0, BSD and similar)
for code **and** model weights, with nothing to sign, register or accept. No GPL/LGPL, no non-commercial, no
RAIL/custom model licences. The one approved exception is FFmpeg (LGPL), used unmodified through PyAV.
Checked against each project's LICENSE / PyPI metadata on 2026-12-11.

## Installed by setup.sh

| Package | Licence | Note |
|---|---|---|
| numpy, scipy, pandas, python-dateutil, tzdata | BSD-3-Clause (dateutil: Apache-2.0/BSD, tzdata: Apache-2.0) | numpy/scipy wheels bundle OpenBLAS (BSD) and libgfortran (GPL-3.0 with the GCC Runtime Library Exception, which allows use in any program) |
| mujoco (mujoco-core, mujoco-studio, mujoco-studio-wasm) | Apache-2.0 | deps glfw (MIT), PyOpenGL (BSD-style), websockets (BSD) |
| trimesh | MIT | |
| pycollada, lxml | BSD | |
| pillow | MIT-CMU (HPND) | |
| pyarrow | Apache-2.0 | |
| absl-py, flatbuffers | Apache-2.0 | mediapipe runtime deps |
| mediapipe 1.3.0 | Apache-2.0 | installed with `--no-deps`. Its declared deps are **not** installed: opencv-contrib-python (bundles FFmpeg), certifi (MPL-2.0), sounddevice, matplotlib. `hands.py` stubs them; the hand landmarker does not use them. |
| MediaPipe Hand Landmarker model (`hand_landmarker.task`) | Apache-2.0 | downloaded from storage.googleapis.com/mediapipe-models |
| av (PyAV) | BSD-3-Clause; bundles FFmpeg (LGPL) | **see below** |

### PyAV and FFmpeg

PyAV's PyPI wheels (checked 12.x to 19.x) bundle FFmpeg together with **libx264 and libx265 (GPL-2.0)** and gnutls/gmp
(LGPL). This code never calls the x264/x265 encoders (videos are written as AV1 with SVT-AV1/libaom (BSD) or VP9 with
libvpx (BSD)), but the GPL libraries are still on disk. An LGPL-only build (FFmpeg configured without `--enable-gpl`,
AV1/VP9 codecs only) can be dropped into `wheels/av-*.whl`; `setup.sh` installs it instead of the PyPI wheel.
The GUI's environment check shows whether GPL codecs are present.

## Installed by setup_gpu.sh (optional GPU stages)

| Package / model | Licence | Note |
|---|---|---|
| sam2 (facebookresearch/sam2 @ 2b90b9f) + SAM 2.1 checkpoints | Apache-2.0 (code and weights) | installed `--no-deps`, CUDA extension not built |
| depth-anything-3 (ByteDance-Seed @ 3d835ec) + DA3-BASE weights | Apache-2.0 (code and weights) | `--no-deps`; its declared deps evo (GPL-3.0), open3d, opencv, moviepy, gradio, pycolmap, xformers, e3nn, ... are not installed and are stubbed (`h2r/gpu/shims.py`). Only BASE is used: LARGE/GIANT weights are CC BY-NC. |
| wan (Wan-Video/Wan2.1 @ 9737cba) + Wan2.1-VACE-1.3B weights (incl. umT5-XXL encoder, tokenizer) | Apache-2.0 (code and weights) | `--no-deps`; easydict (LGPL-3.0), imageio-ffmpeg, decord, dashscope, gradio, flash_attn not installed (flash-attn is BSD but needs a CUDA build; PyTorch SDPA is used instead) |
| torch, torchvision, triton | BSD-3-Clause, MIT | |
| transformers, diffusers, accelerate, tokenizers, safetensors, huggingface_hub, sentencepiece | Apache-2.0 | |
| hydra-core, omegaconf, iopath, portalocker, einops, addict, ftfy, regex, psutil, and their small deps | MIT / BSD / Apache-2.0 | |
| **tqdm** | MPL-2.0 AND MIT | required by huggingface_hub, transformers, sam2, wan. Used unmodified. **Needs the owner's OK (MPL is weak copyleft).** |
| **certifi** | MPL-2.0 | CA bundle, required by requests/httpx (weight download). Used unmodified. **Needs the owner's OK.** |
| **nvidia-\* CUDA runtime libraries, cuda-toolkit** | NVIDIA software licence (proprietary, redistributable) | pulled in by every CUDA build of torch; the NVIDIA driver itself is under the same kind of licence. **Needs the owner's OK.** |

`scripts/license_audit.py` lists every installed distribution and flags the three items above.

## Not used, and why

| Project | Reason |
|---|---|
| mink (IK) | requires qpsolvers (LGPL-3.0). IK is implemented here with MuJoCo Jacobians. |
| lerobot (package) | requires opencv-python-headless (bundles FFmpeg) and torch. The v3.0 format is written directly; the result was checked to load with lerobot 0.7.1 in a separate environment. |
| dex-retargeting | depends on nlopt (LGPL parts). |
| quadprog | GPL-2.0. |
| WiLoR, HaMeR, Dyn-HaMR, MANO | non-commercial / registration. |
| SAM3 | Meta SAM licence (custom). SAM2 (Apache-2.0) is used. |
| ProPainter, E2FGVI, DiffuEraser, LaMa | non-commercial or unclear weight licences. VACE + Wan2.1-VACE-1.3B (Apache-2.0) is used. |
| Depth Anything 3 LARGE/GIANT | CC BY-NC. DA3-BASE (Apache-2.0) is used. |
| evo, easydict | GPL-3.0, LGPL-3.0 (imported by DA3 / Wan at module level; stubbed, never called). |
| imageio-ffmpeg, opencv-python | bundle FFmpeg builds outside the approved exception. |

## Robot models (`robots/`)

| Folder | Source | Licence |
|---|---|---|
| `rby1/` | Rainbow Robotics rby1-sdk `models/rby1a/urdf` | Apache-2.0 (`robots/rby1/LICENSE`, `NOTICE`) |
| `dg5f/` | Tesollo dg5f_ros2 `dg5f_description` | BSD-3-Clause (`robots/dg5f/LICENSE`) |
| `rby1_dg5f/` | generated from the two above by `robots/tools/make_rby1_dg5f.py` | as above |
| `dg5fs/` | Tesollo dg5f_s_ros2 `dg5f_s_description` (commit 14cef3b), renamed by `robots/tools/import_dg5fs.py` | BSD-3-Clause (`robots/dg5fs/LICENSE`) |
| `rby1_dg5fs/` | generated from `rby1/` + `dg5fs/` by `robots/tools/make_rby1_dg5f.py` | Apache-2.0 + BSD-3-Clause |

Copied from the Real_to_sim repository.

## Example videos (`examples/`)

| File | Source | License |
|---|---|---|
| `cc4d_10_16_spread.mp4`, `cc4d_10_16_pinch.mp4` | CaptainCook4D recording 10_16 (GoPro 360p), 10 s cuts re-encoded to AV1 | Apache-2.0, https://github.com/CaptainCook4D/downloader |
| `hocap_pick_place.mp4` | HO-Cap dataset (Wang et al., IRVL UT Dallas), subject_1/20231025_165502 HoloLens colour frames 0-134, resized to 640x360 and encoded to AV1. Data only; the GPL-3.0 HO-Cap toolkit is not used | CC BY 4.0, https://irvlutd.github.io/HOCap |
| `cc4d_4_43_pick_place.mp4` | CaptainCook4D recording 4_43 (GoPro 360p), 145.4-150.6 s cut re-encoded to AV1 | Apache-2.0, https://github.com/CaptainCook4D/downloader |
