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

## Not used, and why

| Project | Reason |
|---|---|
| mink (IK) | requires qpsolvers (LGPL-3.0). IK is implemented here with MuJoCo Jacobians. |
| lerobot (package) | requires opencv-python-headless (bundles FFmpeg) and torch. The v3.0 format is written directly; the result was checked to load with lerobot 0.7.1 in a separate environment. |
| dex-retargeting | depends on nlopt (LGPL parts). |
| quadprog | GPL-2.0. |
| WiLoR, HaMeR, Dyn-HaMR, MANO | non-commercial / registration. |
| SAM3 | Meta SAM licence (custom). SAM2 (Apache-2.0) is the planned mask model. |
| ProPainter, E2FGVI, DiffuEraser, LaMa | non-commercial or unclear weight licences. VACE + Wan2.1-VACE-1.3B (Apache-2.0) is the planned inpainter. |
| Depth Anything 3 LARGE/GIANT | CC BY-NC. DA3 BASE/SMALL/METRIC (Apache-2.0) are the planned models. |
| imageio-ffmpeg, opencv-python | bundle FFmpeg builds outside the approved exception. |

## Robot models (`robots/`)

| Folder | Source | Licence |
|---|---|---|
| `rby1/` | Rainbow Robotics rby1-sdk `models/rby1a/urdf` | Apache-2.0 (`robots/rby1/LICENSE`, `NOTICE`) |
| `dg5f/` | Tesollo dg5f_ros2 `dg5f_description` | BSD-3-Clause (`robots/dg5f/LICENSE`) |
| `rby1_dg5f/` | generated from the two above by `robots/tools/make_rby1_dg5f.py` | as above |

Copied from the Real_to_sim repository.
