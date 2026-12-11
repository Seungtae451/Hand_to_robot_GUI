# Hand to Robot GUI — design

## Intent
The user films their own hands manipulating objects (fixed desk camera or head-mounted camera, plain RGB). The GUI
removes the hands, renders their robot (Rainbow RB-Y1 with Tesollo DG-5F-M hands, URDF from Real_to_sim) doing the
same motion from the same camera, composites it onto the hand-free video, and writes robot joint data as a LeRobot
v3.0 dataset. Company use: permissive licences only (THIRD_PARTY.md).

## Why not run LoongForge ego2dex as the engine
The research (project doc, 2026-12-11) picked baidu-baige/LoongForge `tools/ego2dex` (Apache-2.0) as the closest
open project. Reading it: ~34k lines built around a Panda dual arm (base search, acceptance checks, Sharpa-specific
mapping), zarr EgoVerse input, and dependencies that break the licence rule (quadprog GPL, qpsolvers LGPL through
mink, imageio-ffmpeg, opencv, SAM3, ProPainter, WiLoR/MANO). Swapping the robot and every model would touch most of
it. This repository keeps its stage structure (load → hands → mask → inpaint → retarget/render → LeRobot) and its
LeRobot v3.0 layout, but implements each stage small and replaceable.

## Pipeline (h2r/pipeline)
- `video.py`: PyAV decode/resample; encode AV1 (SVT-AV1 → libaom) or VP9. Never x264/x265.
- `hands.py`: MediaPipe Hand Landmarker, VIDEO mode, 2 hands. Optional auto-contrast (dark head-cam footage: 32→168
  hand detections of 366 on the test clip). Side assignment = MediaPipe label as a prior + wrist continuity
  (labels flip for a frame or two). Verified on a non-mirrored clip that the Tasks label is the true hand.
- `geometry.lift_hand`: MediaPipe world landmarks (metres, hand-centred, camera-aligned) placed in the camera frame
  by solving the translation that reprojects them onto the 2D landmarks (linear least squares). Scale comes from
  MediaPipe's average hand. Gaps ≤ 0.5 s interpolated, Savitzky–Golay smoothing.
- `mask.py`: bones, palm polygon, forearm band to the image border, dilated; neighbours fill one-frame misses.
- `inpaint.py`: temporal-median background plate (fixed camera only).
- `camera.py`: world = robot base frame. Presets put the camera relative to the robot (front / head / behind);
  `refine_camera` grid-searches a translation offset (±6 cm for head, ±25 cm otherwise) that minimises arm IK error
  on 8 sample frames.
- `robot.py`: URDF → MuJoCo via MjSpec. .dae/.stl split per material into coloured .obj parts, `<capsule>` collisions
  dropped, `fusestatic=false` so DG-5F palm/tip links exist. A `video_cam` with sensor intrinsics; MuJoCo's
  principal-point sign was measured (cam_intrinsic[2:] = [W/2 − cx, H/2 − cy]) and projection checked against
  pinhole maths.
- `retarget.py`: one hand frame definition for human and robot (x: wrist→middle knuckle, z: palm normal from
  index/ring knuckles). Arm: 7-DoF DLS to the human wrist position + hand orientation. Fingers: 20-DoF DLS on 15
  keypoints (PIP, DIP, tip per finger) in the hand frame, scaled by robot/human hand size. Self-test: random robot
  poses fed back as "human" keypoints are recovered to < 1 mm / 0.05°.
- `render.py`: RGB + segmentation from video_cam, alpha composite. Head preset hides the robot's head and upper
  torso (camera sits inside).
- `lerobot.py`: v3.0 layout written with pyarrow (data, episodes, tasks, stats) and one AV1 video per dataset.
  Checked to load and decode with lerobot 0.7.1 (`LeRobotDataset(..., video_backend="pyav")`).
- `run.py`: stage runner, `status.json` + `log.txt` for the GUI, `--from STAGE` re-runs.

## GUI (h2r/app.py, page.html)
Same model as Real_to_sim: stdlib `http.server` on 127.0.0.1, Host check against DNS rebinding, JSON POST only,
raw uploads need `X-H2R: 1` (forces a CORS preflight). Each job runs as its own process group (stop = SIGINT →
SIGTERM → SIGKILL). Dataset building runs in a thread.

## Verified here (cloud container, CPU only, no GPU)
- Full pipeline and GUI flow (Playwright: upload → run → dataset) on LoongForge's `examples/case_01` clip
  (head camera, 183 frames 640×480, Apache-2.0): ~1 min, right wrist error 34 mm, fingertips ~55 mm.
- `setup.sh` from a clean copy.

## Open items
1. VACE + Wan2.1-VACE-1.3B inpainting for moving cameras (its repo's requirements pull imageio-ffmpeg, decord and
   opencv; plan: call the model classes with our own PyAV I/O in a separate env).
2. DA3-BASE camera poses for head cameras; DA3METRIC depth for scale and robot-behind-object occlusion.
3. SAM2 masks.
4. Real RB-Y1 head-camera extrinsics and DG-5F mount yaw.
5. LGPL-only PyAV wheel (pending the owner's choice).
