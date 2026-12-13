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
- `posture.py`: squat torso_1/2/3 = (a, −2a, a) keeps the upper body orientation and lowers it (up to 70°, 0.46 m).
  `_fit_height` guesses a from the human fingertips, `_fit_height_final` re-measures the robot's own fingertips
  on the solved motion and corrects; upper body, arms and camera move by the same vector so the solve stays valid.
  Stored in `work/posture.json` and applied to `spec.home` by `run._spec` for render and sim.
- `retarget.limit_speed`: mean of forward and backward per-step clamps (each respects the limit, so the mean does),
  then contact refinement bounded by one step, twice.
- `sim.py`: whole-robot view (skybox, checker floor, table box, video camera glyph), self-collision on mesh
  hulls minus pairs already touching at home and minus same-side hand/arm contacts, table estimate, labels.
- `run.py`: stage runner, `status.json` + `log.txt` for the GUI, `--from STAGE` re-runs.

## GUI (h2r/app.py, page.html)
Same model as Real_to_sim: stdlib `http.server` on 127.0.0.1, Host check against DNS rebinding, JSON POST only,
raw uploads need `X-H2R: 1` (forces a CORS preflight). Each job runs as its own process group (stop = SIGINT →
SIGTERM → SIGKILL). Dataset building runs in a thread.

## Verified here (cloud container, CPU only, no GPU)
- Full pipeline and GUI flow (Playwright: upload → run → dataset) on LoongForge's `examples/case_01` clip
  (head camera, 183 frames 640×480, Apache-2.0): ~1 min, right wrist error 34 mm, fingertips ~55 mm.
- `setup.sh` from a clean copy.

## GPU stages (h2r/gpu)
- Same venv as the CPU app; installed by `scripts/setup_gpu.sh`. The three projects go in with `--no-deps` and
  `shims.install()` puts stand-ins in `sys.modules` for the modules they import but we never call (cv2 → Pillow resize,
  easydict, evo, open3d, ...). A meta-path finder turns any submodule of a stub into a stub too.
- Each stage has `available()`; `run.choose()` resolves `auto` (GPU method only with CUDA + weights, else CPU method,
  reason logged). An explicit GPU choice that cannot run is an error.
- `sam2_mask`: MediaPipe points as prompts (key frames every 15 frames + re-appearances, other hand as a negative
  point), propagate forward and backward, union with a thin keypoint mask.
- `vace_inpaint`: Wan's `WanVace.generate` is fed tensors directly (bypassing its file-based `prepare_source`), 81-frame
  chunks with 8 known overlap frames, ~480×832 model resolution, masked area pasted back feathered. `flash_attention`
  is replaced by SDPA when flash-attn is missing (`shims.patch_wan_attention`).
- `da3_camera` (stage `camera`, between inpaint and retarget): DA3-BASE on ≤48 key frames of the original video, poses
  slerp-interpolated, scale = median(hand metric depth / DA3 depth) at the hand points, then corrected by DA3's focal
  length. Writes `work/camera.npz` (traj, K) which retarget uses instead of the fixed trajectory / guessed K.
- `scripts/gpu_selfcheck.py`: synthetic clip checks (SAM2 IoU, VACE colour change, DA3 pan direction), optional full run
  on a user clip, report to `selfcheck_report.txt`.
- Tested here only on CPU: imports with stubs, SAM2 and DA3 with untrained weights (`H2R_RANDOM_WEIGHTS=1`) through the
  whole pipeline, a tiny random VaceWanModel forward with the SDPA patch, VACE chunking/paste-back with a fake model.

## Open items
1. Run `gpu_selfcheck.py` on the owner's RTX 6000 (no remote access; owner runs it).
2. DA3METRIC depth for robot-behind-object occlusion.
3. Owner's OK for tqdm / certifi (MPL-2.0) and the NVIDIA CUDA runtime in the GPU venv.
4. Real RB-Y1 head-camera extrinsics and DG-5F mount yaw.
5. LGPL-only PyAV wheel (pending the owner's choice).
6. Two-hand collision avoidance in the contact solve (CC4D 380 s clip: 39 / 300 frames hand-hand overlap).
7. Waist-lean posture as an alternative to the squat for head-camera clips.
