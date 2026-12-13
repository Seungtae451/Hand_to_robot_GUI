# Hand to Robot GUI

내 손으로 물건을 다루는 영상을 넣으면, 손을 지우고 그 자리에 **RB-Y1 + Tesollo DG-5F-M** 로봇이 같은 동작을 하는 영상을 만들고,
로봇 관절값(상태·액션)을 **LeRobot v3.0 데이터셋**으로 저장하는 로컬 브라우저 GUI입니다 (`http://127.0.0.1:7890/`).
화면 구성과 실행 방식은 [Real_to_sim](https://github.com/Seungtae451/Real_to_sim) GUI와 같습니다.

![GUI](docs/screen.png)

## 설치와 실행 (Linux x86_64)

```bash
git clone https://github.com/Seungtae451/Hand_to_robot_GUI.git && cd Hand_to_robot_GUI
bash scripts/setup.sh        # .venv, 패키지, MediaPipe 손 모델, 로봇 모델 변환
bash scripts/run_gui.sh      # http://127.0.0.1:7890/
```

- GPU 없이 CPU만으로 돌아갑니다. 6초(183프레임) 영상 하나에 약 1분 걸립니다.
- NVIDIA GPU가 있으면 아래 **GPU 단계**를 추가로 설치합니다.
- 화면 없는 서버에서는 `bash scripts/run_gui.sh --no-browser`로 띄우고 `ssh -L 7890:127.0.0.1:7890 <서버>`로 접속합니다.
- 렌더링은 MuJoCo의 EGL을 씁니다. NVIDIA 드라이버가 있으면 따로 할 일이 없고, 없으면 `sudo apt-get install -y libegl1 libgles2`.

## GPU 단계 (선택: SAM2 마스크, VACE 손 지우기, DA3 카메라 움직임)

```bash
PYTHON=python3.12 bash scripts/setup.sh     # 처음 설치라면 (GPU 단계는 Python 3.10~3.12 필요)
bash scripts/setup_gpu.sh                   # torch, SAM2, Depth Anything 3, Wan2.1 + 가중치 (약 21 GB)
.venv/bin/python scripts/gpu_selfcheck.py   # 이 PC에서 세 모델이 도는지 확인 → selfcheck_report.txt
.venv/bin/python scripts/gpu_selfcheck.py --video 내영상.mp4   # 내 영상으로 전체 파이프라인까지
.venv/bin/python scripts/gpu_selfcheck.py --video examples/cc4d_10_16_spread.mp4 --hfov 100   # 저장소에 든 예시 영상 (examples/README.md)
```

- 설치가 끝나면 GUI가 GPU 방식을 **자동으로** 씁니다 (고급 설정 → 손 마스크 / 손 지우기 / 카메라 움직임에서 바꿀 수 있음).
  GPU나 가중치가 없으면 CPU 방식으로 바뀌고 로그에 이유가 남습니다.
- torch는 Real_to_sim과 같은 GPU용 `2.7.0+cu128`로 고정해서 받습니다 (드라이버 570 이상). PyTorch 미러는 이 PC의 pip·uv 설정에서
  `pytorch`가 들어간 주소를 찾아 쓰고, 없으면 download.pytorch.org를 씁니다. 못 받으면 `TORCH_INDEX=<사내 PyTorch cu128 미러> bash scripts/setup_gpu.sh`.
  설치 끝에 CUDA 12.8 빌드가 맞는지 확인하고, CPU용이면 멈춥니다.
- 가중치 받기가 막힌 망이면 `HF_ENDPOINT=<미러>`를 쓰거나, 다른 PC에서 받아 `models/`에 같은 이름으로 넣습니다:
  `models/sam2/sam2.1_hiera_base_plus.pt`, `models/DA3-BASE/{config.json,model.safetensors}`,
  `models/Wan2.1-VACE-1.3B/{config.json,diffusion_pytorch_model.safetensors,models_t5_umt5-xxl-enc-bf16.pth,Wan2.1_VAE.pth,google/}`.
- VACE 메모리: GPU 메모리가 30 GB 미만이면 T5 문장 인코더를 CPU에 둡니다 (RAM 24 GB 이상 권장).
  Turing 세대(Quadro RTX 6000)는 bf16 연산이 느려 Ada 세대(RTX 6000 Ada)보다 몇 배 오래 걸립니다.

| 단계 | GPU 방식 | 하는 일 |
|---|---|---|
| 손·팔 마스크 | SAM2.1 base_plus | 21점을 프롬프트로 손·팔을 영상 전체에서 분할, 얇은 키포인트 마스크와 합침 |
| 손 지우기 | VACE + Wan2.1-VACE-1.3B | 81프레임 구간(겹침 8프레임)으로 영상 인페인팅, 마스크 영역만 원본에 붙임. 움직이는 카메라도 됨 |
| 카메라 움직임 | Depth Anything 3 BASE | 머리 착용 카메라의 프레임별 위치·방향과 초점거리 추정, 손 크기로 미터 스케일 맞춤 |
| 가림 처리 | Depth Anything 3 BASE | 손 지운 영상의 깊이를 손 위치로 미터 단위로 맞춰, 물체보다 뒤에 있는 로봇 부분(물체를 감싼 손가락 등)을 숨김 |

## 사용법

1. 가운데에 손 영상을 끌어 놓고, 카메라 방식을 고릅니다.
   - **책상 맞은편 고정 카메라**: 카메라가 사람 정면에서 사람을 보고 있는 영상
   - **머리 착용 카메라 (1인칭)**: 머리나 이마에 단 카메라
   - **어깨 너머 고정 카메라**: 사람 뒤쪽 위에서 내려다보는 영상
2. 카메라 화각(모르면 일반 웹캠 70°, 광각 액션캠 90~110°)과 할 일 문장을 넣고 시작합니다.
3. 오른쪽에서 단계별 진행을 보고, 가운데 탭에서 손 검출·마스크·손 지운 배경·로봇 합성 영상을 확인합니다.
   설정을 바꿔 특정 단계부터 다시 돌릴 수 있습니다 (`여기부터`).
4. 결과가 나온 작업들을 오른쪽에서 골라 **LeRobot 데이터셋**으로 묶습니다 → `datasets/<이름>/`.

## 처리 단계

| 단계 | 하는 일 | 사용하는 것 |
|---|---|---|
| 영상 읽기 | fps·해상도 맞춤 | PyAV (FFmpeg) |
| 손 21점 검출 | 양손 21점 2D + 미터 단위 3D, 왼손·오른손 추적 유지, 어두운 영상 자동 밝기 보정 | MediaPipe Hand Landmarker |
| 손·팔 마스크 | 21점으로 손가락·손바닥·팔뚝 영역 (GPU: SAM2) | 자체 구현 / SAM2.1 |
| 손 지우기 | 고정 카메라: 화소별 시간 중앙값 배경으로 채움 (GPU: VACE 영상 인페인팅) | 자체 구현 / Wan2.1-VACE-1.3B |
| 카메라 움직임 | 고정 카메라는 고정, 머리 착용 카메라는 프레임별 포즈 (GPU) | Depth Anything 3 BASE |
| 로봇 동작 계산 | 손을 카메라 좌표 3D로 복원 → 로봇 기준 좌표 → 로봇 위치 자동 보정 → 팔 7축 IK(손목 위치·손 방향) + 손가락 20축 리타게팅(관절·손끝 위치) | MuJoCo 자코비안 + 감쇠 최소제곱 (자체 구현) |
| 로봇 합성 | 같은 카메라 내부·외부 파라미터로 로봇을 렌더링해 배경에 합성 | MuJoCo 오프스크린 렌더링 |
| 로봇 시뮬레이션 (전신) | 실제 크기 로봇 전체가 바닥과 작업대 위에서 사람처럼 움직이는 모습 + 물리 점검. `side_by_side.mp4` = 왼쪽 사람 영상, 오른쪽 로봇 | MuJoCo |
| 데이터셋 | `observation.state`(54) = 오른팔 7 + 오른손 20 + 왼팔 7 + 왼손 20, `action` = 다음 프레임 관절값, `observation.images.main` = 합성 영상 (AV1) | pyarrow + PyAV (lerobot 패키지 없이 v3.0 형식으로 직접 씀) |

작업 하나의 파일은 `runs/<작업>/`에 있습니다: `output/robot.mp4`(결과), `output/side_by_side.mp4`·`output/sim.mp4`(전신 시뮬레이션), `output/episode.npz`(상태·액션),
`output/summary.json`(오차·카메라 정보), `output/preview_*.mp4`, `log.txt`.

### 머리 착용 카메라: 광선 스케일

사람 손은 눈에서 25~40 cm로 가깝고 DG-5F 손은 사람 손보다 커서, 그대로 옮기면 로봇 손·팔이 화면을 덮습니다.
그래서 손의 3D 위치를 카메라에서 나가는 광선을 따라 k배 멀리 옮깁니다 (화면 속 위치는 그대로).
k = 로봇 손 크기 ÷ 사람 손 크기(자동)이면 로봇 손이 화면에서 사람 손과 같은 크기로 보이고, 팔은 로봇에 맞는 거리에서 움직입니다.
고급 설정의 **광선 스케일**에 숫자를 넣어 직접 정할 수 있고(1이면 끔), **내 손 길이**를 넣으면 손까지의 거리 추정이 정확해집니다.

### 손끝 터치 우선 (기본 켜짐)

팔 IK와 손가락 리타게팅을 따로 푼 뒤, 한 쪽 27관절(팔 7 + 손 20)을 함께 다시 풀어 손끝이 사람 손끝 자리에 오게 합니다.
엄지와 다른 손끝이 가까운(집기·맞닿음) 프레임은 그 둘 사이 벡터를 높은 가중치로 맞춰 집기 모양을 지키고, 손목 위치·방향은 약하게만 따라갑니다.
손끝 우선순위는 엄지·검지·중지 > 약지 > 새끼입니다 (DG-5F 새끼손가락은 사람보다 손바닥 아래쪽에 있어 같은 점에 못 닿을 때가 있음).
로그와 `summary.json`에 손끝 실제 위치 오차와 집기 거리 오차가 나옵니다.
그다음 관절값을 시간축으로 평활화(0.3초)하고 손끝을 다시 맞춰, MediaPipe 떨림에서 오는 로봇 관절 떨림을 절반 정도로 줄입니다 (`joint_smooth_s`).
손끝을 우선하면 손목은 사람보다 20~30 mm 어긋날 수 있습니다 (DG-5F와 사람 손의 비율 차이 때문이며 둘을 동시에 맞출 수는 없음).

**자세 우선 비율** (`pose_weight`, 기본 0): 1에 가까울수록 손끝 위치 대신 각 손가락의 모양(뿌리 기준, 길이 비율로 맞춤)을 따라갑니다.
엄지 집기는 어느 쪽이든 유지됩니다. 시험 영상에서는 1로 해도 손가락 뼈 방향 차이가 28°에서 24°로만 줄고 손끝 오차는 7 mm에서 28 mm로 늘어서,
기본은 손끝 우선입니다. 남는 각도 차이는 DG-5F 구조(엄지 뿌리 위치, 손바닥 중간에서 시작하는 새끼손가락)와 MediaPipe 떨림(프레임마다 5~7°) 때문입니다.
`screen_align`(기본 꺼짐)은 화면 기준으로 손끝을 맞추는 옵션인데, 시험 영상에서 이득이 일정하지 않았습니다.

### 로봇 전신 시뮬레이션과 실제 높이

RB-Y1 + DG-5F-M을 URDF 그대로의 크기(바퀴가 바닥, 키 약 1.5 m)로 놓고, 계산한 관절값으로 전신을 움직여 보여줍니다.
시점은 **오른쪽 어깨 뒤**(기본), **앞쪽 45°**, **옆** 중에서 고릅니다. 초록 표시는 영상 카메라 위치입니다.

- **실제 높이** (`table_height`, 기본 0.85 m): 로봇 손끝이 그 높이의 작업대에서 일하도록 몸통 관절 torso_1·2·3을 a, −2a, a로 굽혀
  상체를 수직 그대로 내립니다. 상체·팔·머리 카메라가 같이 움직이므로 화면 속 모습과 손끝 맞춤은 바뀌지 않습니다.
  먼저 사람 손끝으로 어림하고, 풀린 동작의 로봇 손끝(손마다 가장 낮은 손끝의 하위 10 %)으로 다시 맞춥니다. 비우면 선 자세입니다.
- **관절 속도 한계** (기본 켜짐): URDF `<limit velocity>`를 넘지 않게 궤적을 앞뒤로 제한하고 손끝을 그 안에서 다시 맞춥니다.
  손 추적이 시작·끝나는 순간 팔이 16~22 rad/s로 튀던 것이 없어지고, 대신 손끝 오차가 6~8 mm에서 14~16 mm로 늘었습니다.
- **물리 점검** (로그, 화면 글씨, `summary.json`의 `physical_check`): 자기 충돌(팔·손이 몸통이나 반대쪽 팔·손에 5 mm 넘게 파고듦, 해당 링크를 빨갛게 표시),
  작업대 위에서 손끝이 2 cm 넘게 아래로 들어감, 팔 관절이 한계 1° 안, 속도 한계 초과.

## 지금 버전의 한계 (다음 작업)

- GPU 단계(SAM2, VACE, DA3)는 이 저장소를 만든 환경에 GPU가 없어 **코드 경로만 CPU에서 시험**했습니다 (학습 안 된 가중치로).
  실제 품질과 속도는 `scripts/gpu_selfcheck.py`로 확인해 주세요. GPU 없이는 손 지우기가 고정 카메라용(배경 중앙값)이고 카메라는 고정으로 가정합니다.
- **깊이**는 MediaPipe 손 크기 기준입니다. 손이 평균보다 크거나 작으면 그만큼 거리가 틀립니다. → DA3METRIC-LARGE 미터 깊이로 보정 예정.
- 손이 오래 안 보이면 로봇 손은 마지막 자세로 멈춰 있습니다. GPU 없이는 로봇이 물체보다 항상 앞에 그려집니다 (가림 처리는 DA3 깊이, GPU).
- 전신 시뮬레이션은 운동학(관절값 재생)이며 물체·접촉 힘은 없습니다. 양손이 가까운 영상에서는 DG-5F 손이 사람 손보다 커서 서로 겹칠 수 있고
  (점검에 자기 충돌로 나옴), IK가 아직 양손 충돌을 피하지 않습니다.
- 머리 착용 영상에서는 손이 눈에서 가까워 로봇이 많이 굽힙니다 (시험 영상 약 64°). 허리를 앞으로 숙이는 자세는 아직 없습니다.
- RB-Y1 머리 카메라 위치(`camera.HEAD_OFFSET`)와 손 장착 방향은 실제 로봇 값으로 맞춰야 합니다 (`robots/README.md`).

## 라이선스

회사에서 쓰기 위해 코드와 모델 가중치 모두 MIT·Apache-2.0·BSD만 씁니다. 예외는 FFmpeg(LGPL) 하나로, PyAV를 통해 수정 없이 씁니다.
GPU 단계는 여기에 더해 tqdm·certifi(MPL-2.0)와 NVIDIA CUDA 런타임(NVIDIA 라이선스)이 깔립니다 (THIRD_PARTY.md 참고).
`.venv/bin/python scripts/license_audit.py`로 설치된 패키지 전체의 라이선스를 확인할 수 있습니다.
패키지별 확인 내용은 [THIRD_PARTY.md](THIRD_PARTY.md)에 있습니다.
