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
- 화면 없는 서버에서는 `bash scripts/run_gui.sh --no-browser`로 띄우고 `ssh -L 7890:127.0.0.1:7890 <서버>`로 접속합니다.
- 렌더링은 MuJoCo의 EGL을 씁니다. NVIDIA 드라이버가 있으면 따로 할 일이 없고, 없으면 `sudo apt-get install -y libegl1 libgles2`.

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
| 손·팔 마스크 | 21점으로 손가락·손바닥·팔뚝 영역 | 자체 구현 |
| 손 지우기 | 고정 카메라: 화소별 시간 중앙값 배경으로 채움 | 자체 구현 |
| 로봇 동작 계산 | 손을 카메라 좌표 3D로 복원 → 로봇 기준 좌표 → 로봇 위치 자동 보정 → 팔 7축 IK(손목 위치·손 방향) + 손가락 20축 리타게팅(관절·손끝 위치) | MuJoCo 자코비안 + 감쇠 최소제곱 (자체 구현) |
| 로봇 합성 | 같은 카메라 내부·외부 파라미터로 로봇을 렌더링해 배경에 합성 | MuJoCo 오프스크린 렌더링 |
| 데이터셋 | `observation.state`(54) = 오른팔 7 + 오른손 20 + 왼팔 7 + 왼손 20, `action` = 다음 프레임 관절값, `observation.images.main` = 합성 영상 (AV1) | pyarrow + PyAV (lerobot 패키지 없이 v3.0 형식으로 직접 씀) |

작업 하나의 파일은 `runs/<작업>/`에 있습니다: `output/robot.mp4`(결과), `output/episode.npz`(상태·액션),
`output/summary.json`(오차·카메라 정보), `output/preview_*.mp4`, `log.txt`.

## 지금 버전의 한계 (다음 작업)

- **손 지우기**는 고정 카메라용입니다. 머리 착용 카메라는 화면이 움직여 손 자국이 남습니다. → VACE + Wan2.1-VACE-1.3B (Apache-2.0, GPU) 연결 예정.
- **머리 착용 카메라의 움직임**을 아직 추정하지 않습니다 (고정으로 가정). → Depth Anything 3 BASE (Apache-2.0)로 프레임별 카메라 포즈 추정 예정.
- **깊이**는 MediaPipe 손 크기 기준입니다. 손이 평균보다 크거나 작으면 그만큼 거리가 틀립니다. → DA3METRIC-LARGE 미터 깊이로 보정 예정.
- **마스크**는 21점으로 그린 근사입니다. → SAM2 (Apache-2.0) 연결 예정.
- 손이 오래 안 보이면 로봇 손은 마지막 자세로 멈춰 있습니다. 로봇이 물체보다 항상 앞에 그려집니다 (깊이 가림 처리 없음).
- RB-Y1 머리 카메라 위치(`camera.HEAD_OFFSET`)와 손 장착 방향은 실제 로봇 값으로 맞춰야 합니다 (`robots/README.md`).

## 라이선스

회사에서 쓰기 위해 코드와 모델 가중치 모두 MIT·Apache-2.0·BSD만 씁니다. 예외는 FFmpeg(LGPL) 하나로, PyAV를 통해 수정 없이 씁니다.
패키지별 확인 내용은 [THIRD_PARTY.md](THIRD_PARTY.md)에 있습니다.
