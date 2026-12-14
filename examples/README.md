# 예시 영상

| 파일 | 내용 |
|---|---|
| `hocap_pick_place.mp4` | **기본 예시 (가장 단순).** 깨끗한 책상에서 왼손 하나로 상자를 집어 들어 옮겨 놓기. 머리 착용 HoloLens, 640×360, 4.5초, 수평 화각 **65°** (HO-Cap `subject_1/20231025_165502`, 프레임 0~134) |
| `cc4d_4_43_pick_place.mp4` | 양손 예시. 왼손에 그릇을 들고, 오른손으로 도마의 양파 조각을 쓸어 담은 뒤 양파를 집어 그릇에 넣기 (녹화 `4_43`, 원본 145.4~150.6 s), 5.2초 |
| `cc4d_10_16_spread.mp4` | 토르티야에 펴 바르기 (원본 380~390 s), 머리 착용 GoPro, 640×360, 10초 |
| `cc4d_10_16_pinch.mp4` | 엄지 집기가 많은 구간 (원본 680~690 s), 같은 녹화 |

모두 머리 착용 카메라이므로 카메라는 **머리 착용**으로 둡니다. 수평 화각은 HO-Cap 클립은 **65°**, CaptainCook4D(GoPro) 클립은 **100°** 입니다.

```bash
.venv/bin/python scripts/gpu_selfcheck.py --video examples/hocap_pick_place.mp4 --preset head --hfov 65
```

## 출처와 라이선스

**HO-Cap** (Wang et al., "HO-Cap: A Capture System and Dataset for 3D Reconstruction and Pose Tracking of Hand-Object Interaction"),
https://irvlutd.github.io/HOCap — 데이터셋은 Creative Commons Attribution 4.0 (CC BY 4.0, 상업 이용 가능, 출처 표시 필요).
HoloLens 컬러 프레임 135장을 640×360으로 줄여 AV1(crf 18)로 인코딩했습니다. HO-Cap 툴킷 코드(GPL-3.0)는 쓰지 않았습니다.

CaptainCook4D 데이터셋 (Peddi et al., NeurIPS 2024 Datasets and Benchmarks), 녹화 `10_16`, `4_43`, GoPro 360p.
Apache License 2.0 — https://github.com/CaptainCook4D/downloader (`metadata/download_links.json`).
원본에서 5~10초씩 잘라 AV1(crf 18)로 다시 인코딩한 것 말고는 바꾸지 않았습니다.
