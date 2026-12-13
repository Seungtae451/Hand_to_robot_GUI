# 예시 영상

| 파일 | 내용 |
|---|---|
| `cc4d_22_8_pick_place.mp4` | **기본 예시.** 오른손으로 팬의 토마토를 집어 옆 접시에 놓기, 왼손은 팬 손잡이 (녹화 `22_8`, 원본 447~454 s), 7초 |
| `cc4d_10_16_spread.mp4` | 토르티야에 펴 바르기 (원본 380~390 s), 머리 착용 GoPro, 640×360, 10초 |
| `cc4d_10_16_pinch.mp4` | 엄지 집기가 많은 구간 (원본 680~690 s), 같은 녹화 |

머리 착용 카메라이므로 카메라는 **머리 착용**, 수평 화각은 **100°** 로 두고 돌립니다.

```bash
.venv/bin/python scripts/gpu_selfcheck.py --video examples/cc4d_22_8_pick_place.mp4 --preset head --hfov 100 --seconds 7
```

## 출처와 라이선스

CaptainCook4D 데이터셋 (Peddi et al., NeurIPS 2024 Datasets and Benchmarks), 녹화 `10_16`, `22_8`, GoPro 360p.
Apache License 2.0 — https://github.com/CaptainCook4D/downloader (`metadata/download_links.json`).
원본에서 7~10초씩 잘라 AV1(crf 18)로 다시 인코딩한 것 말고는 바꾸지 않았습니다.
