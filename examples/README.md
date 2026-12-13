# 예시 영상

| 파일 | 내용 |
|---|---|
| `cc4d_4_43_pick_place.mp4` | **기본 예시.** 왼손에 그릇을 들고, 오른손으로 도마의 양파 조각을 쓸어 담은 뒤 양파를 집어 그릇에 넣기 (녹화 `4_43`, 원본 145.4~150.6 s), 5.2초 |
| `cc4d_10_16_spread.mp4` | 토르티야에 펴 바르기 (원본 380~390 s), 머리 착용 GoPro, 640×360, 10초 |
| `cc4d_10_16_pinch.mp4` | 엄지 집기가 많은 구간 (원본 680~690 s), 같은 녹화 |

머리 착용 카메라이므로 카메라는 **머리 착용**, 수평 화각은 **100°** 로 두고 돌립니다.

```bash
.venv/bin/python scripts/gpu_selfcheck.py --video examples/cc4d_4_43_pick_place.mp4 --preset head --hfov 100
```

## 출처와 라이선스

CaptainCook4D 데이터셋 (Peddi et al., NeurIPS 2024 Datasets and Benchmarks), 녹화 `10_16`, `4_43`, GoPro 360p.
Apache License 2.0 — https://github.com/CaptainCook4D/downloader (`metadata/download_links.json`).
원본에서 5~10초씩 잘라 AV1(crf 18)로 다시 인코딩한 것 말고는 바꾸지 않았습니다.
