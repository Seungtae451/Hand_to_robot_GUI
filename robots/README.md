# 로봇 모델 (URDF)

[Real_to_sim](https://github.com/Seungtae451/Real_to_sim) 저장소의 `robots/`에서 복사했습니다 (2026-12-11, commit aedf288).
이 GUI는 `rby1_dg5f/`(기본)와 `rby1_dg5fs/`를 씁니다. RB-Y1 URDF는 v1.2만 남기고 v1.0·v1.1 파일은 뺐습니다 (메시는 그대로).
`robot.json`의 `spec`은 Real_to_sim(Isaac Sim)용이고, 이 GUI는 그중 `arms`(팔 조인트, 손 조인트 패턴)와 `home`만 읽습니다.

| 폴더 | 내용 | 출처 / 라이선스 |
|---|---|---|
| `rby1/` | **Rainbow Robotics RB-Y1** (model A, 바퀴형) 기본 그리퍼. `model_v1.2.urdf` + 메시 | [rby1-sdk `models/rby1a/urdf`](https://github.com/RainbowRobotics/rby1-sdk/tree/dc2b2c35cfc41f9dc0a2793540e94ec25566e8a1/models/rby1a/urdf), Apache-2.0 (`LICENSE`, `NOTICE`) |
| `dg5f/` | **Tesollo DG-5F-M** 오른손 `dg5f_right.urdf`, 왼손 `dg5f_left.urdf` + 메시 (메시 경로만 `package://` → 상대 경로로 바꿈) | [dg5f_ros2 `dg5f_description`](https://github.com/tesollodelto/dg5f_ros2/tree/0cb45ae9474caa92410dfa820346da8ffbae8405/dg5f_description), BSD-3-Clause (`LICENSE`) |
| `rby1_dg5f/` | **RB-Y1 + DG-5F-M**: RB-Y1 v1.2의 양쪽 그리퍼를 떼고 DG-5F-M 오른손/왼손을 단 버전 `rby1_dg5f.urdf` | 위 두 모델로 `tools/make_rby1_dg5f.py`가 생성 |
| `dg5fs/` | **Tesollo DG-5F-S** (작은 손) 오른손 `dg5fs_right.urdf`, 왼손 `dg5fs_left.urdf` + 메시. 링크·조인트 이름 앞에 `rl_dg_`/`ll_dg_`·`rj_dg_`/`lj_dg_`를 붙이고 손바닥 기준 `*_dg_palm` 링크를 더함 | [dg5f_s_ros2 `dg5f_s_description`](https://github.com/tesollodelto/dg5f_s_ros2/tree/14cef3b34c71209c123845560c34e4d527286a23/dg5f_s_description), BSD-3-Clause (`LICENSE`). `tools/import_dg5fs.py`로 변환 |
| `rby1_dg5fs/` | **RB-Y1 + DG-5F-S**: 같은 방법으로 DG-5F-S를 단 버전 `rby1_dg5fs.urdf` | `tools/make_rby1_dg5f.py --hand DG-5F-S --suffix _dg5fs`로 생성 |

![RB-Y1 기본 / DG-5F-M 교체](../docs/robots_rby1.png)

## 손 교체 버전 (`rby1_dg5f.urdf`)

- 뗀 것: `ee_right`, `ee_finger_r1/r2`, `ee_left`, `ee_finger_l1/l2` 링크와 `tool_*`, `gripper_finger_*` 조인트.
- 단 것: `link_right_arm_6` → `rl_dg_mount` (오른손), `link_left_arm_6` → `ll_dg_mount` (왼손) 고정 조인트 `right_hand_mount`, `left_hand_mount`.
- 위치: 원래 그리퍼 몸체가 시작하던 툴 플랜지(팔 6번 링크에서 −Z로 0.1261 m). 손가락이 원래 그리퍼처럼 −Z(팔 끝 방향)를 향하도록 X축으로 180° 돌렸습니다.
- 결과: 링크 82개, 움직이는 조인트 64개 (몸 24 + 손 20×2). Real2Worlds2Real의 URDF 파서와 yourdfpy로 불러지는 것과 모든 메시 경로를 확인했습니다.

**실제 로봇과 맞춰야 할 값** (어댑터 플레이트에 따라 다름):

```bash
# 어댑터 두께 1 cm, 오른손을 툴 축 기준 90° 돌려 단 경우 (기본은 0, 0)
python3 robots/tools/make_rby1_dg5f.py --mount-z 0.010 --yaw-right 90 --yaw-left 90
# 다른 RB-Y1 버전을 바탕으로
python3 robots/tools/make_rby1_dg5f.py --base robots/rby1/model_v1.1.urdf
```

다시 만든 뒤 `git add robots/rby1_dg5f/rby1_dg5f.urdf`로 올리면 됩니다.

DG-5F-S 버전 다시 만들기 (손목→중지 끝 19.8 cm, M은 27.4 cm, 사람 약 18 cm):

```bash
git clone https://github.com/tesollodelto/dg5f_s_ros2 /tmp/dg5fs   # commit 14cef3b
python3 robots/tools/import_dg5fs.py /tmp/dg5fs
python3 robots/tools/make_rby1_dg5f.py --right robots/dg5fs/dg5fs_right.urdf --left robots/dg5fs/dg5fs_left.urdf \
    --out robots/rby1_dg5fs/rby1_dg5fs.urdf --hand DG-5F-S --suffix _dg5fs
```

## `robot.json`

각 폴더의 `robot.json`이 GUI 목록과 에이전트에 넘기는 정보를 정합니다.

```json
{
 "id": "rby1_dg5f",                 // 소문자, 숫자, _ 만
 "label": "화면에 보일 이름",
 "urdf": "rby1_dg5f.urdf",          // 이 폴더 기준 경로
 "description": "에이전트에게 주는 설명",
 "source": "출처 URL", "license": "라이선스",
 "spec": { ... }                    // Real2Worlds2Real 로봇 spec (configs/robots/<id>.json 형식)
}
```

작업을 시작하면 GUI가 `spec`의 `"urdf": {"body": "{urdf}"}`를 이 URDF의 절대 경로로 바꿔 `real2worlds2real/real2sim/configs/robots/<id>.json`에 쓰고,
에이전트에게 URDF 경로와 spec 이름을 알려 줍니다. 영상에 로봇이 찍혀 있으면 에이전트는 이 모델로 로봇 위치·자세·크기를 맞추고, 로봇을 장면 물체로 재구성하지 않습니다.

spec의 조인트 이름, 범위, 어깨 위치는 URDF에서 가져왔습니다. **바닥 배치 범위, 드라이브 게인, home 자세(팔꿈치 −90°), 그리퍼 열림 방향은 추정값**이라
`_note`에 그렇게 적어 두었습니다. 실제 로봇 값으로 고치면 시뮬레이션 동작이 더 정확해집니다. DG-5F-M의 쥐기 설정(close 목표)은 비워 두었습니다
(장면 재구성에는 필요 없음).

## 다른 로봇 추가하기

1. `robots/<id>/` 폴더를 만들고 URDF와 메시를 넣습니다. 메시 경로는 URDF 기준 **상대 경로**로 둡니다 (`package://` 안 됨).
2. `robot.json`을 위 형식으로 씁니다. `spec`은 `rby1/robot.json`을 복사해서 조인트 이름을 바꾸면 됩니다.
3. GUI를 다시 열면 로봇 목록 맨 위에 "· 추가된 URDF"로 나옵니다. `git add robots/<id>`로 올리면 다른 PC에서도 씁니다.

## 확인하지 못한 것

- Isaac Sim 5.1 URDF 임포터로 실제로 불러 보지는 못했습니다 (이 환경에 Isaac Sim 없음). RB-Y1 원본 URDF의 충돌 형상 일부가 `<capsule>`(URDF 표준 밖)이라 임포터 버전에 따라 경고가 날 수 있습니다.
- 손 장착 방향(툴 축 회전)과 어댑터 두께는 실제 로봇 사진이나 도면으로 맞춰야 합니다.
