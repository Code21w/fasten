# Unitree H1 Fastening RL Task Implementation Guide

Cartpole 프로젝트를 Unitree H1을 이용한 볼트/너트 체결(Fastening) 강화학습 환경으로 변경하기 위한 6가지 단계입니다.

## 1. 씬 에셋 변경 (Scene Configuration)
- `fasten_env_cfg.py`의 `FastenSceneCfg` 클래스에서 기존 `CARTPOLE_CFG` 제거.
- `isaaclab_assets.robots.unitree` 모듈에서 `H1_CFG` 등을 가져와 로봇 에셋으로 등록.
- 책상, 볼트, 너트를 `RigidObjectCfg`를 사용하여 씬에 추가 (USD 파일 또는 기본 도형 활용).

## 2. 액션 공간 재정의 (Action Configuration)
- `ActionsCfg`에서 카트폴 슬라이더 제어 코드 삭제.
- H1의 팔과 손(또는 전신) 관절을 제어할 수 있도록 `mdp.JointPositionActionCfg` 등으로 변경 및 매핑.

## 3. 관측 공간 재설계 (Observation Configuration)
- `ObservationsCfg`에서 H1 작업에 필요한 상태 관측 추가.
- 필수값: 관절 상태, 엔드이펙터(손) 위치/자세, 볼트와 너트의 3D 위치 및 자세(Quaternion).
- 필요시 시각적 관측(Camera/Vision) 센서 추가.

## 4. 단계별 보상 함수 구현 (Rewards Configuration)
- `mdp/rewards.py`에 체결 작업을 위한 커스텀 보상 함수 작성:
    - **접근 (Reaching):** 손과 볼트 사이의 거리 감소 보상.
    - **파지 (Grasping):** 볼트를 안정적으로 잡았을 때 보상.
    - **정렬 (Alignment):** 볼트를 너트 구멍/축에 맞출 때 보상.
    - **체결 (Fastening):** 최종 물리적 결합 성공 보상.

## 5. 초기화 및 종료 조건 설정 (Events & Terminations)
- `EventCfg`: 매 에피소드 시작 시 로봇 관절 및 볼트/너트의 초기 위치를 무작위화(Domain Randomization).
- `TerminationsCfg`: 로봇 전도, 볼트 추락, 시간 초과 등 에피소드 종료 조건 정의.

## 6. 하이퍼파라미터 튜닝 (Agent Configuration)
- `agents/rsl_rl_ppo_cfg.py`에서 휴머노이드 조작 작업의 난이도에 맞춰 PPO 하이퍼파라미터(네트워크 크기, 학습률 등) 조정.
