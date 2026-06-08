# Unitree H1 볼트-너트 체결 강화학습 작업 흐름

이 프로젝트는 현재 Isaac Lab 프로젝트 템플릿 상태입니다. 등록된 task 이름은 `Template-Fasten-v0`이지만, 실제 구현된 환경은 아직 CartPole PPO 예제입니다. Unitree H1이 책상 위 볼트와 너트를 체결하는 강화학습을 하려면 CartPole 환경을 제거하고 체결 작업용 환경으로 새로 구성해야 합니다.

## 현재 프로젝트 상태

- `scripts/`는 실행 진입점입니다.
  - `scripts/zero_agent.py`
  - `scripts/random_agent.py`
  - `scripts/rsl_rl/train.py`
  - `scripts/rsl_rl/play.py`
- `source/fasten/`은 Isaac Lab extension/package 본체 코드입니다.
- 핵심 환경 설정 파일은 아래입니다.
  - `source/fasten/fasten/tasks/manager_based/fasten/fasten_env_cfg.py`
- 현재 환경은 다음 구성을 사용합니다.
  - `CARTPOLE_CFG`
  - CartPole observation
  - CartPole reward
  - RSL-RL PPO 학습 설정

즉, 프로젝트 구조는 Isaac Lab 강화학습 task를 만들 준비가 되어 있지만, 실제 task 내용은 아직 템플릿입니다.

## 수정해야 할 주요 파일

- `source/fasten/fasten/tasks/manager_based/fasten/fasten_env_cfg.py`
  - CartPole scene을 H1, 책상, 볼트, 너트 scene으로 교체합니다.
  - action, observation, reset event, reward, termination을 새로 정의합니다.
- `source/fasten/fasten/tasks/manager_based/fasten/mdp/rewards.py`
  - 체결 작업용 reward 함수를 추가합니다.
- `source/fasten/fasten/tasks/manager_based/fasten/agents/rsl_rl_ppo_cfg.py`
  - 새 task에 맞게 PPO 학습 설정을 조정합니다.
- `source/fasten/fasten/tasks/manager_based/fasten/__init__.py`
  - 환경 이름을 새로 등록합니다. 예: `Fasten-H1-BoltNut-v0`

## 구현 순서

### 1. Asset 준비

필요한 asset은 다음과 같습니다.

- Unitree H1 USD 또는 URDF
- 책상 또는 작업대 USD
- 볼트 USD
- 너트 USD
- H1 모델에 실제 사용 가능한 손이 없다면 gripper 또는 tool asset

현재 프로젝트 안에는 H1, 책상, 볼트, 너트 asset이 없습니다. 따라서 첫 번째 실질 작업은 asset 파일의 위치와 형식을 정하는 것입니다.

강화학습에서는 실제 나사산 mesh collision을 그대로 사용하는 방식은 추천하지 않습니다. 접촉이 불안정하고 학습 속도가 매우 느려질 수 있습니다. 처음에는 단순화된 collision과 task-level 체결 로직을 사용하는 것이 좋습니다.

### 2. Scene 교체

현재 scene은 CartPole입니다.

```python
from isaaclab_assets.robots.cartpole import CARTPOLE_CFG
```

목표 scene은 아래처럼 구성합니다.

```text
FastenSceneCfg
  ground
  table
  robot: Unitree H1
  bolt: rigid object 또는 articulation
  nut: rigid object 또는 articulation
  lights
```

`FastenSceneCfg` 안에서 robot, table, bolt, nut를 선언해야 합니다.

### 3. 단순한 task부터 시작

처음부터 H1 전신을 사용해서 책상 앞에 서고, 볼트를 잡고, 너트를 정렬하고, 회전 체결까지 학습시키는 것은 난이도가 너무 높습니다.

단계적으로 가는 것이 현실적입니다.

```text
Phase 1: 로봇 없이 볼트/너트 체결 메커니즘만 검증
Phase 2: H1 end-effector를 목표 pose로 이동
Phase 3: grasp 또는 tool contact 유지
Phase 4: 너트와 볼트 축 정렬
Phase 5: 삽입 및 회전 체결
Phase 6: H1 자세 안정성, balance, whole-body 제약 추가
```

H1 모델에 실제 손이나 gripper가 없다면 gripper/tool을 붙이거나, 단순화된 end-effector control frame을 사용하는 방식이 필요합니다.

### 4. Action 설계

가능한 action 설계는 다음과 같습니다.

```text
쉬운 방식:
  end-effector delta position + delta rotation

중간 난이도:
  H1 상체/팔 joint position target

어려운 방식:
  H1 full-body torque control
```

처음에는 full-body torque control을 피하는 것이 좋습니다. IK 기반 end-effector 제어 또는 상체/팔 joint position target 제어부터 시작하는 편이 안정적입니다.

### 5. Observation 설계

정책이 봐야 할 정보는 최소한 다음과 같습니다.

```text
robot joint positions
robot joint velocities
end-effector pose
bolt pose
nut pose
nut-bolt relative pose
nut-bolt alignment error
insertion depth
rotation progress
contact 또는 grasp 상태
```

첫 버전에서는 observation을 너무 많이 넣지 말고, 학습에 필요한 최소 정보부터 넣는 것이 좋습니다. 이후 학습이 막히는 지점에 맞춰 observation을 추가합니다.

### 6. Reward 설계

체결 task는 reward shaping이 중요합니다. 사용할 수 있는 reward 항목은 다음과 같습니다.

```text
+ end-effector가 너트/볼트에 가까워짐
+ grasp 또는 tool contact 성공
+ 너트와 볼트 축 정렬
+ 너트가 볼트 입구에 접근
+ insertion depth 증가
+ 올바른 방향으로 회전
+ 최종 체결 깊이 도달

- 물체를 떨어뜨림
- 과도한 힘 또는 속도
- 책상/로봇과 원하지 않는 충돌
- 너트 또는 볼트가 workspace 밖으로 이동
- H1이 넘어짐
```

Reward 함수는 아래 파일에 구현합니다.

```text
source/fasten/fasten/tasks/manager_based/fasten/mdp/rewards.py
```

### 7. Termination 설계

에피소드 종료 조건은 다음처럼 잡을 수 있습니다.

```text
성공: 너트가 목표 체결 깊이에 도달
실패: 물체를 떨어뜨림
실패: H1이 넘어짐
실패: 너트/볼트가 너무 멀어짐
실패: 시간 초과
```

Termination은 `fasten_env_cfg.py` 안의 `TerminationsCfg`에 정의합니다.

### 8. 나사 체결 물리 단순화

처음부터 실제 나사산 mesh끼리 충돌시키면서 체결을 학습시키는 것은 추천하지 않습니다.

더 현실적인 방식은 다음 중 하나입니다.

```text
방법 A:
  nut-bolt 체결을 articulation 또는 joint로 모델링합니다.
  볼트 축 기준 회전량에 따라 insertion depth가 증가하도록 만듭니다.

방법 B:
  geometric success condition을 사용합니다.
  축 정렬, 위치, 누적 회전량으로 체결 진행도를 계산합니다.

방법 C:
  나사산 mesh는 visual로만 두고, collision은 cylinder/convex 형태로 단순화합니다.
```

추천 시작점은 다음과 같습니다.

- visual/collision geometry를 단순화합니다.
- relative pose와 rotation progress로 체결 진행도를 계산합니다.
- 단순 task가 학습된 뒤 물리 fidelity를 조금씩 올립니다.

## 목표 Task 등록

현재 등록된 Gym task 이름은 다음입니다.

```text
Template-Fasten-v0
```

이를 아래처럼 바꿀 수 있습니다.

```text
Fasten-H1-BoltNut-v0
```

환경 등록 위치는 아래 파일입니다.

```text
source/fasten/fasten/tasks/manager_based/fasten/__init__.py
```

## 예상 실행 명령

구현 후에는 아래 순서로 검증합니다.

```bash
python scripts/list_envs.py
python scripts/zero_agent.py --task Fasten-H1-BoltNut-v0
python scripts/random_agent.py --task Fasten-H1-BoltNut-v0
python scripts/rsl_rl/train.py --task Fasten-H1-BoltNut-v0
python scripts/rsl_rl/play.py --task Fasten-H1-BoltNut-v0
```

현재 Python 환경에 Isaac Lab이 설치되어 있지 않다면 plain `python` 대신 Isaac Lab launcher script를 사용해야 합니다.

## 첫 번째 현실적인 마일스톤

처음 목표는 완전한 체결 성공이 아니라, 아래 수준까지 만드는 것입니다.

```text
Fasten-H1-BoltNut-v0 생성
H1 + 책상 + 볼트 + 너트 로드
zero_agent.py 실행 시 crash 없음
random_agent.py 실행 시 crash 없음
기본 observation 노출
간단한 distance/alignment reward 추가
PPO 학습 시작
```

이 단계가 동작하면 이후 grasp, insertion, rotation progress, success condition을 순서대로 추가합니다.
