# RUNBOOK

이 문서는 현재 `/home/lhs/fasten` 프로젝트 기준으로 `scripts/`와 `source/` 디렉토리의 역할, 실행 흐름, 데이터 플로우를 정리한 문서입니다.

## 큰 그림

이 프로젝트는 두 층으로 나뉩니다.

```text
scripts/
  사람이 직접 실행하는 파일
  Isaac Sim 실행, CLI 인자 처리, 학습/실행 루프 담당

source/
  import되어 사용되는 패키지 본체
  환경 등록, scene/action/observation/reward/termination 정의 담당
```

즉 `scripts`는 프로그램을 시작하는 쪽이고, `source`는 환경이 무엇인지 정의하는 쪽입니다.

## scripts 디렉토리 역할

### `scripts/create_empty.py`

강화학습 환경이 아니라 Isaac Sim을 직접 켜서 빈 stage를 만드는 튜토리얼성 스크립트입니다.

흐름:

```text
AppLauncher 실행
→ Isaac Sim 앱 실행
→ SimulationContext 생성
→ camera 설정
→ sim.reset()
→ while simulation_app.is_running():
      sim.step()
```

H1, 책상, 볼트, 너트를 일단 화면에 띄워보기 위한 테스트 코드는 이런 성격입니다. 예를 들어 `scripts/create_h1_fasten_scene.py` 같은 파일로 만들 수 있습니다.

### `scripts/list_envs.py`

현재 extension이 등록한 Gym 환경 목록을 출력합니다.

중요한 부분:

```python
import fasten.tasks
```

이 줄을 import하면 `source/fasten/fasten/tasks/...` 아래의 task 등록 코드가 실행됩니다. 그 후 `gym.registry.values()`를 돌면서 등록된 환경을 출력합니다.

흐름:

```text
Isaac Sim headless 실행
→ import fasten.tasks
→ source 쪽 __init__.py들이 실행됨
→ gym.register(...) 실행됨
→ gym registry에 Template-Fasten-v0 등록
→ 등록된 task 목록 출력
```

### `scripts/zero_agent.py`

환경을 만들고 모든 action을 0으로 넣어보는 검증용 스크립트입니다. 학습은 하지 않습니다.

흐름:

```text
CLI 인자 파싱
→ AppLauncher로 Isaac Sim 실행
→ import fasten.tasks 로 task 등록
→ parse_env_cfg(task 이름)로 env config 로드
→ gym.make(task 이름, cfg=env_cfg)
→ env.reset()
→ 반복:
      actions = torch.zeros(...)
      env.step(actions)
```

새 환경을 만들었을 때 가장 먼저 돌려봐야 하는 스크립트입니다. 여기서 crash가 나면 scene, asset, action, observation 설정에 문제가 있을 가능성이 큽니다.

### `scripts/random_agent.py`

`zero_agent.py`와 거의 같지만 action을 랜덤으로 넣습니다.

```python
actions = 2 * torch.rand(env.action_space.shape, device=env.unwrapped.device) - 1
```

즉 action range 안에서 무작위 행동을 넣어 환경이 물리적으로 터지지 않는지 확인합니다.

### `scripts/rsl_rl/train.py`

실제 PPO 학습 진입점입니다.

주요 역할:

```text
CLI 인자 파싱
→ Isaac Sim 실행
→ RSL-RL 버전 확인
→ import fasten.tasks 로 task 등록
→ Hydra를 통해 env_cfg, agent_cfg 로드
→ CLI 인자로 cfg override
→ gym.make(...)로 환경 생성
→ RslRlVecEnvWrapper로 감싸기
→ OnPolicyRunner 생성
→ runner.learn(...) 실행
→ checkpoint/log 저장
```

여기서 중요한 데이터는 두 개입니다.

```text
env_cfg
  source/.../fasten_env_cfg.py 에서 온 환경 설정

agent_cfg
  source/.../agents/rsl_rl_ppo_cfg.py 에서 온 PPO 설정
```

### `scripts/rsl_rl/play.py`

학습된 checkpoint를 불러와서 정책을 실행하는 파일입니다.

흐름:

```text
CLI 인자 파싱
→ Isaac Sim 실행
→ import fasten.tasks
→ env_cfg, agent_cfg 로드
→ checkpoint 경로 찾기
→ gym.make(...)로 환경 생성
→ RslRlVecEnvWrapper 적용
→ runner.load(checkpoint)
→ policy = runner.get_inference_policy(...)
→ 반복:
      actions = policy(obs)
      obs, reward, dones, info = env.step(actions)
```

학습 후 결과 확인용입니다.

### `scripts/rsl_rl/cli_args.py`

`train.py`와 `play.py`에서 공통으로 쓰는 CLI 인자 처리 보조 파일입니다.

예:

```text
--resume
--load_run
--checkpoint
--experiment_name
--run_name
--logger
```

위 옵션들을 agent config에 반영합니다.

## source 디렉토리 역할

### `source/fasten/fasten/tasks/__init__.py`

task 패키지들을 자동 import합니다.

```python
from isaaclab_tasks.utils import import_packages
import_packages(__name__, _BLACKLIST_PKGS)
```

즉 `import fasten.tasks`를 하면 하위 task 패키지들을 찾아 import하고, 그 과정에서 Gym 환경 등록 코드가 실행됩니다.

### `source/fasten/fasten/tasks/manager_based/fasten/__init__.py`

현재 환경을 Gym에 등록하는 곳입니다.

```python
gym.register(
    id="Template-Fasten-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    kwargs={
        "env_cfg_entry_point": "...fasten_env_cfg:FastenEnvCfg",
        "rsl_rl_cfg_entry_point": "...rsl_rl_ppo_cfg:PPORunnerCfg",
    },
)
```

의미:

```text
환경 이름:
  Template-Fasten-v0

실제 환경 클래스:
  isaaclab.envs:ManagerBasedRLEnv

환경 설정:
  FastenEnvCfg

학습 설정:
  PPORunnerCfg
```

나중에 H1 체결 환경으로 바꾸면 여기의 `id`를 예를 들어 `Fasten-H1-BoltNut-v0`로 바꾸게 됩니다.

### `source/fasten/fasten/tasks/manager_based/fasten/fasten_env_cfg.py`

가장 중요한 파일입니다. 환경이 무엇인지 정의합니다.

구성:

```text
FastenSceneCfg
  scene에 어떤 물체를 놓을지 정의

ActionsCfg
  agent가 어떤 action을 줄 수 있는지 정의

ObservationsCfg
  policy가 어떤 observation을 받을지 정의

EventCfg
  reset 때 어떤 랜덤화/초기화를 할지 정의

RewardsCfg
  reward 계산 항목 정의

TerminationsCfg
  episode 종료 조건 정의

FastenEnvCfg
  위 설정들을 하나로 묶는 최종 환경 config
```

현재 scene:

```text
ground
robot = CARTPOLE_CFG
dome_light
```

현재 action:

```text
slider_to_cart joint에 effort 적용
```

현재 observation:

```text
joint_pos_rel
joint_vel_rel
```

현재 reward:

```text
살아있으면 보상
종료되면 penalty
pole 각도가 0에서 멀어지면 penalty
cart 속도 penalty
pole 속도 penalty
```

현재 termination:

```text
time out
cart가 x 범위 밖으로 나감
```

H1 체결 task로 가면 이 파일이 제일 많이 바뀝니다.

### `source/fasten/fasten/tasks/manager_based/fasten/mdp/__init__.py`

MDP 함수들을 모아서 export합니다.

```python
from isaaclab.envs.mdp import *
from .rewards import *
```

그래서 `fasten_env_cfg.py`에서 아래처럼 import하면:

```python
from . import mdp
```

Isaac Lab 기본 MDP 함수와 이 프로젝트 reward 함수를 같이 쓸 수 있습니다.

### `source/fasten/fasten/tasks/manager_based/fasten/mdp/rewards.py`

프로젝트 전용 reward 함수가 들어갑니다.

현재는:

```python
def joint_pos_target_l2(...):
    ...
    return torch.sum(torch.square(joint_pos - target), dim=1)
```

CartPole pole 각도를 target으로 유지하는 reward 함수입니다.

H1 체결로 바꾸면 여기에 예를 들어 아래 함수들이 들어가게 됩니다.

```text
end_effector_to_nut_distance
nut_bolt_axis_alignment
insertion_depth_reward
rotation_progress_reward
fastening_success_reward
drop_penalty
```

### `source/fasten/fasten/tasks/manager_based/fasten/agents/rsl_rl_ppo_cfg.py`

PPO 학습 설정입니다.

현재 설정:

```text
num_steps_per_env = 16
max_iterations = 150
experiment_name = "cartpole_direct"
actor_hidden_dims = [32, 32]
critic_hidden_dims = [32, 32]
learning_rate = 1e-3
gamma = 0.99
```

H1 체결 task는 CartPole보다 훨씬 복잡하므로 나중에 `experiment_name`, network 크기, iteration 수, reward scale 등을 바꿔야 합니다.

## 실행 흐름: zero/random agent

예:

```bash
python scripts/zero_agent.py --task Template-Fasten-v0
```

실행 흐름:

```text
1. zero_agent.py 실행
2. argparse로 --task 읽음
3. AppLauncher가 Isaac Sim 실행
4. import fasten.tasks
5. source/fasten/fasten/tasks/__init__.py 실행
6. 하위 task 패키지 import
7. manager_based/fasten/__init__.py 실행
8. gym.register("Template-Fasten-v0", ...) 실행
9. parse_env_cfg("Template-Fasten-v0") 실행
10. registry에서 FastenEnvCfg 위치 확인
11. FastenEnvCfg 객체 생성
12. gym.make("Template-Fasten-v0", cfg=env_cfg)
13. ManagerBasedRLEnv 생성
14. FastenSceneCfg 기반으로 scene 생성
15. ActionsCfg/ObservationsCfg/RewardsCfg/TerminationsCfg manager 생성
16. env.reset()
17. 반복:
      action 생성
      env.step(action)
```

## 학습 데이터 플로우

`train.py` 기준 데이터 흐름:

```text
policy network
  ↓ action
RslRlVecEnvWrapper
  ↓ action 변환/전달
ManagerBasedRLEnv
  ↓
ActionManager
  ↓
Isaac Sim physics step
  ↓
ObservationManager가 observation 계산
RewardManager가 reward 계산
TerminationManager가 done 계산
  ↓
obs, reward, done, info
  ↓
RSL-RL runner
  ↓
PPO update
  ↓
policy network 갱신
```

더 구체적인 흐름:

```text
1. policy가 observation을 입력받음
2. policy가 action tensor 출력
3. env.step(action) 호출
4. action manager가 action을 robot joint command로 변환
5. Isaac Sim이 physics step 수행
6. observation manager가 새 상태를 observation tensor로 만듦
7. reward manager가 reward 함수들을 호출
8. termination manager가 성공/실패/timeout 여부 계산
9. RSL-RL이 transition을 buffer에 저장
10. 일정 step이 쌓이면 PPO가 policy를 업데이트
```

## H1 체결로 바꿀 때 수정 위치

일단 asset을 띄워보는 테스트:

```text
scripts/create_h1_fasten_scene.py
```

여기에 작성하는 것이 좋습니다. 이건 RL 환경이 아니라 scene 검증용입니다.

RL 환경 본체:

```text
source/fasten/fasten/tasks/manager_based/fasten/fasten_env_cfg.py
```

여기에 H1, 책상, 볼트, 너트 scene과 MDP 설정을 넣습니다.

체결 reward:

```text
source/fasten/fasten/tasks/manager_based/fasten/mdp/rewards.py
```

PPO 설정:

```text
source/fasten/fasten/tasks/manager_based/fasten/agents/rsl_rl_ppo_cfg.py
```

task 이름 등록:

```text
source/fasten/fasten/tasks/manager_based/fasten/__init__.py
```

## 핵심 정리

```text
scripts/
  실행한다.
  Isaac Sim을 켜고, 환경을 만들고, 학습/테스트 루프를 돌린다.

source/
  정의한다.
  어떤 scene인지, 어떤 action/observation/reward/termination인지, 어떤 PPO 설정인지 정한다.
```

H1 체결 프로젝트에서는 먼저 `scripts/create_h1_fasten_scene.py`로 asset이 제대로 뜨는지 검증하고, 그 다음 검증된 구성을 `source/.../fasten_env_cfg.py`로 옮겨 RL task로 만드는 순서가 맞습니다.
