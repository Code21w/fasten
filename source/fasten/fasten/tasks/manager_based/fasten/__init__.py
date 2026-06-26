# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from . import agents


def _register(id_name: str, cfg_name: tuple[str, str]):
    gym.register(
        id=id_name,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.{cfg_name[0]}:{cfg_name[1]}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:PPORunnerCfg",
        },
    )


_register("Template-Fasten-v0", ("fasten_env_cfg", "FastenEnvCfg"))
_register("Fasten-Bolt-LeftApproach-v0", ("fasten_bolt_left_approach_env_cfg", "FastenBoltLeftApproachEnvCfg"))
_register("Fasten-Bolt-LeftAlign-v0", ("fasten_bolt_left_align_env_cfg", "FastenBoltLeftAlignEnvCfg"))
_register("Fasten-Bolt-RightLift-v0", ("fasten_bolt_right_lift_env_cfg", "FastenBoltRightLiftEnvCfg"))
_register("Fasten-Bolt-Handoff-v0", ("fasten_bolt_handoff_env_cfg", "FastenBoltHandoffEnvCfg"))
