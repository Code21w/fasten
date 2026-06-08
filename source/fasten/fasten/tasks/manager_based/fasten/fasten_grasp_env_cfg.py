# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .fasten_base_env_cfg import LEFT_HAND_CFG, RIGHT_HAND_CFG, ArmHandActionsCfg, FastenBaseEnvCfg

@configclass
class GraspRewardsCfg:
    grasp_proximity = RewTerm(
        func=mdp.grasp_proximity_reward,
        weight=3.0,
        params={"right_hand_cfg": RIGHT_HAND_CFG, "left_hand_cfg": LEFT_HAND_CFG, "std": 0.12},
    )
    object_stability = RewTerm(func=mdp.object_velocity_penalty, weight=-0.05)
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)


@configclass
class GraspTerminationsCfg:
    success = DoneTerm(
        func=mdp.grasp_success,
        params={"right_hand_cfg": RIGHT_HAND_CFG, "left_hand_cfg": LEFT_HAND_CFG, "threshold": 0.055},
    )
    dropped = DoneTerm(func=mdp.object_dropped, params={"min_height": 0.45})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FastenGraspEnvCfg(FastenBaseEnvCfg):
    """Stage 2: close and stabilize the grasp around bolt and nut."""

    actions: ArmHandActionsCfg = ArmHandActionsCfg()
    rewards: GraspRewardsCfg = GraspRewardsCfg()
    terminations: GraspTerminationsCfg = GraspTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 6.0


