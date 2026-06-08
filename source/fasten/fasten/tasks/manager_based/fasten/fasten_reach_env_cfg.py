# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .fasten_base_env_cfg import (
    ARM_ENTITY_CFG,
    LEFT_HAND_CFG,
    RIGHT_HAND_CFG,
    ArmActionsCfg,
    FastenBaseEnvCfg,
)

@configclass
class ReachRewardsCfg:
    right_hand_to_bolt = RewTerm(
        func=mdp.right_hand_to_bolt_reward,
        weight=2.0,
        params={"hand_cfg": RIGHT_HAND_CFG, "std": 0.25},
    )
    left_hand_to_nut = RewTerm(
        func=mdp.left_hand_to_nut_reward,
        weight=2.0,
        params={"hand_cfg": LEFT_HAND_CFG, "std": 0.25},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)
    arm_joint_vel = RewTerm(
        func=mdp.joint_velocity_penalty,
        weight=-0.001,
        params={"asset_cfg": ARM_ENTITY_CFG},
    )


@configclass
class ReachTerminationsCfg:
    success = DoneTerm(
        func=mdp.reach_success,
        params={"right_hand_cfg": RIGHT_HAND_CFG, "left_hand_cfg": LEFT_HAND_CFG, "threshold": 0.08},
    )
    dropped = DoneTerm(func=mdp.object_dropped, params={"min_height": 0.45})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FastenReachEnvCfg(FastenBaseEnvCfg):
    """Stage 1: move the hands toward the bolt and nut using GT poses."""

    actions: ArmActionsCfg = ArmActionsCfg()
    rewards: ReachRewardsCfg = ReachRewardsCfg()
    terminations: ReachTerminationsCfg = ReachTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 5.0


