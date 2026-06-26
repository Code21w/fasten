# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from . import mdp
from .fasten_base_env_cfg import (
    ARM_HAND_ENTITY_CFG,
    LEFT_HAND_CFG,
    RIGHT_HAND_CFG,
    ArmHandActionsCfg,
    FastenBaseEnvCfg,
)


@configclass
class BoltLeftApproachRewardsCfg:
    """Left hand approaches the bolt while the right hand stays away."""

    left_hand_bolt_approach = RewTerm(
        func=mdp.left_hand_bolt_approach_reward,
        weight=3.0,
        params={"hand_cfg": LEFT_HAND_CFG, "close_distance": 0.005, "neutral_distance": 0.25},
    )
    right_hand_near_bolt = RewTerm(
        func=mdp.right_hand_bolt_range_penalty,
        weight=-5.0,
        params={"hand_cfg": RIGHT_HAND_CFG, "range_threshold": 0.005},
    )
    touch_success = RewTerm(
        func=mdp.left_hand_bolt_touch_reward,
        weight=5.0,
        params={"hand_cfg": LEFT_HAND_CFG, "touch_threshold": 0.005},
    )
    success_bonus = RewTerm(
        func=mdp.left_hand_bolt_touch_hold_success_reward,
        weight=20.0,
        params={"hand_cfg": LEFT_HAND_CFG, "touch_threshold": 0.005, "hold_time_s": 1},
    )
    joint_motion_minimize = RewTerm(
        func=mdp.joint_velocity_penalty,
        weight=-0.002,
        params={"asset_cfg": ARM_HAND_ENTITY_CFG},
    )
    dropped_failure = RewTerm(func=mdp.object_dropped_reward, weight=-20.0, params={"min_height": 0.45})
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.03)
    action_acceleration = RewTerm(func=mdp.action_acceleration_l2, weight=-0.005)


@configclass
class BoltLeftApproachTerminationsCfg:
    success = DoneTerm(
        func=mdp.left_hand_bolt_touch_success,
        params={"hand_cfg": LEFT_HAND_CFG, "touch_threshold": 0.005, "hold_time_s": 1},
    )
    dropped = DoneTerm(func=mdp.object_dropped, params={"min_height": 0.45})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FastenBoltLeftApproachEnvCfg(FastenBaseEnvCfg):
    """Stage: reach the bolt with the left hand only."""

    actions: ArmHandActionsCfg = ArmHandActionsCfg()
    rewards: BoltLeftApproachRewardsCfg = BoltLeftApproachRewardsCfg()
    terminations: BoltLeftApproachTerminationsCfg = BoltLeftApproachTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 5.0
