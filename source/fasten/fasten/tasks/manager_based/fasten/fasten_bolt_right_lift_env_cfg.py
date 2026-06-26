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
    RIGHT_FINGER_ENTITY_CFG,
    RIGHT_HAND_CFG,
    ArmHandActionsCfg,
    FastenBaseEnvCfg,
)


@configclass
class BoltRightLiftRewardsCfg:
    """Right hand approaches the threaded side, grasps the bolt, and lifts it."""

    right_hand_bolt_approach = RewTerm(
        func=mdp.right_hand_bolt_approach_reward,
        weight=2.0,
        params={"hand_cfg": RIGHT_HAND_CFG, "close_distance": 0.08, "neutral_distance": 0.22},
    )
    right_close_fingers_near_bolt = RewTerm(
        func=mdp.right_fingers_close_near_bolt_reward,
        weight=2.0,
        params={"right_hand_cfg": RIGHT_HAND_CFG, "right_finger_cfg": RIGHT_FINGER_ENTITY_CFG, "near_threshold": 0.10},
    )
    right_near_head = RewTerm(
        func=mdp.right_hand_near_bolt_head_penalty,
        weight=-2.0,
        params={"right_hand_cfg": RIGHT_HAND_CFG, "head_threshold": 0.08},
    )
    right_grasp_lift = RewTerm(
        func=mdp.right_grasp_lift_reward,
        weight=4.0,
        params={"right_hand_cfg": RIGHT_HAND_CFG, "right_finger_cfg": RIGHT_FINGER_ENTITY_CFG, "target_height": 1.12},
    )
    drop_after_right_lift = RewTerm(
        func=mdp.drop_after_right_lift_penalty,
        weight=-4.0,
        params={"right_hand_cfg": RIGHT_HAND_CFG, "right_finger_cfg": RIGHT_FINGER_ENTITY_CFG, "drop_height": 0.75},
    )
    objects_below_table = RewTerm(func=mdp.objects_below_height_penalty, weight=-5.0, params={"min_height": 0.45})
    joint_motion_minimize = RewTerm(
        func=mdp.joint_velocity_penalty,
        weight=-0.002,
        params={"asset_cfg": ARM_HAND_ENTITY_CFG},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.04)


@configclass
class BoltRightLiftTerminationsCfg:
    success = DoneTerm(
        func=mdp.right_lift_success,
        params={"right_hand_cfg": RIGHT_HAND_CFG, "right_finger_cfg": RIGHT_FINGER_ENTITY_CFG, "min_height": 1.08},
    )
    dropped = DoneTerm(func=mdp.object_dropped, params={"min_height": 0.45})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FastenBoltRightLiftEnvCfg(FastenBaseEnvCfg):
    """Stage 2: grasp and lift the bolt with the right hand."""

    actions: ArmHandActionsCfg = ArmHandActionsCfg()
    rewards: BoltRightLiftRewardsCfg = BoltRightLiftRewardsCfg()
    terminations: BoltRightLiftTerminationsCfg = BoltRightLiftTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 8.0
