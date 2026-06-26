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
    LEFT_FINGER_ENTITY_CFG,
    LEFT_HAND_CFG,
    RIGHT_FINGER_ENTITY_CFG,
    RIGHT_HAND_CFG,
    ArmHandActionsCfg,
    FastenBaseEnvCfg,
)


@configclass
class BoltHandoffRewardsCfg:
    """Left hand grasps the bolt head while the right hand releases the lifted bolt."""

    right_holding_lift = RewTerm(
        func=mdp.right_grasp_lift_reward,
        weight=1.5,
        params={"right_hand_cfg": RIGHT_HAND_CFG, "right_finger_cfg": RIGHT_FINGER_ENTITY_CFG, "target_height": 1.10},
    )
    left_grasp_head_after_right_lift = RewTerm(
        func=mdp.left_grasps_head_after_right_lift_reward,
        weight=4.0,
        params={
            "right_hand_cfg": RIGHT_HAND_CFG,
            "left_hand_cfg": LEFT_HAND_CFG,
            "right_finger_cfg": RIGHT_FINGER_ENTITY_CFG,
            "left_finger_cfg": LEFT_FINGER_ENTITY_CFG,
            "lifted_height": 1.08,
        },
    )
    right_open_after_left_grasp = RewTerm(
        func=mdp.right_fingers_open_after_left_grasp_reward,
        weight=3.0,
        params={
            "left_hand_cfg": LEFT_HAND_CFG,
            "right_finger_cfg": RIGHT_FINGER_ENTITY_CFG,
            "left_finger_cfg": LEFT_FINGER_ENTITY_CFG,
        },
    )
    objects_below_table = RewTerm(func=mdp.objects_below_height_penalty, weight=-5.0, params={"min_height": 0.45})
    joint_motion_minimize = RewTerm(
        func=mdp.joint_velocity_penalty,
        weight=-0.002,
        params={"asset_cfg": ARM_HAND_ENTITY_CFG},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.04)


@configclass
class BoltHandoffTerminationsCfg:
    success = DoneTerm(
        func=mdp.handoff_success,
        params={
            "left_hand_cfg": LEFT_HAND_CFG,
            "right_finger_cfg": RIGHT_FINGER_ENTITY_CFG,
            "left_finger_cfg": LEFT_FINGER_ENTITY_CFG,
        },
    )
    dropped = DoneTerm(func=mdp.object_dropped, params={"min_height": 0.45})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FastenBoltHandoffEnvCfg(FastenBaseEnvCfg):
    """Stage 3: left hand takes the bolt, then right hand releases."""

    actions: ArmHandActionsCfg = ArmHandActionsCfg()
    rewards: BoltHandoffRewardsCfg = BoltHandoffRewardsCfg()
    terminations: BoltHandoffTerminationsCfg = BoltHandoffTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 8.0
