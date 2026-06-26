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
    ArmHandActionsCfg,
    FastenBaseEnvCfg,
)


@configclass
class BoltLeftAlignRewardsCfg:
    """Left hand approaches the bolt, holds the head, and aligns the bolt head toward +Y."""

    left_hand_bolt_approach = RewTerm(
        func=mdp.left_hand_bolt_approach_reward,
        weight=2.0,
        params={"hand_cfg": LEFT_HAND_CFG, "close_distance": 0.08, "neutral_distance": 0.22},
    )
    left_head_grasp_pose = RewTerm(
        func=mdp.left_hand_to_bolt_head_reward, weight=2.0, params={"hand_cfg": LEFT_HAND_CFG, "std": 0.10}
    )
    head_faces_positive_y = RewTerm(func=mdp.bolt_head_faces_positive_y_reward, weight=3.0)
    objects_below_table = RewTerm(func=mdp.objects_below_height_penalty, weight=-5.0, params={"min_height": 0.45})
    success_bonus = RewTerm(
        func=mdp.left_align_success_reward,
        weight=10.0,
        params={"angle_threshold_deg": 10.0},
    )
    dropped_failure = RewTerm(func=mdp.object_dropped_reward, weight=-20.0, params={"min_height": 0.45})
    hand_near_bolt_motion = RewTerm(
        func=mdp.hand_near_bolt_motion_reward,
        weight=2.0,
        params={"hand_cfg": LEFT_HAND_CFG, "near_distance": 0.08, "lin_vel_scale": 0.15, "ang_vel_scale": 1.0},
    )
    bolt_motion_smoothness = RewTerm(
        func=mdp.bolt_motion_smoothness_penalty,
        weight=-2.0,
        params={"lin_vel_threshold": 0.25, "ang_vel_threshold": 2.0},
    )
    nut_motion = RewTerm(
        func=mdp.nut_motion_penalty,
        weight=-20.0,
        params={"lin_vel_threshold": 0.03, "ang_vel_threshold": 0.25},
    )
    bolt_xy_workspace = RewTerm(func=mdp.bolt_xy_workspace_penalty, weight=-20.0, params={"radius": 0.15})
    joint_motion_minimize = RewTerm(
        func=mdp.joint_velocity_penalty,
        weight=-0.002,
        params={"asset_cfg": ARM_HAND_ENTITY_CFG},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.04)


@configclass
class BoltLeftAlignTerminationsCfg:
    success = DoneTerm(
        func=mdp.left_align_success,
        params={"angle_threshold_deg": 10.0},
    )
    dropped = DoneTerm(func=mdp.object_dropped, params={"min_height": 0.45})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FastenBoltLeftAlignEnvCfg(FastenBaseEnvCfg):
    """Stage 1: align the bolt with the left hand."""

    actions: ArmHandActionsCfg = ArmHandActionsCfg()
    rewards: BoltLeftAlignRewardsCfg = BoltLeftAlignRewardsCfg()
    terminations: BoltLeftAlignTerminationsCfg = BoltLeftAlignTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 6.0
