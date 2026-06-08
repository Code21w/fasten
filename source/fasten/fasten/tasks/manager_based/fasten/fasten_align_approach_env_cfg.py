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
class AlignApproachRewardsCfg:
    distance = RewTerm(func=mdp.bolt_nut_distance_reward, weight=2.0, params={"std": 0.25})
    axis_alignment = RewTerm(func=mdp.bolt_nut_axis_alignment, weight=4.0)
    lateral_error = RewTerm(func=mdp.bolt_nut_lateral_error_penalty, weight=-2.0)
    grasp_proximity = RewTerm(
        func=mdp.grasp_proximity_reward,
        weight=1.0,
        params={"right_hand_cfg": RIGHT_HAND_CFG, "left_hand_cfg": LEFT_HAND_CFG, "std": 0.16},
    )
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-0.01)


@configclass
class AlignApproachTerminationsCfg:
    success = DoneTerm(
        func=mdp.align_approach_success,
        params={"alignment_threshold": 0.96, "distance_threshold": 0.08, "lateral_threshold": 0.025},
    )
    dropped = DoneTerm(func=mdp.object_dropped, params={"min_height": 0.45})
    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class FastenAlignApproachEnvCfg(FastenBaseEnvCfg):
    """Stage 3: bring bolt and nut together while aligning their center axes."""

    actions: ArmHandActionsCfg = ArmHandActionsCfg()
    rewards: AlignApproachRewardsCfg = AlignApproachRewardsCfg()
    terminations: AlignApproachTerminationsCfg = AlignApproachTerminationsCfg()

    def __post_init__(self) -> None:
        super().__post_init__()
        self.episode_length_s = 8.0


