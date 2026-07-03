# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

from . import mdp
from .fasten_scene_cfg import FastenSceneCfg

##
# MDP settings
##

ARM_JOINTS = [
    "torso_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]

LEFT_FINGER_JOINTS = [
    "L_thumb_proximal_yaw_joint",
    "L_thumb_proximal_pitch_joint",
    "L_thumb_intermediate_joint",
    "L_thumb_distal_joint",
    "L_index_proximal_joint",
    "L_index_intermediate_joint",
    "L_middle_proximal_joint",
    "L_middle_intermediate_joint",
    "L_ring_proximal_joint",
    "L_ring_intermediate_joint",
]

RIGHT_FINGER_JOINTS = [
    "R_thumb_proximal_yaw_joint",
    "R_thumb_proximal_pitch_joint",
    "R_thumb_intermediate_joint",
    "R_thumb_distal_joint",
    "R_index_proximal_joint",
    "R_index_intermediate_joint",
    "R_middle_proximal_joint",
    "R_middle_intermediate_joint",
    "R_ring_proximal_joint",
    "R_ring_intermediate_joint",
]

HAND_JOINTS = LEFT_FINGER_JOINTS + RIGHT_FINGER_JOINTS

ARM_HAND_JOINTS = ARM_JOINTS + HAND_JOINTS
RIGHT_HAND_CFG = SceneEntityCfg("robot", body_names=["R_hand_base_link"], preserve_order=True)
LEFT_HAND_CFG = SceneEntityCfg("robot", body_names=["L_middle_intermediate"], preserve_order=True)
ARM_ENTITY_CFG = SceneEntityCfg("robot", joint_names=ARM_JOINTS, preserve_order=True)
LEFT_FINGER_ENTITY_CFG = SceneEntityCfg("robot", joint_names=LEFT_FINGER_JOINTS, preserve_order=True)
RIGHT_FINGER_ENTITY_CFG = SceneEntityCfg("robot", joint_names=RIGHT_FINGER_JOINTS, preserve_order=True)
ARM_HAND_ENTITY_CFG = SceneEntityCfg("robot", joint_names=ARM_HAND_JOINTS, preserve_order=True)


@configclass
class ArmActionsCfg:
    """Arm-only actions for the approach stage."""

    arm_joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=ARM_JOINTS,
        scale=0.10,
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class ArmHandActionsCfg:
    """Arm and finger actions for grasping and object manipulation stages."""

    arm_hand_joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=ARM_HAND_JOINTS,
        scale=0.05,
        use_default_offset=True,
        preserve_order=True,
    )


@configclass
class ObservationsCfg:
    """GT-pose observations for all fastening stages."""

    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, params={"asset_cfg": ARM_HAND_ENTITY_CFG})
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, params={"asset_cfg": ARM_HAND_ENTITY_CFG})
        bolt_pose = ObsTerm(func=mdp.bolt_pose_w)
        nut_pose = ObsTerm(func=mdp.nut_pose_w)
        bolt_to_nut = ObsTerm(func=mdp.bolt_to_nut_pos_w)
        right_hand_to_bolt = ObsTerm(func=mdp.right_hand_to_bolt_pos_w, params={"hand_cfg": RIGHT_HAND_CFG})
        right_hand_to_bolt_thread = ObsTerm(
            func=mdp.right_hand_to_bolt_thread_pos_w, params={"hand_cfg": RIGHT_HAND_CFG}
        )
        left_hand_to_bolt_head = ObsTerm(func=mdp.left_hand_to_bolt_head_pos_w, params={"hand_cfg": LEFT_HAND_CFG})
        right_hand_to_nut = ObsTerm(func=mdp.right_hand_to_nut_pos_w, params={"hand_cfg": RIGHT_HAND_CFG})
        bolt_tip_to_nut_hole = ObsTerm(func=mdp.bolt_tip_to_nut_hole_pos_w)
        axis_alignment = ObsTerm(func=mdp.bolt_nut_axis_alignment_obs)
        lateral_error = ObsTerm(func=mdp.bolt_nut_lateral_error_obs)
        axial_progress = ObsTerm(func=mdp.bolt_nut_axial_progress_obs)

        def __post_init__(self) -> None:
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    # """Reset/domain randomization events."""

    # randomize_bolt_rotation = EventTerm(
    #     func=mdp.reset_root_state_uniform,
    #     mode="reset",
    #     params={
    #         "asset_cfg": SceneEntityCfg("bolt"),
    #         "pose_range": {
    #             "roll": (-3.14159, 3.14159),
    #             "pitch": (-3.14159, 3.14159),
    #             "yaw": (-3.14159, 3.14159),
    #         },
    #         "velocity_range": {},
    #     },
    # )
    pass

@configclass
class FastenBaseEnvCfg(ManagerBasedRLEnvCfg):
    """Common scene and simulation settings for GT-pose fastening stages."""

    scene: FastenSceneCfg = FastenSceneCfg(num_envs=1024, env_spacing=2.0)
    observations: ObservationsCfg = ObservationsCfg()
    events: EventCfg = EventCfg()

    def __post_init__(self) -> None:
        self.decimation = 2
        self.episode_length_s = 6.0
        self.viewer.eye = (3.5, 0.0, 3.2)
        self.viewer.lookat = (0.4, 0.0, 0.9)
        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        self.sim.physx.gpu_collision_stack_size = 2**31
        self.sim.physx.gpu_max_rigid_contact_count = 2**24
        self.sim.physx.gpu_max_rigid_patch_count = 2**18


