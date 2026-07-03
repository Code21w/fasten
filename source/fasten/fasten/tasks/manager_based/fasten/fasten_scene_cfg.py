# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

##
# Pre-defined configs
##




# assets path
ASSET_DIR = Path("/home/lhs/fasten/source/fasten/fasten/tasks/manager_based/fasten/assets")
TABLE_USD = ASSET_DIR / "props" / "table.usdc"
BOLT_USD = ASSET_DIR / "props" / "bolt_m42.usdc"
NUT_USD = ASSET_DIR / "props" / "nut_m42.usdc"
ROBOT_USD = ASSET_DIR / "robots" / "h1_2_description" / "h1_2" / "h1_2.usd"

ROBOT_CONFIG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(ROBOT_USD),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            fix_root_link=True,
        )
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 1.0297),
    ),
    actuators={
        "hip_joint": ImplicitActuatorCfg(
            joint_names_expr=["left_hip_yaw_joint" , "right_hip_yaw_joint"],
            damping=None,
            stiffness=None,
        ),
        "torso_joint": ImplicitActuatorCfg(
            joint_names_expr=["torso_joint"],
            damping=None,
            stiffness=None,
        ),
        "left_shoulder_pitch_joint": ImplicitActuatorCfg(
            joint_names_expr=["left_shoulder_pitch_joint"],
            damping=None,
            stiffness=None,
        ),
        "left_shoulder_roll_joint": ImplicitActuatorCfg(
            joint_names_expr=["left_shoulder_roll_joint"],
            damping=None,
            stiffness=None,
        ),
        "left_shoulder_yaw_joint": ImplicitActuatorCfg(
            joint_names_expr=["left_shoulder_yaw_joint"],
            damping=None,
            stiffness=None,
        ),
        "left_elbow_joint": ImplicitActuatorCfg(
            joint_names_expr=["left_elbow_joint"],
            damping=None,
            stiffness=None,
        ),
        "left_wrist_roll_joint": ImplicitActuatorCfg(
            joint_names_expr=["left_wrist_roll_joint"],
            damping=None,
            stiffness=None,
        ),
        "left_wrist_pitch_joint": ImplicitActuatorCfg(
            joint_names_expr=["left_wrist_pitch_joint"],
            damping=None,
            stiffness=None,
        ),
        "left_wrist_yaw_joint": ImplicitActuatorCfg(
            joint_names_expr=["left_wrist_yaw_joint"],
            damping=None,
            stiffness=None,
        ),
        "right_shoulder_pitch_joint": ImplicitActuatorCfg(
            joint_names_expr=["right_shoulder_pitch_joint"],
            damping=None,
            stiffness=None,
        ),
        "right_shoulder_roll_joint": ImplicitActuatorCfg(
            joint_names_expr=["right_shoulder_roll_joint"],
            damping=None,
            stiffness=None,
        ),
        "right_shoulder_yaw_joint": ImplicitActuatorCfg(
            joint_names_expr=["right_shoulder_yaw_joint"],
            damping=None,
            stiffness=None,
        ),
        "right_elbow_joint": ImplicitActuatorCfg(
            joint_names_expr=["right_elbow_joint"],
            damping=None,
            stiffness=None,
        ),
        "right_wrist_roll_joint": ImplicitActuatorCfg(
            joint_names_expr=["right_wrist_roll_joint"],
            damping=None,
            stiffness=None,
        ),
        "right_wrist_pitch_joint": ImplicitActuatorCfg(
            joint_names_expr=["right_wrist_pitch_joint"],
            damping=None,
            stiffness=None,
        ),
        "right_wrist_yaw_joint": ImplicitActuatorCfg(
            joint_names_expr=["right_wrist_yaw_joint"],
            damping=None,
            stiffness=None,
        ),
        "L_thumb_proximal_yaw_joint": ImplicitActuatorCfg(
            joint_names_expr=["L_thumb_proximal_yaw_joint"],
            damping=None,
            stiffness=None,
        ),
        "L_thumb_proximal_pitch_joint": ImplicitActuatorCfg(
            joint_names_expr=["L_thumb_proximal_pitch_joint"],
            damping=None,
            stiffness=None,
        ),
        "L_thumb_intermediate_joint": ImplicitActuatorCfg(
            joint_names_expr=["L_thumb_intermediate_joint"],
            damping=None,
            stiffness=None,
        ),
        "L_thumb_distal_joint": ImplicitActuatorCfg(
            joint_names_expr=["L_thumb_distal_joint"],
            damping=None,
            stiffness=None,
        ),
        "L_index_proximal_joint": ImplicitActuatorCfg(
            joint_names_expr=["L_index_proximal_joint"],
            damping=None,
            stiffness=None,
        ),
        "L_index_intermediate_joint": ImplicitActuatorCfg(
            joint_names_expr=["L_index_intermediate_joint"],
            damping=None,
            stiffness=None,
        ),
        "L_middle_proximal_joint": ImplicitActuatorCfg(
            joint_names_expr=["L_middle_proximal_joint"],
            damping=None,
            stiffness=None,
        ),
        "L_middle_intermediate_joint": ImplicitActuatorCfg(
            joint_names_expr=["L_middle_intermediate_joint"],
            damping=None,
            stiffness=None,
        ),
        "L_ring_proximal_joint": ImplicitActuatorCfg(
            joint_names_expr=["L_ring_proximal_joint"],
            damping=None,
            stiffness=None,
        ),
        "L_ring_intermediate_joint": ImplicitActuatorCfg(
            joint_names_expr=["L_ring_intermediate_joint"],
            damping=None,
            stiffness=None,
        ),
        "R_thumb_proximal_yaw_joint": ImplicitActuatorCfg(
            joint_names_expr=["R_thumb_proximal_yaw_joint"],
            damping=None,
            stiffness=None,
        ),
        "R_thumb_proximal_pitch_joint": ImplicitActuatorCfg(
            joint_names_expr=["R_thumb_proximal_pitch_joint"],
            damping=None,
            stiffness=None,
        ),
        "R_thumb_intermediate_joint": ImplicitActuatorCfg(
            joint_names_expr=["R_thumb_intermediate_joint"],
            damping=None,
            stiffness=None,
        ),
        "R_thumb_distal_joint": ImplicitActuatorCfg(
            joint_names_expr=["R_thumb_distal_joint"],
            damping=None,
            stiffness=None,
        ),
        "R_index_proximal_joint": ImplicitActuatorCfg(
            joint_names_expr=["R_index_proximal_joint"],
            damping=None,
            stiffness=None,
        ),
        "R_index_intermediate_joint": ImplicitActuatorCfg(
            joint_names_expr=["R_index_intermediate_joint"],
            damping=None,
            stiffness=None,
        ),
        "R_middle_proximal_joint": ImplicitActuatorCfg(
            joint_names_expr=["R_middle_proximal_joint"],
            damping=None,
            stiffness=None,
        ),
        "R_middle_intermediate_joint": ImplicitActuatorCfg(
            joint_names_expr=["R_middle_intermediate_joint"],
            damping=None,
            stiffness=None,
        ),
        "R_ring_proximal_joint": ImplicitActuatorCfg(
            joint_names_expr=["R_ring_proximal_joint"],
            damping=None,
            stiffness=None,
        ),
        "R_ring_intermediate_joint": ImplicitActuatorCfg(
            joint_names_expr=["R_ring_intermediate_joint"],
            damping=None,
            stiffness=None,
        ),
    },
)

TABLE_CONFIG = AssetBaseCfg(
      spawn=sim_utils.UsdFileCfg(
          usd_path=str(TABLE_USD),
          rigid_props=sim_utils.RigidBodyPropertiesCfg(
              kinematic_enabled=True,
              disable_gravity=True,
          ),
          collision_props=sim_utils.CollisionPropertiesCfg(),
      ),
      init_state=AssetBaseCfg.InitialStateCfg(
          pos=(0.45, 0.0, 0.1),
          rot=(0.7071, 0.0, 0.0, 0.7071),
      ),
  )


BOLT_CONFIG = RigidObjectCfg(
    spawn=sim_utils.UsdFileCfg(usd_path=str(BOLT_USD)),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.5, 0.01, 0.97247),
        # Rotate local -Z, the bolt head direction, around world X by -90 degrees.
        rot=(0.7071, -0.7071, 0.0, 0.0),
    ),
)

NUT_CONFIG = RigidObjectCfg(
    spawn=sim_utils.UsdFileCfg(usd_path=str(NUT_USD)),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.5, -0.3, 1.02),
    ),
)

CAMERA_CONFIG = CameraCfg(
    spawn=sim_utils.PinholeCameraCfg(
        focal_length=24.0,
        focus_distance=400.0,
        horizontal_aperture=20.955,
        clipping_range=(0.1, 1.0e5),
    ),
    data_types=["rgb", "distance_to_image_plane"],
    update_period=0.1,
    height=480,
    width=640,
    offset=CameraCfg.OffsetCfg(
        pos=(0.0, 0.0, 0.00),
        rot=(0.5, -0.5, 0.5, -0.5),
        convention="ros",
    ),
)

##
# Scene definition
##


@configclass
class FastenSceneCfg(InteractiveSceneCfg):
    """Scene configuration for the H1 bolt-nut fastening task."""

    # ground plane
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    # fixed table
    table = TABLE_CONFIG.replace(prim_path="{ENV_REGEX_NS}/table")

    # task objects
    bolt = BOLT_CONFIG.replace(prim_path="{ENV_REGEX_NS}/bolt")
    nut = NUT_CONFIG.replace(prim_path="{ENV_REGEX_NS}/nut")

    # humanoid robot
    robot: ArticulationCfg = ROBOT_CONFIG.replace(prim_path="{ENV_REGEX_NS}/H1")

    # RGB-D camera is intentionally not spawned for GT-pose RL tasks.
    # Enable it in a vision-specific scene/env config and run with --enable_cameras.
    # camera = CAMERA_CONFIG.replace(prim_path="{ENV_REGEX_NS}/H1/torso_link/camera_link/camera")


