import argparse

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Random agent for Isaac Lab environments.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg, SimulationContext

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.assets.articulation import ArticulationCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
from isaaclab.assets import RigidObject, RigidObjectCfg
from isaaclab.sensors import CameraCfg, ContactSensorCfg, RayCasterCfg, patterns



from pathlib import Path

import torch
import numpy as np  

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
        pos=(0.5, 0.1, 1.05),
    ),
)

NUT_CONFIG = RigidObjectCfg(
    spawn=sim_utils.UsdFileCfg(usd_path=str(NUT_USD)),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=(0.5, -0.1, 1.02),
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
class NewRobotsSceneCfg(InteractiveSceneCfg):
    """Designs the scene."""

    # Ground-plane
    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    # lights
    dome_light = AssetBaseCfg(
        prim_path="/World/Light", spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75))
    )
    
    # table
    table_object = TABLE_CONFIG.replace(prim_path="{ENV_REGEX_NS}/table")

    # bolt
    bolt_object = BOLT_CONFIG.replace(prim_path="{ENV_REGEX_NS}/bolt")
    
    # nut
    nut_object = NUT_CONFIG.replace(prim_path="{ENV_REGEX_NS}/nut")


    # robot
    H1 = ROBOT_CONFIG.replace(prim_path="{ENV_REGEX_NS}/H1")

    # camera
    camera = CAMERA_CONFIG.replace(prim_path="{ENV_REGEX_NS}/H1/torso_link/camera_link/camera")



    



def random_rpy_quat(num_instances: int, device: torch.device) -> torch.Tensor:
    """Create random roll-pitch-yaw rotations as quaternions in (w, x, y, z)."""
    roll = torch.rand(num_instances, device=device) * 2.0 * torch.pi - torch.pi
    pitch = torch.rand(num_instances, device=device) * 2.0 * torch.pi - torch.pi
    yaw = torch.rand(num_instances, device=device) * 2.0 * torch.pi - torch.pi

    cr = torch.cos(roll * 0.5)
    sr = torch.sin(roll * 0.5)
    cp = torch.cos(pitch * 0.5)
    sp = torch.sin(pitch * 0.5)
    cy = torch.cos(yaw * 0.5)
    sy = torch.sin(yaw * 0.5)

    quat = torch.empty((num_instances, 4), device=device)
    quat[:, 0] = cr * cp * cy + sr * sp * sy
    quat[:, 1] = sr * cp * cy - cr * sp * sy
    quat[:, 2] = cr * sp * cy + sr * cp * sy
    quat[:, 3] = cr * cp * sy - sr * sp * cy
    return quat / torch.linalg.norm(quat, dim=-1, keepdim=True)


def reset_object_with_random_rotation(scene: InteractiveScene, rigid_object: RigidObject):
    """Keep the configured object position and randomize only its root orientation."""
    root_state = rigid_object.data.default_root_state.clone()
    root_state[:, :3] += scene.env_origins
    root_state[:, 3:7] = random_rpy_quat(rigid_object.num_instances, rigid_object.device)
    root_state[:, 7:] = 0.0

    rigid_object.write_root_pose_to_sim(root_state[:, :7])
    rigid_object.write_root_velocity_to_sim(root_state[:, 7:])
    rigid_object.reset()


def run_simulation(sim: sim_utils.SimulationContext, scene: InteractiveScene):
    """Run indefinitely and randomize only the bolt RPY rotation when simulation starts."""
    sim_dt = sim.get_physics_dt()
    sim_time = 0.0
    step_count = 0
    randomized_on_play = False

    bolt_object = scene["bolt_object"]
    nut_object = scene["nut_object"]

    while simulation_app.is_running():
        if sim.is_stopped():
            sim_time = 0.0
            step_count = 0
            randomized_on_play = False
            simulation_app.update()
            continue

        if not sim.is_playing():
            simulation_app.update()
            continue

        if not randomized_on_play:
            reset_object_with_random_rotation(scene, bolt_object)
            reset_object_with_random_rotation(scene, nut_object)
            scene.write_data_to_sim()
            randomized_on_play = True

        scene.write_data_to_sim()
        sim.step()
        sim_time += sim_dt
        step_count += 1
        scene.update(sim_dt)

def main():
    """Main function."""
    # Initialize the simulation context
    sim_cfg = sim_utils.SimulationCfg(
        device=args_cli.device,
        physx=sim_utils.PhysxCfg(
            gpu_collision_stack_size=2**31,
        )
    )
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([3.5, 0.0, 3.2], [0.0, 0.0, 0.5])
    # Design scene
    scene_cfg = NewRobotsSceneCfg(args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)
    # Play the simulator
    sim.reset()
    # Now we are ready!
    print("[INFO]: Setup complete...")
    # Run the simulator
    run_simulation(sim, scene)
    # sim_dt = sim.get_physics_dt()

    # while simulation_app.is_running():
    #     scene.write_data_to_sim()
    #     sim.step()
    #     scene.update(sim_dt)



if __name__ == "__main__":
    main()
    simulation_app.close()
