import argparse
from pathlib import Path

import torch

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Bolt-nut fastening interaction test.")
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument("--approach_force", type=float, default=0.005, help="Force magnitude pushing bolt and nut together.")
parser.add_argument("--spin_torque", type=float, default=0.00065, help="Torque magnitude rotating bolt and nut.")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import omni.ui as ui

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveScene, InteractiveSceneCfg


ASSET_DIR = Path("/home/lhs/fasten/source/fasten/fasten/tasks/manager_based/fasten/assets")
BOLT_USD = ASSET_DIR / "props" / "bolt_m42.usdc"
NUT_USD = ASSET_DIR / "props" / "nut_m42.usdc"
CYLINDER_USD = ASSET_DIR / "props" / "fasten_cylinder.usdc"


# TODO: Replace these with the exact positions/orientations after visual inspection.
BOLT_POS = (-0.1, 0.0, 1.0)
NUT_POS = (0.1, 0.0, 1.0)
CYLINDER_POS = (0.0, 0.0, 1.0)
BOLT_ROT = (0.70710678, 0.0, 0.70710678, 0.0)  # quaternion: w, x, y, z, Y-axis 90 deg
NUT_ROT = (0.70710678, 0.0, 0.70710678, 0.0)
CYLINDER_ROT = (1.0, 0.0, 0.0, 0.0)

# Assumption for this first test: bolt and nut spin around the global X axis.
SPIN_AXIS = (1.0, 0.0, 0.0)


BOLT_CONFIG = RigidObjectCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(BOLT_USD),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            kinematic_enabled=False,
            linear_damping=2.0,
            angular_damping=2.0,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=BOLT_POS,
        rot=BOLT_ROT,
    ),
)

NUT_CONFIG = RigidObjectCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(NUT_USD),
        scale=(1.015, 1.015, 1.015),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            kinematic_enabled=False,
            linear_damping=2.0,
            angular_damping=2.0,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(
        pos=NUT_POS,
        rot=NUT_ROT,
    ),
)

CYLINDER_CONFIG = AssetBaseCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(CYLINDER_USD),
        scale=(1.1, 1.15, 1.15),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=True,
            kinematic_enabled=True,
        ),
        collision_props=sim_utils.CollisionPropertiesCfg(),
        visual_material=sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.25, 0.55, 1.0),
            opacity=0.35,
        ),
    ),
    init_state=AssetBaseCfg.InitialStateCfg(
        pos=CYLINDER_POS,
        rot=CYLINDER_ROT,
    ),
)


class FastenTestSceneCfg(InteractiveSceneCfg):
    """Scene with only bolt and nut for fastening behavior checks."""

    ground = AssetBaseCfg(prim_path="/World/defaultGroundPlane", spawn=sim_utils.GroundPlaneCfg())

    dome_light = AssetBaseCfg(
        prim_path="/World/Light",
        spawn=sim_utils.DomeLightCfg(intensity=3000.0, color=(0.75, 0.75, 0.75)),
    )

    bolt = BOLT_CONFIG.replace(prim_path="{ENV_REGEX_NS}/Bolt")
    nut = NUT_CONFIG.replace(prim_path="{ENV_REGEX_NS}/Nut")
    fasten_cylinder = CYLINDER_CONFIG.replace(prim_path="{ENV_REGEX_NS}/FastenCylinder")


def _make_wrench(bolt, nut, force_mag: float, torque_mag: float):
    """Create force/torque tensors for bolt and nut."""
    device = bolt.device
    num_envs = bolt.num_instances

    spin_axis = torch.tensor(SPIN_AXIS, device=device, dtype=torch.float32)
    spin_axis = spin_axis / torch.linalg.norm(spin_axis)

    direction = nut.data.root_link_pos_w - bolt.data.root_link_pos_w
    direction = direction / torch.clamp(torch.linalg.norm(direction, dim=-1, keepdim=True), min=1.0e-6)

    bolt_forces = torch.zeros((num_envs, 1, 3), device=device)
    nut_forces = torch.zeros((num_envs, 1, 3), device=device)
    bolt_torques = torch.zeros((num_envs, 1, 3), device=device)
    nut_torques = torch.zeros((num_envs, 1, 3), device=device)

    bolt_forces[:, 0, :] = force_mag * direction
    nut_forces[:, 0, :] = -force_mag * direction

    bolt_torques[:, 0, :] = torque_mag * spin_axis
    nut_torques[:, 0, :] = -torque_mag * spin_axis

    return bolt_forces, nut_forces, bolt_torques, nut_torques


class ControlState:
    """Small UI state container for starting and resetting the test."""

    def __init__(self):
        self.running = False
        self.reset_requested = False
        self.step_count = 0

    def play(self):
        self.running = True

    def stop_reset(self):
        self.running = False
        self.reset_requested = True
        self.step_count = 0


def create_control_window(control: ControlState):
    """Create a small Omniverse UI control window."""
    window = ui.Window("Fasten Test Controls", width=260, height=120)
    with window.frame:
        with ui.VStack(spacing=8):
            ui.Label("Bolt-Nut Fasten Test")
            with ui.HStack(spacing=8):
                ui.Button("Play", clicked_fn=control.play)
                ui.Button("Stop Reset", clicked_fn=control.stop_reset)
    return window


def _zero_wrench(bolt, nut, zero_forces, zero_torques):
    bolt.permanent_wrench_composer.set_forces_and_torques(forces=zero_forces, torques=zero_torques)
    nut.permanent_wrench_composer.set_forces_and_torques(forces=zero_forces, torques=zero_torques)


def _reset_objects(scene: InteractiveScene, bolt, nut, zero_forces, zero_torques):
    """Reset bolt/nut pose, velocity, and applied wrench to their configured defaults."""
    _zero_wrench(bolt, nut, zero_forces, zero_torques)
    for obj in (bolt, nut):
        root_state = obj.data.default_root_state.clone()
        root_state[:, :3] += scene.env_origins
        root_state[:, 7:] = 0.0
        obj.write_root_state_to_sim(root_state)
        obj.reset()
    scene.write_data_to_sim()


def run_simulator(sim: sim_utils.SimulationContext, scene: InteractiveScene, control: ControlState):
    """Keep the GUI responsive, run physics on Play, and reset on Stop Reset."""
    sim_dt = sim.get_physics_dt()
    bolt = scene["bolt"]
    nut = scene["nut"]

    zero_forces = torch.zeros((scene.num_envs, 1, 3), device=scene.device)
    zero_torques = torch.zeros((scene.num_envs, 1, 3), device=scene.device)

    while simulation_app.is_running():
        if control.reset_requested:
            _reset_objects(scene, bolt, nut, zero_forces, zero_torques)
            control.reset_requested = False

        if not control.running:
            _zero_wrench(bolt, nut, zero_forces, zero_torques)
            simulation_app.update()
            continue

        elapsed_time = control.step_count * sim_dt
        approach_force = 0.0 if elapsed_time >= 10.0 else args_cli.approach_force

        bolt_forces, nut_forces, bolt_torques, nut_torques = _make_wrench(
            bolt,
            nut,
            force_mag=approach_force,
            torque_mag=args_cli.spin_torque,
        )

        bolt.permanent_wrench_composer.set_forces_and_torques(
            forces=bolt_forces,
            torques=bolt_torques,
            is_global=True,
        )
        nut.permanent_wrench_composer.set_forces_and_torques(
            forces=nut_forces,
            torques=nut_torques,
            is_global=True,
        )

        scene.write_data_to_sim()
        sim.step()
        control.step_count += 1
        scene.update(sim_dt)


def main():
    """Main function."""
    sim_cfg = sim_utils.SimulationCfg(device=args_cli.device)
    sim = sim_utils.SimulationContext(sim_cfg)
    sim.set_camera_view([1.5, -2.0, 1.5], [0.0, 0.0, 1.0])

    scene_cfg = FastenTestSceneCfg(args_cli.num_envs, env_spacing=2.0)
    scene = InteractiveScene(scene_cfg)

    sim.reset()
    control = ControlState()
    control_window = create_control_window(control)
    print("[INFO]: Setup complete. Use the Fasten Test Controls window to Play or Stop Reset.")

    run_simulator(sim, scene, control)
    control_window.visible = False


if __name__ == "__main__":
    main()
    simulation_app.close()
