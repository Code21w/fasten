# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg

from . import observations as obs

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _distance_reward(vec: torch.Tensor, std: float) -> torch.Tensor:
    dist = torch.linalg.norm(vec, dim=-1)
    return torch.exp(-dist / std)


def _joint_delta_mean(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    joint_pos = robot.data.joint_pos[:, asset_cfg.joint_ids]
    default_joint_pos = robot.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.mean(torch.abs(joint_pos - default_joint_pos), dim=-1)


def _finger_closed_score(env: ManagerBasedRLEnv, finger_cfg: SceneEntityCfg, open_threshold: float, closed_threshold: float) -> torch.Tensor:
    movement = _joint_delta_mean(env, finger_cfg)
    denom = max(closed_threshold - open_threshold, 1.0e-6)
    return torch.clamp((movement - open_threshold) / denom, min=0.0, max=1.0)


def _finger_open_score(env: ManagerBasedRLEnv, finger_cfg: SceneEntityCfg, open_threshold: float) -> torch.Tensor:
    movement = _joint_delta_mean(env, finger_cfg)
    return torch.clamp(1.0 - movement / max(open_threshold, 1.0e-6), min=0.0, max=1.0)


def right_hand_to_bolt_reward(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, std: float = 0.25) -> torch.Tensor:
    return _distance_reward(obs.right_hand_to_bolt_pos_w(env, hand_cfg), std)


def left_hand_to_nut_reward(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, std: float = 0.25) -> torch.Tensor:
    return _distance_reward(obs.left_hand_to_nut_pos_w(env, hand_cfg), std)


def right_hand_to_bolt_thread_reward(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, std: float = 0.12) -> torch.Tensor:
    return _distance_reward(obs.right_hand_to_bolt_thread_pos_w(env, hand_cfg), std)


def right_hand_bolt_approach_reward(
    env: ManagerBasedRLEnv,
    hand_cfg: SceneEntityCfg,
    close_distance: float = 0.08,
    neutral_distance: float = 0.22,
) -> torch.Tensor:
    dist = torch.linalg.norm(obs.right_hand_to_bolt_thread_pos_w(env, hand_cfg), dim=-1)
    score = (neutral_distance - dist) / max(neutral_distance - close_distance, 1.0e-6)
    return torch.clamp(score, min=-1.0, max=1.0)


def hand_to_bolt_approach_score(
    env: ManagerBasedRLEnv,
    hand_cfg: SceneEntityCfg,
    close_distance: float = 0.08,
    neutral_distance: float = 0.22,
) -> torch.Tensor:
    dist = torch.linalg.norm(obs.hand_to_object_pos_w(env, hand_cfg, "bolt"), dim=-1)
    score = (neutral_distance - dist) / max(neutral_distance - close_distance, 1.0e-6)
    return torch.clamp(score, min=-1.0, max=1.0)


def left_hand_bolt_approach_reward(
    env: ManagerBasedRLEnv,
    hand_cfg: SceneEntityCfg,
    close_distance: float = 0.08,
    neutral_distance: float = 0.22,
) -> torch.Tensor:
    dist = torch.linalg.norm(obs.left_hand_to_bolt_head_pos_w(env, hand_cfg), dim=-1)
    score = (neutral_distance - dist) / max(neutral_distance - close_distance, 1.0e-6)
    return torch.clamp(score, min=-1.0, max=1.0)


def right_hand_bolt_avoid_reward(
    env: ManagerBasedRLEnv,
    hand_cfg: SceneEntityCfg,
    close_distance: float = 0.08,
    neutral_distance: float = 0.22,
) -> torch.Tensor:
    return -hand_to_bolt_approach_score(env, hand_cfg, close_distance, neutral_distance)


def right_hand_bolt_range_penalty(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, range_threshold: float = 0.18) -> torch.Tensor:
    dist = torch.linalg.norm(obs.hand_to_object_pos_w(env, hand_cfg, "bolt"), dim=-1)
    return (dist < range_threshold).to(torch.float32)


def left_hand_bolt_touch_reward(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, touch_threshold: float = 0.045) -> torch.Tensor:
    dist = torch.linalg.norm(obs.left_hand_to_bolt_head_pos_w(env, hand_cfg), dim=-1)
    return (dist < touch_threshold).to(torch.float32)


def left_hand_bolt_touch_hold_success_reward(
    env: ManagerBasedRLEnv,
    hand_cfg: SceneEntityCfg,
    touch_threshold: float = 0.045,
    hold_time_s: float = 1.0,
) -> torch.Tensor:
    counter_name = "_left_hand_bolt_touch_hold_counter"
    if not hasattr(env, counter_name):
        return torch.zeros(env.num_envs, device=env.device)

    hold_counter = getattr(env, counter_name)
    required_steps = max(int(torch.ceil(torch.tensor(hold_time_s / env.step_dt)).item()), 1)
    return (hold_counter >= required_steps).to(torch.float32)


def left_hand_bolt_touch_low_motion_bonus(
    env: ManagerBasedRLEnv,
    hand_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    touch_threshold: float = 0.045,
    max_joint_delta: float = 0.35,
) -> torch.Tensor:
    touched = left_hand_bolt_touch_reward(env, hand_cfg, touch_threshold)
    joint_delta = _joint_delta_mean(env, asset_cfg)
    low_motion_score = torch.clamp(1.0 - joint_delta / max(max_joint_delta, 1.0e-6), min=0.0, max=1.0)
    return touched * low_motion_score


def left_hand_to_bolt_head_reward(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, std: float = 0.12) -> torch.Tensor:
    return _distance_reward(obs.left_hand_to_bolt_head_pos_w(env, hand_cfg), std)


def right_hand_to_nut_reward(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, std: float = 0.12) -> torch.Tensor:
    return _distance_reward(obs.right_hand_to_nut_pos_w(env, hand_cfg), std)


def bolt_tip_to_nut_hole_reward(env: ManagerBasedRLEnv, std: float = 0.08) -> torch.Tensor:
    return _distance_reward(obs.bolt_tip_to_nut_hole_pos_w(env), std)


def bolt_head_faces_positive_y_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    head_dir_w = -obs.bolt_axis_w(env)
    target = torch.tensor((0.0, 1.0, 0.0), device=head_dir_w.device, dtype=head_dir_w.dtype).repeat(head_dir_w.shape[0], 1)
    dot = torch.sum(head_dir_w * target, dim=-1)
    return dot + 0.5 * torch.sign(dot) * torch.square(torch.abs(dot))


def bolt_head_faces_negative_y_reward(env: ManagerBasedRLEnv) -> torch.Tensor:
    return bolt_head_faces_positive_y_reward(env)


def objects_below_height_penalty(env: ManagerBasedRLEnv, min_height: float = 0.45) -> torch.Tensor:
    bolt_below = env.scene["bolt"].data.root_pos_w[:, 2] < min_height
    nut_below = env.scene["nut"].data.root_pos_w[:, 2] < min_height
    return bolt_below.to(torch.float32) + nut_below.to(torch.float32)


def left_align_success_reward(env: ManagerBasedRLEnv, angle_threshold_deg: float = 10.0) -> torch.Tensor:
    head_dir_w = -obs.bolt_axis_w(env)
    signed_angle = torch.atan2(head_dir_w[:, 0], head_dir_w[:, 1])
    angle_threshold = torch.deg2rad(torch.tensor(angle_threshold_deg, device=head_dir_w.device, dtype=head_dir_w.dtype))
    return (torch.abs(signed_angle) < angle_threshold).to(torch.float32)


def object_dropped_reward(env: ManagerBasedRLEnv, min_height: float = 0.45) -> torch.Tensor:
    bolt_z = env.scene["bolt"].data.root_pos_w[:, 2]
    nut_z = env.scene["nut"].data.root_pos_w[:, 2]
    return ((bolt_z < min_height) | (nut_z < min_height)).to(torch.float32)


def bolt_motion_smoothness_penalty(
    env: ManagerBasedRLEnv,
    lin_vel_threshold: float = 0.25,
    ang_vel_threshold: float = 2.0,
) -> torch.Tensor:
    bolt_vel = obs.object_lin_ang_vel_w(env, "bolt")
    lin_speed = torch.linalg.norm(bolt_vel[:, 0:3], dim=-1)
    ang_speed = torch.linalg.norm(bolt_vel[:, 3:6], dim=-1)
    lin_excess = torch.clamp(lin_speed - lin_vel_threshold, min=0.0)
    ang_excess = torch.clamp(ang_speed - ang_vel_threshold, min=0.0)
    return torch.square(lin_excess) + torch.square(ang_excess)


def hand_near_bolt_motion_reward(
    env: ManagerBasedRLEnv,
    hand_cfg: SceneEntityCfg,
    near_distance: float = 0.08,
    lin_vel_scale: float = 0.15,
    ang_vel_scale: float = 1.0,
) -> torch.Tensor:
    hand_dist = torch.linalg.norm(obs.hand_to_object_pos_w(env, hand_cfg, "bolt"), dim=-1)
    near_score = torch.clamp(1.0 - hand_dist / max(near_distance, 1.0e-6), min=0.0, max=1.0)
    bolt_vel = obs.object_lin_ang_vel_w(env, "bolt")
    lin_score = torch.clamp(torch.linalg.norm(bolt_vel[:, 0:3], dim=-1) / max(lin_vel_scale, 1.0e-6), 0.0, 1.0)
    ang_score = torch.clamp(torch.linalg.norm(bolt_vel[:, 3:6], dim=-1) / max(ang_vel_scale, 1.0e-6), 0.0, 1.0)
    return near_score * torch.maximum(lin_score, ang_score)


def nut_motion_penalty(
    env: ManagerBasedRLEnv,
    lin_vel_threshold: float = 0.03,
    ang_vel_threshold: float = 0.25,
) -> torch.Tensor:
    nut_vel = obs.object_lin_ang_vel_w(env, "nut")
    lin_speed = torch.linalg.norm(nut_vel[:, 0:3], dim=-1)
    ang_speed = torch.linalg.norm(nut_vel[:, 3:6], dim=-1)
    lin_excess = torch.clamp(lin_speed - lin_vel_threshold, min=0.0)
    ang_excess = torch.clamp(ang_speed - ang_vel_threshold, min=0.0)
    return torch.square(lin_excess) + torch.square(ang_excess)


def bolt_xy_workspace_penalty(env: ManagerBasedRLEnv, radius: float = 0.15) -> torch.Tensor:
    bolt = env.scene["bolt"]
    env_ids = torch.arange(bolt.num_instances, device=bolt.device)
    default_xy = bolt.data.default_root_state[:, 0:2] + env.scene.env_origins[env_ids, 0:2]
    current_xy = bolt.data.root_pos_w[:, 0:2]
    distance = torch.linalg.norm(current_xy - default_xy, dim=-1)
    excess = torch.clamp(distance - radius, min=0.0)
    return torch.square(excess)


def finger_movement_before_hands_reach_penalty(
    env: ManagerBasedRLEnv,
    right_hand_cfg: SceneEntityCfg,
    left_hand_cfg: SceneEntityCfg,
    right_finger_cfg: SceneEntityCfg,
    left_finger_cfg: SceneEntityCfg,
    reach_threshold: float = 0.18,
) -> torch.Tensor:
    right_dist = torch.linalg.norm(obs.right_hand_to_bolt_pos_w(env, right_hand_cfg), dim=-1)
    left_dist = torch.linalg.norm(obs.hand_to_object_pos_w(env, left_hand_cfg, "bolt"), dim=-1)
    hands_not_ready = (right_dist > reach_threshold) | (left_dist > reach_threshold)
    finger_movement = _joint_delta_mean(env, right_finger_cfg) + _joint_delta_mean(env, left_finger_cfg)
    return hands_not_ready.to(torch.float32) * finger_movement


def left_closer_than_right_to_bolt_penalty(
    env: ManagerBasedRLEnv, right_hand_cfg: SceneEntityCfg, left_hand_cfg: SceneEntityCfg, margin: float = 0.02
) -> torch.Tensor:
    right_dist = torch.linalg.norm(obs.right_hand_to_bolt_pos_w(env, right_hand_cfg), dim=-1)
    left_dist = torch.linalg.norm(obs.hand_to_object_pos_w(env, left_hand_cfg, "bolt"), dim=-1)
    return (left_dist + margin < right_dist).to(torch.float32)


def right_fingers_close_near_bolt_reward(
    env: ManagerBasedRLEnv,
    right_hand_cfg: SceneEntityCfg,
    right_finger_cfg: SceneEntityCfg,
    near_threshold: float = 0.10,
    open_threshold: float = 0.015,
    closed_threshold: float = 0.12,
) -> torch.Tensor:
    right_dist = torch.linalg.norm(obs.right_hand_to_bolt_thread_pos_w(env, right_hand_cfg), dim=-1)
    near = (right_dist < near_threshold).to(torch.float32)
    closed = _finger_closed_score(env, right_finger_cfg, open_threshold, closed_threshold)
    return near * closed


def right_hand_near_bolt_head_penalty(
    env: ManagerBasedRLEnv, right_hand_cfg: SceneEntityCfg, head_threshold: float = 0.08
) -> torch.Tensor:
    head_dist = torch.linalg.norm(obs.hand_to_point_pos_w(env, right_hand_cfg, obs.bolt_head_point_w(env)), dim=-1)
    return (head_dist < head_threshold).to(torch.float32)


def bolt_lift_reward(env: ManagerBasedRLEnv, target_height: float = 1.12) -> torch.Tensor:
    height = obs.bolt_lift_height_obs(env).squeeze(-1)
    return torch.clamp((height - 1.0) / max(target_height - 1.0, 1.0e-6), min=0.0, max=1.0)


def right_grasp_lift_reward(
    env: ManagerBasedRLEnv,
    right_hand_cfg: SceneEntityCfg,
    right_finger_cfg: SceneEntityCfg,
    target_height: float = 1.12,
    near_threshold: float = 0.10,
    open_threshold: float = 0.015,
    closed_threshold: float = 0.12,
) -> torch.Tensor:
    near_closed = right_fingers_close_near_bolt_reward(
        env, right_hand_cfg, right_finger_cfg, near_threshold, open_threshold, closed_threshold
    )
    return near_closed * bolt_lift_reward(env, target_height)


def drop_after_right_lift_penalty(
    env: ManagerBasedRLEnv,
    right_hand_cfg: SceneEntityCfg,
    right_finger_cfg: SceneEntityCfg,
    drop_height: float = 0.75,
    near_threshold: float = 0.12,
    open_threshold: float = 0.015,
    closed_threshold: float = 0.12,
) -> torch.Tensor:
    near_closed = right_fingers_close_near_bolt_reward(
        env, right_hand_cfg, right_finger_cfg, near_threshold, open_threshold, closed_threshold
    )
    dropped = (env.scene["bolt"].data.root_pos_w[:, 2] < drop_height).to(torch.float32)
    return near_closed * dropped


def left_grasps_head_after_right_lift_reward(
    env: ManagerBasedRLEnv,
    right_hand_cfg: SceneEntityCfg,
    left_hand_cfg: SceneEntityCfg,
    right_finger_cfg: SceneEntityCfg,
    left_finger_cfg: SceneEntityCfg,
    lifted_height: float = 1.08,
    right_near_threshold: float = 0.12,
    left_near_threshold: float = 0.08,
    open_threshold: float = 0.015,
    closed_threshold: float = 0.12,
) -> torch.Tensor:
    right_dist = torch.linalg.norm(obs.right_hand_to_bolt_thread_pos_w(env, right_hand_cfg), dim=-1)
    left_dist = torch.linalg.norm(obs.left_hand_to_bolt_head_pos_w(env, left_hand_cfg), dim=-1)
    lifted = (env.scene["bolt"].data.root_pos_w[:, 2] > lifted_height).to(torch.float32)
    right_closed = _finger_closed_score(env, right_finger_cfg, open_threshold, closed_threshold)
    left_closed = _finger_closed_score(env, left_finger_cfg, open_threshold, closed_threshold)
    right_holding = (right_dist < right_near_threshold).to(torch.float32) * right_closed * lifted
    left_grasp = (left_dist < left_near_threshold).to(torch.float32) * left_closed
    return right_holding * left_grasp


def right_fingers_open_after_left_grasp_reward(
    env: ManagerBasedRLEnv,
    left_hand_cfg: SceneEntityCfg,
    right_finger_cfg: SceneEntityCfg,
    left_finger_cfg: SceneEntityCfg,
    left_near_threshold: float = 0.08,
    open_threshold: float = 0.015,
    closed_threshold: float = 0.12,
) -> torch.Tensor:
    left_dist = torch.linalg.norm(obs.left_hand_to_bolt_head_pos_w(env, left_hand_cfg), dim=-1)
    left_closed = _finger_closed_score(env, left_finger_cfg, open_threshold, closed_threshold)
    right_open = _finger_open_score(env, right_finger_cfg, open_threshold)
    left_holding = (left_dist < left_near_threshold).to(torch.float32) * left_closed
    return left_holding * right_open


def bolt_two_hand_stability_reward(
    env: ManagerBasedRLEnv, right_hand_cfg: SceneEntityCfg, left_hand_cfg: SceneEntityCfg, std: float = 0.12
) -> torch.Tensor:
    right_score = right_hand_to_bolt_thread_reward(env, right_hand_cfg, std)
    left_score = left_hand_to_bolt_head_reward(env, left_hand_cfg, std)
    return 0.5 * (right_score + left_score)


def grasp_proximity_reward(
    env: ManagerBasedRLEnv, right_hand_cfg: SceneEntityCfg, left_hand_cfg: SceneEntityCfg, std: float = 0.12
) -> torch.Tensor:
    return bolt_two_hand_stability_reward(env, right_hand_cfg, left_hand_cfg, std)


def object_velocity_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    bolt_vel = obs.object_lin_ang_vel_w(env, "bolt")
    nut_vel = obs.object_lin_ang_vel_w(env, "nut")
    return torch.sum(torch.square(bolt_vel), dim=-1) + torch.sum(torch.square(nut_vel), dim=-1)


def bolt_nut_distance_reward(env: ManagerBasedRLEnv, std: float = 0.25) -> torch.Tensor:
    return _distance_reward(obs.bolt_to_nut_pos_w(env), std)


def bolt_nut_axis_alignment(env: ManagerBasedRLEnv) -> torch.Tensor:
    alignment = obs.bolt_nut_axis_alignment_obs(env).squeeze(-1)
    return torch.clamp(alignment, min=0.0, max=1.0)


def bolt_nut_lateral_error_penalty(env: ManagerBasedRLEnv) -> torch.Tensor:
    lateral = obs.bolt_nut_lateral_error_obs(env)
    return torch.linalg.norm(lateral, dim=-1)


def fasten_progress_reward(env: ManagerBasedRLEnv, target_depth: float = 0.035) -> torch.Tensor:
    progress = -obs.bolt_nut_axial_progress_obs(env).squeeze(-1)
    return torch.clamp(progress / max(target_depth, 1.0e-6), min=0.0, max=1.0)


def joint_velocity_penalty(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(robot.data.joint_vel[:, asset_cfg.joint_ids]), dim=-1)

def action_acceleration_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    if not hasattr(env, "previous_previous_action"):
        env.previous_previous_action = torch.zeros_like(env.action_manager.action)

    reset_mask = env.episode_length_buf <= 1
    env.previous_previous_action[reset_mask] = env.action_manager.prev_action[reset_mask]

    action_acceleration = torch.sum(
        torch.square(
            env.action_manager.action
            - 2.0 * env.action_manager.prev_action
            + env.previous_previous_action
        ),
        dim=1,
    )

    env.previous_previous_action[:] = env.action_manager.prev_action
    return action_acceleration

