# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from . import observations as obs

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _finger_closed_score(env: ManagerBasedRLEnv, finger_cfg: SceneEntityCfg, open_threshold: float, closed_threshold: float) -> torch.Tensor:
    robot = env.scene[finger_cfg.name]
    movement = torch.mean(
        torch.abs(robot.data.joint_pos[:, finger_cfg.joint_ids] - robot.data.default_joint_pos[:, finger_cfg.joint_ids]),
        dim=-1,
    )
    return torch.clamp((movement - open_threshold) / max(closed_threshold - open_threshold, 1.0e-6), 0.0, 1.0)


def _finger_open_score(env: ManagerBasedRLEnv, finger_cfg: SceneEntityCfg, open_threshold: float) -> torch.Tensor:
    robot = env.scene[finger_cfg.name]
    movement = torch.mean(
        torch.abs(robot.data.joint_pos[:, finger_cfg.joint_ids] - robot.data.default_joint_pos[:, finger_cfg.joint_ids]),
        dim=-1,
    )
    return torch.clamp(1.0 - movement / max(open_threshold, 1.0e-6), 0.0, 1.0)


def left_align_success(env: ManagerBasedRLEnv, angle_threshold_deg: float = 10.0) -> torch.Tensor:
    head_dir_w = -obs.bolt_axis_w(env)
    signed_angle = torch.atan2(head_dir_w[:, 0], head_dir_w[:, 1])
    angle_threshold = torch.deg2rad(torch.tensor(angle_threshold_deg, device=head_dir_w.device, dtype=head_dir_w.dtype))
    return torch.abs(signed_angle) < angle_threshold


def left_hand_bolt_touch_success(
    env: ManagerBasedRLEnv,
    hand_cfg: SceneEntityCfg,
    touch_threshold: float = 0.045,
    hold_time_s: float = 0.3,
) -> torch.Tensor:
    dist = torch.linalg.norm(obs.left_hand_to_bolt_head_pos_w(env, hand_cfg), dim=-1)
    in_touch_range = dist < touch_threshold

    counter_name = "_left_hand_bolt_touch_hold_counter"
    if not hasattr(env, counter_name):
        setattr(env, counter_name, torch.zeros(env.num_envs, device=env.device, dtype=torch.long))

    hold_counter = getattr(env, counter_name)
    hold_counter[env.episode_length_buf <= 1] = 0
    hold_counter[:] = torch.where(in_touch_range, hold_counter + 1, torch.zeros_like(hold_counter))

    required_steps = max(int(torch.ceil(torch.tensor(hold_time_s / env.step_dt)).item()), 1)
    return hold_counter >= required_steps


def right_lift_success(
    env: ManagerBasedRLEnv,
    right_hand_cfg: SceneEntityCfg,
    right_finger_cfg: SceneEntityCfg,
    hand_threshold: float = 0.08,
    min_height: float = 1.08,
    open_threshold: float = 0.015,
    closed_threshold: float = 0.12,
) -> torch.Tensor:
    right_dist = torch.linalg.norm(obs.right_hand_to_bolt_thread_pos_w(env, right_hand_cfg), dim=-1)
    right_closed = _finger_closed_score(env, right_finger_cfg, open_threshold, closed_threshold)
    bolt_height = obs.bolt_lift_height_obs(env).squeeze(-1)
    return (right_dist < hand_threshold) & (right_closed > 0.7) & (bolt_height > min_height)


def handoff_success(
    env: ManagerBasedRLEnv,
    left_hand_cfg: SceneEntityCfg,
    right_finger_cfg: SceneEntityCfg,
    left_finger_cfg: SceneEntityCfg,
    hand_threshold: float = 0.07,
    open_threshold: float = 0.015,
    closed_threshold: float = 0.12,
) -> torch.Tensor:
    left_dist = torch.linalg.norm(obs.left_hand_to_bolt_head_pos_w(env, left_hand_cfg), dim=-1)
    left_closed = _finger_closed_score(env, left_finger_cfg, open_threshold, closed_threshold)
    right_open = _finger_open_score(env, right_finger_cfg, open_threshold)
    return (left_dist < hand_threshold) & (left_closed > 0.7) & (right_open > 0.7)


def reach_success(
    env: ManagerBasedRLEnv, right_hand_cfg: SceneEntityCfg, left_hand_cfg: SceneEntityCfg, threshold: float = 0.08
) -> torch.Tensor:
    right_dist = torch.linalg.norm(obs.right_hand_to_bolt_pos_w(env, right_hand_cfg), dim=-1)
    left_dist = torch.linalg.norm(obs.left_hand_to_nut_pos_w(env, left_hand_cfg), dim=-1)
    return (right_dist < threshold) & (left_dist < threshold)


def bolt_grasp_success(
    env: ManagerBasedRLEnv,
    right_hand_cfg: SceneEntityCfg,
    left_hand_cfg: SceneEntityCfg,
    threshold: float = 0.055,
    min_height: float = 1.08,
) -> torch.Tensor:
    right_dist = torch.linalg.norm(obs.right_hand_to_bolt_thread_pos_w(env, right_hand_cfg), dim=-1)
    left_dist = torch.linalg.norm(obs.left_hand_to_bolt_head_pos_w(env, left_hand_cfg), dim=-1)
    bolt_speed = torch.linalg.norm(obs.object_lin_ang_vel_w(env, "bolt")[:, :3], dim=-1)
    bolt_height = obs.bolt_lift_height_obs(env).squeeze(-1)
    return (right_dist < threshold) & (left_dist < threshold) & (bolt_height > min_height) & (bolt_speed < 0.35)


def nut_grasp_success(env: ManagerBasedRLEnv, right_hand_cfg: SceneEntityCfg, threshold: float = 0.055) -> torch.Tensor:
    right_dist = torch.linalg.norm(obs.right_hand_to_nut_pos_w(env, right_hand_cfg), dim=-1)
    nut_speed = torch.linalg.norm(obs.object_lin_ang_vel_w(env, "nut")[:, :3], dim=-1)
    return (right_dist < threshold) & (nut_speed < 0.25)


def grasp_success(
    env: ManagerBasedRLEnv, right_hand_cfg: SceneEntityCfg, left_hand_cfg: SceneEntityCfg, threshold: float = 0.055
) -> torch.Tensor:
    return bolt_grasp_success(env, right_hand_cfg, left_hand_cfg, threshold=threshold, min_height=1.0)


def align_approach_success(
    env: ManagerBasedRLEnv, alignment_threshold: float = 0.96, distance_threshold: float = 0.08, lateral_threshold: float = 0.025
) -> torch.Tensor:
    alignment = obs.bolt_nut_axis_alignment_obs(env).squeeze(-1)
    distance = torch.linalg.norm(obs.bolt_to_nut_pos_w(env), dim=-1)
    lateral = torch.linalg.norm(obs.bolt_nut_lateral_error_obs(env), dim=-1)
    return (alignment > alignment_threshold) & (distance < distance_threshold) & (lateral < lateral_threshold)


def hole_contact_success(
    env: ManagerBasedRLEnv, alignment_threshold: float = 0.96, tip_distance_threshold: float = 0.025, lateral_threshold: float = 0.018
) -> torch.Tensor:
    alignment = obs.bolt_nut_axis_alignment_obs(env).squeeze(-1)
    tip_distance = torch.linalg.norm(obs.bolt_tip_to_nut_hole_pos_w(env), dim=-1)
    lateral = torch.linalg.norm(obs.bolt_nut_lateral_error_obs(env), dim=-1)
    return (alignment > alignment_threshold) & (tip_distance < tip_distance_threshold) & (lateral < lateral_threshold)


def fasten_success(env: ManagerBasedRLEnv, target_depth: float = 0.035, alignment_threshold: float = 0.97) -> torch.Tensor:
    progress = -obs.bolt_nut_axial_progress_obs(env).squeeze(-1)
    alignment = obs.bolt_nut_axis_alignment_obs(env).squeeze(-1)
    lateral = torch.linalg.norm(obs.bolt_nut_lateral_error_obs(env), dim=-1)
    return (progress > target_depth) & (alignment > alignment_threshold) & (lateral < 0.015)


def object_dropped(env: ManagerBasedRLEnv, min_height: float = 0.45) -> torch.Tensor:
    bolt_z = env.scene["bolt"].data.root_pos_w[:, 2]
    nut_z = env.scene["nut"].data.root_pos_w[:, 2]
    return (bolt_z < min_height) | (nut_z < min_height)
