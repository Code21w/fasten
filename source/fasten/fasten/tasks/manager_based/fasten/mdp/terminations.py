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


def reach_success(
    env: ManagerBasedRLEnv, right_hand_cfg: SceneEntityCfg, left_hand_cfg: SceneEntityCfg, threshold: float = 0.08
) -> torch.Tensor:
    right_dist = torch.linalg.norm(obs.right_hand_to_bolt_pos_w(env, right_hand_cfg), dim=-1)
    left_dist = torch.linalg.norm(obs.left_hand_to_nut_pos_w(env, left_hand_cfg), dim=-1)
    return (right_dist < threshold) & (left_dist < threshold)


def grasp_success(
    env: ManagerBasedRLEnv, right_hand_cfg: SceneEntityCfg, left_hand_cfg: SceneEntityCfg, threshold: float = 0.055
) -> torch.Tensor:
    right_dist = torch.linalg.norm(obs.right_hand_to_bolt_pos_w(env, right_hand_cfg), dim=-1)
    left_dist = torch.linalg.norm(obs.left_hand_to_nut_pos_w(env, left_hand_cfg), dim=-1)
    bolt_speed = torch.linalg.norm(obs.object_lin_ang_vel_w(env, "bolt")[:, :3], dim=-1)
    nut_speed = torch.linalg.norm(obs.object_lin_ang_vel_w(env, "nut")[:, :3], dim=-1)
    return (right_dist < threshold) & (left_dist < threshold) & (bolt_speed < 0.25) & (nut_speed < 0.25)


def align_approach_success(
    env: ManagerBasedRLEnv, alignment_threshold: float = 0.96, distance_threshold: float = 0.08, lateral_threshold: float = 0.025
) -> torch.Tensor:
    alignment = obs.bolt_nut_axis_alignment_obs(env).squeeze(-1)
    distance = torch.linalg.norm(obs.bolt_to_nut_pos_w(env), dim=-1)
    lateral = torch.linalg.norm(obs.bolt_nut_lateral_error_obs(env), dim=-1)
    return (alignment > alignment_threshold) & (distance < distance_threshold) & (lateral < lateral_threshold)


def object_dropped(env: ManagerBasedRLEnv, min_height: float = 0.45) -> torch.Tensor:
    bolt_z = env.scene["bolt"].data.root_pos_w[:, 2]
    nut_z = env.scene["nut"].data.root_pos_w[:, 2]
    return (bolt_z < min_height) | (nut_z < min_height)
