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


def right_hand_to_bolt_reward(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, std: float = 0.25) -> torch.Tensor:
    return _distance_reward(obs.right_hand_to_bolt_pos_w(env, hand_cfg), std)


def left_hand_to_nut_reward(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, std: float = 0.25) -> torch.Tensor:
    return _distance_reward(obs.left_hand_to_nut_pos_w(env, hand_cfg), std)


def grasp_proximity_reward(
    env: ManagerBasedRLEnv, right_hand_cfg: SceneEntityCfg, left_hand_cfg: SceneEntityCfg, std: float = 0.12
) -> torch.Tensor:
    right_score = right_hand_to_bolt_reward(env, right_hand_cfg, std)
    left_score = left_hand_to_nut_reward(env, left_hand_cfg, std)
    return 0.5 * (right_score + left_score)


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


def joint_velocity_penalty(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(robot.data.joint_vel[:, asset_cfg.joint_ids]), dim=-1)
