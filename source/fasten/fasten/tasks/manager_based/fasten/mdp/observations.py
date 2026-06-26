# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import math as math_utils

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


FASTEN_AXIS_B = torch.tensor((0.0, 0.0, 1.0))
BOLT_THREAD_OFFSET_B = torch.tensor((0.0, 0.0, 0.055))
BOLT_HEAD_OFFSET_B = torch.tensor((0.0, 0.0, -0.055))
BOLT_TIP_OFFSET_B = torch.tensor((0.0, 0.0, 0.08))
NUT_HOLE_OFFSET_B = torch.tensor((0.0, 0.0, 0.0))


def _rigid(env: ManagerBasedRLEnv, name: str) -> RigidObject:
    return env.scene[name]


def _robot(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> Articulation:
    return env.scene[asset_cfg.name]


def _single_body_pos_w(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    robot = _robot(env, asset_cfg)
    body_id = asset_cfg.body_ids[0] if isinstance(asset_cfg.body_ids, list) else asset_cfg.body_ids
    return robot.data.body_pos_w[:, body_id]


def object_pose_w(env: ManagerBasedRLEnv, object_name: str) -> torch.Tensor:
    """Return rigid object root pose as position + quaternion in world frame."""
    return _rigid(env, object_name).data.root_state_w[:, :7]


def object_lin_ang_vel_w(env: ManagerBasedRLEnv, object_name: str) -> torch.Tensor:
    """Return rigid object linear and angular velocity in world frame."""
    return _rigid(env, object_name).data.root_state_w[:, 7:]


def bolt_pose_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return object_pose_w(env, "bolt")


def nut_pose_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return object_pose_w(env, "nut")


def bolt_to_nut_pos_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    bolt = _rigid(env, "bolt")
    nut = _rigid(env, "nut")
    return nut.data.root_pos_w - bolt.data.root_pos_w


def object_local_point_w(env: ManagerBasedRLEnv, object_name: str, offset_b: torch.Tensor) -> torch.Tensor:
    obj = _rigid(env, object_name)
    offset = offset_b.to(device=obj.device, dtype=torch.float32).repeat(obj.num_instances, 1)
    return obj.data.root_pos_w + math_utils.quat_apply(obj.data.root_quat_w, offset)


def bolt_thread_point_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return object_local_point_w(env, "bolt", BOLT_THREAD_OFFSET_B)


def bolt_head_point_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return object_local_point_w(env, "bolt", BOLT_HEAD_OFFSET_B)


def bolt_tip_point_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return object_local_point_w(env, "bolt", BOLT_TIP_OFFSET_B)


def nut_hole_point_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return object_local_point_w(env, "nut", NUT_HOLE_OFFSET_B)


def hand_to_object_pos_w(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, object_name: str) -> torch.Tensor:
    hand_pos_w = _single_body_pos_w(env, hand_cfg)
    object_pos_w = _rigid(env, object_name).data.root_pos_w
    return object_pos_w - hand_pos_w


def hand_to_point_pos_w(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg, point_w: torch.Tensor) -> torch.Tensor:
    hand_pos_w = _single_body_pos_w(env, hand_cfg)
    return point_w - hand_pos_w


def right_hand_to_bolt_pos_w(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg) -> torch.Tensor:
    return hand_to_object_pos_w(env, hand_cfg, "bolt")


def left_hand_to_nut_pos_w(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg) -> torch.Tensor:
    return hand_to_object_pos_w(env, hand_cfg, "nut")


def right_hand_to_nut_pos_w(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg) -> torch.Tensor:
    return hand_to_object_pos_w(env, hand_cfg, "nut")


def right_hand_to_bolt_thread_pos_w(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg) -> torch.Tensor:
    return hand_to_point_pos_w(env, hand_cfg, bolt_thread_point_w(env))


def left_hand_to_bolt_head_pos_w(env: ManagerBasedRLEnv, hand_cfg: SceneEntityCfg) -> torch.Tensor:
    return hand_to_point_pos_w(env, hand_cfg, bolt_head_point_w(env))


def bolt_tip_to_nut_hole_pos_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return nut_hole_point_w(env) - bolt_tip_point_w(env)


def bolt_lift_height_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    return _rigid(env, "bolt").data.root_pos_w[:, 2:3]


def object_axis_w(env: ManagerBasedRLEnv, object_name: str) -> torch.Tensor:
    obj = _rigid(env, object_name)
    axis_b = FASTEN_AXIS_B.to(device=obj.device, dtype=torch.float32).repeat(obj.num_instances, 1)
    return math_utils.quat_apply(obj.data.root_quat_w, axis_b)


def bolt_axis_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return object_axis_w(env, "bolt")


def nut_axis_w(env: ManagerBasedRLEnv) -> torch.Tensor:
    return object_axis_w(env, "nut")


def bolt_nut_axis_alignment_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    bolt_axis = bolt_axis_w(env)
    nut_axis = nut_axis_w(env)
    return torch.sum(bolt_axis * nut_axis, dim=-1, keepdim=True)


def bolt_nut_lateral_error_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    rel_pos = bolt_to_nut_pos_w(env)
    axis = bolt_axis_w(env)
    axial = torch.sum(rel_pos * axis, dim=-1, keepdim=True) * axis
    lateral = rel_pos - axial
    return lateral


def bolt_nut_axial_progress_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    rel_pos = bolt_to_nut_pos_w(env)
    axis = bolt_axis_w(env)
    return torch.sum(rel_pos * axis, dim=-1, keepdim=True)
