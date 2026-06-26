# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from .fasten_bolt_left_align_env_cfg import FastenBoltLeftAlignEnvCfg


@configclass
class FastenEnvCfg(FastenBoltLeftAlignEnvCfg):
    """Backward-compatible default task config. Defaults to left-hand bolt alignment."""

    pass
