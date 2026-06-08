# Copyright (c) 2022-2026, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from isaaclab.utils import configclass

from .fasten_reach_env_cfg import FastenReachEnvCfg


@configclass
class FastenEnvCfg(FastenReachEnvCfg):
    """Backward-compatible default task config. Defaults to the reach stage."""

    pass
