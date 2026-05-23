"""Reward terms for end-effector pose tracking.

Adapted from ``isaaclab_tasks.manager_based.manipulation.reach.mdp.rewards``
(BSD-3-Clause, The Isaac Lab Project Developers). Vendored into the repo so
we can iterate on reward shaping without forking IsaacLab.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_error_magnitude, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def position_command_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """L2 distance between the commanded and current end-effector position.

    The command is interpreted in the robot's root frame and transformed to
    world before differencing with the body's world-frame position. Returned
    as a per-env positive scalar — pair with a negative weight to penalise.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, des_pos_b)
    curr_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids[0]]  # type: ignore[index]
    return torch.norm(curr_pos_w - des_pos_w, dim=1)


def position_command_error_tanh(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Dense positive shaping reward for being close to the commanded position.

    Computes ``1 - tanh(d / std)`` where ``d`` is the world-frame EE-to-target
    distance. ``std`` controls how sharply the reward falls off — smaller std
    means a tighter target. Pair with a positive weight.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(asset.data.root_pos_w, asset.data.root_quat_w, des_pos_b)
    curr_pos_w = asset.data.body_pos_w[:, asset_cfg.body_ids[0]]  # type: ignore[index]
    distance = torch.norm(curr_pos_w - des_pos_w, dim=1)
    return 1 - torch.tanh(distance / std)


def orientation_command_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Shortest-path angular distance between commanded and current EE orientation.

    The command quaternion is in the robot's root frame; we rotate it into
    world before comparing with the body's world orientation. Returned as a
    per-env positive scalar (radians) — pair with a negative weight.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_quat_b = command[:, 3:7]
    des_quat_w = quat_mul(asset.data.root_quat_w, des_quat_b)
    curr_quat_w = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]  # type: ignore[index]
    return quat_error_magnitude(curr_quat_w, des_quat_w)
