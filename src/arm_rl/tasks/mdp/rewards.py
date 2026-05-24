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


def _settling_mask(
    env: ManagerBasedRLEnv,
    command_name: str,
    settle_window: float,
) -> torch.Tensor:
    """Per-env float mask, 1.0 in the final ``settle_window`` s before resample.

    Reads ``time_left`` (the per-env timer maintained by ``CommandTerm`` —
    decreases each control step, refilled on resample) and returns
    ``(time_left <= settle_window).float()``. Used by the settling reward
    variants below to zero out their per-step error outside the window.
    """
    cmd_term = env.command_manager.get_term(command_name)
    return (cmd_term.time_left <= settle_window).float()


def position_command_error_settling(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    settle_window: float = 2.0,
) -> torch.Tensor:
    """:func:`position_command_error`, gated to the final ``settle_window`` s.

    The L2 EE-target distance is multiplied by a per-env 0/1 mask that turns
    on only when ``time_left <= settle_window``. Pair with a negative weight.
    Use when you want the policy graded on where the EE *ends up* at the end
    of each command interval rather than the integral of its tracking error.
    """
    base = position_command_error(env, command_name, asset_cfg)
    return base * _settling_mask(env, command_name, settle_window)


def position_command_error_tanh_settling(
    env: ManagerBasedRLEnv,
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    settle_window: float = 2.0,
) -> torch.Tensor:
    """:func:`position_command_error_tanh`, gated to the final ``settle_window`` s."""
    base = position_command_error_tanh(env, std, command_name, asset_cfg)
    return base * _settling_mask(env, command_name, settle_window)


def orientation_command_error_settling(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    settle_window: float = 2.0,
) -> torch.Tensor:
    """:func:`orientation_command_error`, gated to the final ``settle_window`` s."""
    base = orientation_command_error(env, command_name, asset_cfg)
    return base * _settling_mask(env, command_name, settle_window)
