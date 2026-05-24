"""Observation terms for arm pose-tracking tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def target_velocity(env: "ManagerBasedRLEnv", command_name: str) -> torch.Tensor:
    """Per-env instantaneous target velocity in the robot root frame.

    For :class:`arm_rl.tasks.mdp.TrajectoryPoseCommand` this is the analytic
    derivative of the trajectory wrt time; for
    :class:`arm_rl.tasks.mdp.UniformPoseWithVelocityCommand` this is the
    constant sampled velocity. Exposing it removes the need for the policy to
    infer drift from finite differences of the (noised) pose command.
    """
    cmd_term = env.command_manager.get_term(command_name)
    # Prefer the instantaneous trajectory velocity if available
    # (TrajectoryPoseCommand); fall back to the constant linear velocity
    # (UniformPoseWithVelocityCommand).
    if hasattr(cmd_term, "cur_vel_b"):
        return cmd_term.cur_vel_b
    return cmd_term.vel_command_b
