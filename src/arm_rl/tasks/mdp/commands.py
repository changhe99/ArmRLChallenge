"""Custom command terms for arm tasks.

Adds a pose command whose target translates at a constant linear velocity
between resampling events, so the policy must track a moving target rather
than a sequence of static waypoints. Orientation is sampled at resample time
and held fixed until the next resample.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands.commands_cfg import UniformPoseCommandCfg
from isaaclab.envs.mdp.commands.pose_command import UniformPoseCommand
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


class UniformPoseWithVelocityCommand(UniformPoseCommand):
    """Pose command whose target translates at a constant linear velocity.

    On each resample, samples an initial pose (as :class:`UniformPoseCommand`)
    plus a per-env constant linear velocity in the robot's root frame. Between
    resamples, ``_update_command`` integrates the position component forward by
    ``velocity * env.step_dt`` each control step. Orientation is unchanged.
    """

    cfg: "UniformPoseWithVelocityCommandCfg"

    def __init__(self, cfg: "UniformPoseWithVelocityCommandCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        # Constant linear velocity in the robot root frame: (vx, vy, vz), m/s.
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        r = torch.empty(len(env_ids), device=self.device)
        self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.vel_x)
        self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.vel_y)
        self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.vel_z)

    def _update_command(self):
        self.pose_command_b[:, :3] += self.vel_command_b * self._env.step_dt


@configclass
class UniformPoseWithVelocityCommandCfg(UniformPoseCommandCfg):
    """Configuration for :class:`UniformPoseWithVelocityCommand`."""

    class_type: type = UniformPoseWithVelocityCommand

    @configclass
    class Ranges(UniformPoseCommandCfg.Ranges):
        """Adds per-axis constant linear-velocity ranges to the pose ranges."""

        vel_x: tuple[float, float] = MISSING
        """Range for the constant linear-x velocity of the target (m/s)."""

        vel_y: tuple[float, float] = MISSING
        """Range for the constant linear-y velocity of the target (m/s)."""

        vel_z: tuple[float, float] = MISSING
        """Range for the constant linear-z velocity of the target (m/s)."""

    ranges: Ranges = MISSING
