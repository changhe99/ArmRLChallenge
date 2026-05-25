"""Custom command terms for arm tasks.

Three pose-command variants are provided here:

* :class:`UniformPoseWithVelocityCommand` — sampled pose plus a constant linear
  velocity that drifts the target between resamples (used by the master
  baseline / 4-stage curriculum).
* :class:`TrajectoryPoseCommand` — superset of the above that adds *circular*
  and *figure-8* trajectories. On each resample we sample a mode (linear,
  circle, or figure-8) plus its parameters (amplitude, angular frequency,
  phase, axis-aligned plane); the position is then evaluated analytically
  each control step from the local time elapsed since the last resample.
* :class:`KeypointPoseCommand` — same sampling as
  :class:`~isaaclab.envs.mdp.UniformPoseCommand` but exposes the target pose
  as three vertices of a body-aligned cube (formulation from
  https://arxiv.org/pdf/2409.16048). The geometry math lives in
  :mod:`arm_rl.keypoint` so it can be tested without ``SimulationApp``.

In all cases orientation is sampled at resample time and held fixed until
the next resample.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands.commands_cfg import UniformPoseCommandCfg
from isaaclab.envs.mdp.commands.pose_command import UniformPoseCommand
from isaaclab.utils import configclass

from arm_rl import keypoint as _keypoint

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


# ---------------------------------------------------------------------------
# Trajectory-following pose command (linear / circle / figure-8).
# ---------------------------------------------------------------------------


# Integer mode IDs used by :class:`TrajectoryPoseCommand`. Exposed as module-level
# constants so curriculum / observation code can refer to them without a magic
# number.
TRAJECTORY_MODE_LINEAR: int = 0
TRAJECTORY_MODE_CIRCLE: int = 1
TRAJECTORY_MODE_FIGURE8: int = 2


class TrajectoryPoseCommand(UniformPoseCommand):
    """Pose command that follows one of several parametric trajectories.

    On each resample we pick a mode per env from ``cfg.mode_probs`` and sample
    the trajectory parameters (amplitude, angular frequency, phase, axis-aligned
    plane). The target position is then evaluated analytically each step from
    ``t_local``, the time elapsed since the most recent resample:

    * ``linear``    : ``p = anchor + v · t``
    * ``circle``    : ``p = anchor + R·cos(ωt+φ)·u + R·sin(ωt+φ)·v``
    * ``figure-8``  : ``p = anchor + A·sin(ωt+φ)·u + (A/2)·sin(2(ωt+φ))·v``

    ``u, v`` are the two unit vectors of one of the three axis-aligned planes
    (XY, XZ, YZ) chosen uniformly at resample. ``anchor`` is the pose sampled
    by :class:`UniformPoseCommand` and is interpreted as the trajectory's
    centre (for circle / figure-8) or its start (for linear).

    Setting ``mode_probs = (1.0, 0.0, 0.0)`` reduces the behaviour to
    :class:`UniformPoseWithVelocityCommand`, so this command is a drop-in
    superset used by the trajectory env cfg.
    """

    cfg: "TrajectoryPoseCommandCfg"

    def __init__(self, cfg: "TrajectoryPoseCommandCfg", env: "ManagerBasedEnv"):
        super().__init__(cfg, env)

        # Per-env trajectory parameters, all in the robot root frame.
        self.t_local = torch.zeros(self.num_envs, device=self.device)
        self.mode_idx = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.anchor_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.amplitude = torch.zeros(self.num_envs, device=self.device)
        self.omega = torch.zeros(self.num_envs, device=self.device)
        self.phase = torch.zeros(self.num_envs, device=self.device)
        self.plane_u = torch.zeros(self.num_envs, 3, device=self.device)
        self.plane_v = torch.zeros(self.num_envs, 3, device=self.device)
        # Current instantaneous trajectory velocity (analytic derivative wrt t).
        # Exposed via :func:`arm_rl.tasks.mdp.target_velocity` for the policy.
        self.cur_vel_b = torch.zeros(self.num_envs, 3, device=self.device)
        # Mode log-counter — purely diagnostic, surfaced under ``metrics``.
        self.metrics["mode"] = torch.zeros(self.num_envs, device=self.device)

    def _resample_command(self, env_ids: Sequence[int]):
        # UniformPoseCommand fills pose_command_b with a sampled (pos, quat).
        # We treat that position as the trajectory anchor.
        super()._resample_command(env_ids)

        n = len(env_ids)
        device = self.device

        self.anchor_b[env_ids] = self.pose_command_b[env_ids, :3].clone()

        # Sample mode from categorical(mode_probs). We rebuild the probs tensor
        # each resample so curriculum-driven mutations of ``cfg.mode_probs``
        # take effect at the next resample (mirrors the velocity-range pattern
        # in UniformPoseWithVelocityCommand).
        probs = torch.tensor(self.cfg.mode_probs, device=device, dtype=torch.float32)
        probs = probs / probs.sum()
        self.mode_idx[env_ids] = torch.multinomial(probs, n, replacement=True)

        r = torch.empty(n, device=device)
        self.vel_command_b[env_ids, 0] = r.uniform_(*self.cfg.ranges.vel_x)
        self.vel_command_b[env_ids, 1] = r.uniform_(*self.cfg.ranges.vel_y)
        self.vel_command_b[env_ids, 2] = r.uniform_(*self.cfg.ranges.vel_z)
        self.amplitude[env_ids] = r.uniform_(*self.cfg.ranges.amplitude)
        self.omega[env_ids] = r.uniform_(*self.cfg.ranges.omega)
        self.phase[env_ids] = r.uniform_(-math.pi, math.pi)

        # Axis-aligned plane chosen uniformly: 0=XY, 1=XZ, 2=YZ.
        plane = torch.randint(0, 3, (n,), device=device)
        u = torch.zeros(n, 3, device=device)
        v = torch.zeros(n, 3, device=device)
        m_xy = plane == 0
        m_xz = plane == 1
        m_yz = plane == 2
        u[m_xy, 0] = 1.0
        v[m_xy, 1] = 1.0
        u[m_xz, 0] = 1.0
        v[m_xz, 2] = 1.0
        u[m_yz, 1] = 1.0
        v[m_yz, 2] = 1.0
        self.plane_u[env_ids] = u
        self.plane_v[env_ids] = v

        self.t_local[env_ids] = 0.0
        self.metrics["mode"][env_ids] = self.mode_idx[env_ids].float()

        # Snap pose_command_b to the trajectory's t=0 sample so the first
        # _update_metrics call after resample sees a consistent target.
        self._eval_trajectory()

    def _update_command(self):
        self.t_local += self._env.step_dt
        self._eval_trajectory()

    def _eval_trajectory(self):
        """Recompute target position + instantaneous velocity for every env.

        Operates on all envs (not just freshly-resampled ones) because
        non-resampled envs also need their position advanced by one ``step_dt``.
        """
        t = self.t_local
        phi = self.omega * t + self.phase

        cos_phi = torch.cos(phi)
        sin_phi = torch.sin(phi)
        cos_2phi = torch.cos(2.0 * phi)
        sin_2phi = torch.sin(2.0 * phi)

        # Linear: anchor + v*t.
        pos_lin = self.anchor_b + self.vel_command_b * t.unsqueeze(-1)
        vel_lin = self.vel_command_b

        # Circle: anchor + R·cos(φ)·u + R·sin(φ)·v.
        R = self.amplitude
        Romega = R * self.omega
        pos_cir = self.anchor_b + (R * cos_phi).unsqueeze(-1) * self.plane_u + (
            R * sin_phi
        ).unsqueeze(-1) * self.plane_v
        vel_cir = (-Romega * sin_phi).unsqueeze(-1) * self.plane_u + (
            Romega * cos_phi
        ).unsqueeze(-1) * self.plane_v

        # Figure-8 (Gerono lemniscate): anchor + A·sin(φ)·u + (A/2)·sin(2φ)·v.
        # Position is the centred lemniscate; velocity is its analytic derivative.
        A = self.amplitude
        Aomega = A * self.omega
        pos_fig = self.anchor_b + (A * sin_phi).unsqueeze(-1) * self.plane_u + (
            0.5 * A * sin_2phi
        ).unsqueeze(-1) * self.plane_v
        vel_fig = (Aomega * cos_phi).unsqueeze(-1) * self.plane_u + (
            Aomega * cos_2phi
        ).unsqueeze(-1) * self.plane_v

        m_lin = (self.mode_idx == TRAJECTORY_MODE_LINEAR).unsqueeze(-1)
        m_cir = (self.mode_idx == TRAJECTORY_MODE_CIRCLE).unsqueeze(-1)

        new_pos = torch.where(m_lin, pos_lin, torch.where(m_cir, pos_cir, pos_fig))
        new_vel = torch.where(m_lin, vel_lin, torch.where(m_cir, vel_cir, vel_fig))

        self.pose_command_b[:, :3] = new_pos
        self.cur_vel_b = new_vel


@configclass
class TrajectoryPoseCommandCfg(UniformPoseCommandCfg):
    """Configuration for :class:`TrajectoryPoseCommand`.

    ``mode_probs`` is a 3-tuple ``(linear, circle, figure-8)`` of relative
    weights — the command normalises it to a categorical distribution at
    each resample. Curriculum code can mutate this tuple in-place to fade
    new modes in over training.
    """

    class_type: type = TrajectoryPoseCommand

    mode_probs: tuple[float, float, float] = (1.0, 0.0, 0.0)
    """Relative probability of the (linear, circle, figure-8) modes."""

    @configclass
    class Ranges(UniformPoseCommandCfg.Ranges):
        """Position / orientation ranges plus trajectory-parameter ranges."""

        vel_x: tuple[float, float] = MISSING
        """Range for the linear-mode x velocity (m/s)."""

        vel_y: tuple[float, float] = MISSING
        """Range for the linear-mode y velocity (m/s)."""

        vel_z: tuple[float, float] = MISSING
        """Range for the linear-mode z velocity (m/s)."""

        amplitude: tuple[float, float] = MISSING
        """Trajectory amplitude — radius for circle, half-width for figure-8 (m)."""

        omega: tuple[float, float] = MISSING
        """Angular frequency of the trajectory (rad/s)."""

    ranges: Ranges = MISSING


# ---------------------------------------------------------------------------
# Keypoint pose command (cube-corner representation).
# ---------------------------------------------------------------------------


class KeypointPoseCommand(UniformPoseCommand):
    """Pose command exposed as 3 cube-corner keypoints rather than (pos, quat).

    Internally identical to :class:`UniformPoseCommand` — the target pose is
    sampled the same way and stored in ``pose_command_b`` as ``(pos, quat)``.
    The :attr:`command` property converts that to three vertices of a body-
    aligned cube of side :attr:`KeypointPoseCommandCfg.cube_size` (default
    0.3 m), flattened to shape ``(num_envs, 9)``.

    Three non-collinear corners are the minimum needed to determine pose
    uniquely; see :mod:`arm_rl.keypoint` for the offset choice and the
    inverse mapping used by tests.
    """

    cfg: "KeypointPoseCommandCfg"

    @property
    def command(self) -> torch.Tensor:
        """The desired pose as 3 cube-corner keypoints. Shape ``(num_envs, 9)``.

        Layout per env: ``(k0_x, k0_y, k0_z, k1_x, k1_y, k1_z, k2_x, k2_y, k2_z)``.
        Keypoints are expressed in the robot root frame, like the underlying
        ``pose_command_b``.
        """
        keypoints_b = _keypoint.pose_to_keypoints(
            self.pose_command_b, side_length=self.cfg.cube_size
        )
        return keypoints_b.reshape(self.num_envs, _keypoint.NUM_KEYPOINTS * 3)


@configclass
class KeypointPoseCommandCfg(UniformPoseCommandCfg):
    """Configuration for :class:`KeypointPoseCommand`."""

    class_type: type = KeypointPoseCommand

    cube_size: float = _keypoint.CUBE_SIDE_LENGTH
    """Side length of the keypoint cube in metres (paper default: 0.3)."""


class KeypointPoseWithVelocityCommand(UniformPoseWithVelocityCommand):
    """Drifting keypoint pose command — combines drift + keypoint observation.

    Pairs the constant-velocity drift of
    :class:`UniformPoseWithVelocityCommand` with the cube-corner observation
    of :class:`KeypointPoseCommand`. ``pose_command_b`` is updated the same
    way the velocity command does; ``command`` returns the 9-d keypoint
    encoding of that (drifting) pose. Used by the moving-target keypoint
    play env where we want a visibly translating target instead of a
    stationary one.
    """

    cfg: "KeypointPoseWithVelocityCommandCfg"

    @property
    def command(self) -> torch.Tensor:
        """Drifting target as 3 cube-corner keypoints. Shape ``(num_envs, 9)``."""
        keypoints_b = _keypoint.pose_to_keypoints(
            self.pose_command_b, side_length=self.cfg.cube_size
        )
        return keypoints_b.reshape(self.num_envs, _keypoint.NUM_KEYPOINTS * 3)


@configclass
class KeypointPoseWithVelocityCommandCfg(UniformPoseWithVelocityCommandCfg):
    """Configuration for :class:`KeypointPoseWithVelocityCommand`."""

    class_type: type = KeypointPoseWithVelocityCommand

    cube_size: float = _keypoint.CUBE_SIDE_LENGTH
    """Side length of the keypoint cube in metres (paper default: 0.3)."""
