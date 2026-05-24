"""Curriculum terms for arm pose-tracking tasks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def pose_tracking_stage(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    orientation_term_name: str,
    command_name: str,
    orientation_weight: float,
    velocity_range: tuple[float, float],
    stage_steps: tuple[int, int, int],
) -> dict[str, float]:
    """Four-stage EE pose-tracking curriculum.

    Stages, gated by ``env.common_step_counter`` against ``stage_steps = (s1, s2, s3)``:

    1. ``[0,  s1)``   stationary position — orient weight 0, target velocity 0
    2. ``[s1, s2)``   stationary pose     — orient weight on, target velocity 0
    3. ``[s2, s3)``   moving position     — orient weight 0, target velocity on
    4. ``[s3,  ∞)``   moving pose         — orient weight on, target velocity on

    The orientation toggle is applied via the reward manager (matches
    :func:`isaaclab.envs.mdp.modify_reward_weight`); the target-velocity toggle
    mutates the command term's range tuples in place, which take effect at the
    next resample.

    Returns a one-key dict so the active stage shows up in the curriculum log.
    """
    step = env.common_step_counter
    s1, s2, s3 = stage_steps

    if step < s1:
        stage, orient_w, vel_r = 1, 0.0, (0.0, 0.0)
    elif step < s2:
        stage, orient_w, vel_r = 2, orientation_weight, (0.0, 0.0)
    elif step < s3:
        stage, orient_w, vel_r = 3, 0.0, velocity_range
    else:
        stage, orient_w, vel_r = 4, orientation_weight, velocity_range

    rew_cfg = env.reward_manager.get_term_cfg(orientation_term_name)
    if rew_cfg.weight != orient_w:
        rew_cfg.weight = orient_w
        env.reward_manager.set_term_cfg(orientation_term_name, rew_cfg)

    cmd_cfg = env.command_manager.get_term(command_name).cfg
    if cmd_cfg.ranges.vel_x != vel_r:
        cmd_cfg.ranges.vel_x = vel_r
        cmd_cfg.ranges.vel_y = vel_r
        cmd_cfg.ranges.vel_z = vel_r

    return {"stage": float(stage)}
