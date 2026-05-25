"""Curriculum terms for arm pose-tracking tasks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _set_velocity_range(cmd_cfg, velocity_range: tuple[float, float]) -> None:
    # KeypointPoseCommandCfg.ranges (UniformPoseCommandCfg.Ranges) has no
    # vel_* fields — the keypoint target is stationary. The curriculum
    # functions still pass velocity_range so a single function works for
    # both moving and stationary commands; here we silently skip when the
    # cmd does not expose velocity ranges.
    if not hasattr(cmd_cfg.ranges, "vel_x"):
        return
    if cmd_cfg.ranges.vel_x != velocity_range:
        cmd_cfg.ranges.vel_x = velocity_range
        cmd_cfg.ranges.vel_y = velocity_range
        cmd_cfg.ranges.vel_z = velocity_range


def _set_pos_ranges(
    cmd_cfg,
    pos_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]],
) -> None:
    px, py, pz = pos_ranges
    if cmd_cfg.ranges.pos_x != px:
        cmd_cfg.ranges.pos_x = px
    if cmd_cfg.ranges.pos_y != py:
        cmd_cfg.ranges.pos_y = py
    if cmd_cfg.ranges.pos_z != pz:
        cmd_cfg.ranges.pos_z = pz


def _set_orientation_weight(env: "ManagerBasedRLEnv", term_name: str, weight: float) -> None:
    rew_cfg = env.reward_manager.get_term_cfg(term_name)
    if rew_cfg.weight != weight:
        rew_cfg.weight = weight
        env.reward_manager.set_term_cfg(term_name, rew_cfg)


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

    _set_orientation_weight(env, orientation_term_name, orient_w)

    cmd_cfg = env.command_manager.get_term(command_name).cfg
    _set_velocity_range(cmd_cfg, vel_r)

    return {"stage": float(stage)}


def pose_tracking_stage_with_unreachable(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    orientation_term_name: str,
    command_name: str,
    orientation_weight: float,
    velocity_range: tuple[float, float],
    reachable_pos_ranges: tuple[
        tuple[float, float], tuple[float, float], tuple[float, float]
    ],
    unreachable_pos_ranges: tuple[
        tuple[float, float], tuple[float, float], tuple[float, float]
    ],
    stage_steps: tuple[int, int, int, int],
) -> dict[str, float]:
    """Five-stage variant of :func:`pose_tracking_stage` with an unreachable tail.

    Stages 1-4 mirror :func:`pose_tracking_stage` exactly (the command term keeps
    sampling inside ``reachable_pos_ranges``). Stage 5 widens the pose-command
    position ranges to ``unreachable_pos_ranges``, so a fraction of resampled
    targets sit outside the robot's workspace. This teaches the policy to make
    a best-effort approach without overfitting to always-attainable goals.

    Stages, gated by ``env.common_step_counter`` against
    ``stage_steps = (s1, s2, s3, s4)``:

    1. ``[0,  s1)``   stationary position — orient weight 0, target velocity 0
    2. ``[s1, s2)``   stationary pose     — orient weight on, target velocity 0
    3. ``[s2, s3)``   moving position     — orient weight 0, target velocity on
    4. ``[s3, s4)``   moving pose         — orient weight on, target velocity on
    5. ``[s4,  ∞)``   **unreachable poses** — moving pose, sampling region
       expanded past the robot's reach.

    Both ``*_pos_ranges`` args are ``(pos_x, pos_y, pos_z)`` tuples in the robot
    root frame. They are mutated onto the command term's ``ranges`` and take
    effect at the next resample (same pattern as
    :func:`_set_velocity_range`).
    """
    step = env.common_step_counter
    s1, s2, s3, s4 = stage_steps

    if step < s1:
        stage, orient_w, vel_r, pos_r = 1, 0.0, (0.0, 0.0), reachable_pos_ranges
    elif step < s2:
        stage, orient_w, vel_r, pos_r = 2, orientation_weight, (0.0, 0.0), reachable_pos_ranges
    elif step < s3:
        stage, orient_w, vel_r, pos_r = 3, 0.0, velocity_range, reachable_pos_ranges
    elif step < s4:
        stage, orient_w, vel_r, pos_r = 4, orientation_weight, velocity_range, reachable_pos_ranges
    else:
        stage, orient_w, vel_r, pos_r = 5, orientation_weight, velocity_range, unreachable_pos_ranges

    _set_orientation_weight(env, orientation_term_name, orient_w)

    cmd_cfg = env.command_manager.get_term(command_name).cfg
    _set_velocity_range(cmd_cfg, vel_r)
    _set_pos_ranges(cmd_cfg, pos_r)

    return {"stage": float(stage)}


def trajectory_tracking_stage(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    orientation_term_name: str,
    command_name: str,
    orientation_weight: float,
    velocity_range: tuple[float, float],
    stage_steps: tuple[int, int, int, int, int],
) -> dict[str, float]:
    """Six-stage curriculum for the trajectory-following task.

    Builds on :func:`pose_tracking_stage` (stationary → linear-drift) and adds
    two final stages that fade circular and figure-8 trajectories in. The
    command term must be a :class:`TrajectoryPoseCommand` (the only one whose
    cfg has a ``mode_probs`` attribute).

    Stages, gated by ``env.common_step_counter`` against
    ``stage_steps = (s1, s2, s3, s4, s5)``:

    1. ``[0,  s1)``   stationary position — orient weight 0, target velocity 0,
       linear mode only.
    2. ``[s1, s2)``   stationary pose     — orient weight on, target velocity 0,
       linear mode only.
    3. ``[s2, s3)``   linear-drift position — orient weight 0, velocity on,
       linear mode only.
    4. ``[s3, s4)``   linear-drift pose   — orient weight on, velocity on,
       linear mode only.
    5. ``[s4, s5)``   **circle trajectories** — orient weight on, linear and
       circle modes mixed 1:1.
    6. ``[s5,  ∞)``   **circle + figure-8** — orient weight on, all three
       modes mixed (linear, circle, figure-8) at 0.2 / 0.4 / 0.4.

    Returns ``{"stage": float}`` so the active stage is logged via the
    curriculum extras.
    """
    step = env.common_step_counter
    s1, s2, s3, s4, s5 = stage_steps

    # (stage, orient_w, vel_range, mode_probs)
    if step < s1:
        stage, orient_w, vel_r, mode_probs = 1, 0.0, (0.0, 0.0), (1.0, 0.0, 0.0)
    elif step < s2:
        stage, orient_w, vel_r, mode_probs = 2, orientation_weight, (0.0, 0.0), (1.0, 0.0, 0.0)
    elif step < s3:
        stage, orient_w, vel_r, mode_probs = 3, 0.0, velocity_range, (1.0, 0.0, 0.0)
    elif step < s4:
        stage, orient_w, vel_r, mode_probs = 4, orientation_weight, velocity_range, (1.0, 0.0, 0.0)
    elif step < s5:
        stage, orient_w, vel_r, mode_probs = 5, orientation_weight, velocity_range, (0.5, 0.5, 0.0)
    else:
        stage, orient_w, vel_r, mode_probs = 6, orientation_weight, velocity_range, (0.2, 0.4, 0.4)

    _set_orientation_weight(env, orientation_term_name, orient_w)

    cmd_cfg = env.command_manager.get_term(command_name).cfg
    _set_velocity_range(cmd_cfg, vel_r)
    if cmd_cfg.mode_probs != mode_probs:
        cmd_cfg.mode_probs = mode_probs

    return {"stage": float(stage)}
