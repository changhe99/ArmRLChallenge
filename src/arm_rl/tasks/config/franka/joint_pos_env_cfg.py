"""Franka Panda + joint-position control config for EE pose tracking.

Subclasses :class:`arm_rl.tasks.ee_pose_tracking_env_cfg.EEPoseTrackingEnvCfg`
and fills in the five fields the base class leaves :data:`MISSING`:

* the robot articulation (``scene.robot``) — :data:`FRANKA_PANDA_CFG`,
  the standard-PD Franka (gravity on) which pairs naturally with
  joint-position control,
* the end-effector body name on the three tracking reward terms and on the
  pose command (``panda_hand``),
* the arm action term — joint-position control over the seven arm joints,
* the command pitch range — fixed to π so the EE z-axis points down.

This is the joint-position baseline; sibling files (``ik_rel_env_cfg.py``,
``osc_env_cfg.py``, ...) should swap to ``FRANKA_PANDA_HIGH_PD_CFG`` (the
stiff-PD variant intended for task-space control) along with the action
term.
"""

import math

from isaaclab.utils import configclass
from isaaclab_assets import FRANKA_PANDA_CFG

from arm_rl.tasks import mdp
from arm_rl.tasks.ee_pose_tracking_env_cfg import (
    EEKeypointMovingTrackingEnvCfg,
    EEKeypointTrackingEnvCfg,
    EEPoseTrackingEnvCfg,
    EETrajectoryTrackingEnvCfg,
)


@configclass
class FrankaEEPoseTrackingEnvCfg(EEPoseTrackingEnvCfg):
    """EE pose tracking with a Franka Panda under joint-position control."""

    def __post_init__(self):
        # Resolve base-class defaults first (decimation, sim.dt, viewer, ...).
        super().__post_init__()

        # Robot — standard-PD Franka, re-pathed so each env spawns its own instance.
        self.scene.robot = FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        # Reward terms — target the EE body.
        ee_body = ["panda_hand"]
        self.rewards.end_effector_position_tracking.params[
            "asset_cfg"
        ].body_names = ee_body
        self.rewards.end_effector_position_tracking_fine_grained.params[
            "asset_cfg"
        ].body_names = ee_body
        self.rewards.end_effector_orientation_tracking.params[
            "asset_cfg"
        ].body_names = ee_body

        # Action — joint-position control over the 7 arm joints (gripper is unused for tracking).
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            scale=0.5,
            use_default_offset=True,
        )

        # Command — the panda_hand z-axis points along world -z when pitched by π.
        self.commands.ee_pose.body_name = "panda_hand"
        self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)


@configclass
class FrankaEEPoseTrackingEnvCfg_PLAY(FrankaEEPoseTrackingEnvCfg):
    """Smaller, noise-free variant for visual evaluation / debugging.

    Forces the pose-tracking curriculum to stage 5 (moving pose with
    unreachable targets) from step 0 so eval immediately exercises the full
    task — otherwise the curriculum would gate on ``env.common_step_counter``
    and start play at stage 1 (stationary position), taking thousands of env
    steps to ramp up.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        # Collapse all stage thresholds to 0 → step >= s1..s4 from the
        # first reset → curriculum jumps straight to stage 5 (moving pose
        # with unreachable targets).
        self.curriculum.pose_tracking_stage.params["stage_steps"] = (0, 0, 0, 0)


##
# Trajectory variant — same robot + control mode, trajectory-following task.
##


@configclass
class FrankaEETrajectoryTrackingEnvCfg(EETrajectoryTrackingEnvCfg):
    """Trajectory tracking (linear / circle / figure-8) on a Franka Panda.

    Same Franka articulation, joint-position control, and EE body name as
    :class:`FrankaEEPoseTrackingEnvCfg`; only the command / curriculum /
    observation differ via the trajectory base cfg.
    """

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        ee_body = ["panda_hand"]
        self.rewards.end_effector_position_tracking.params[
            "asset_cfg"
        ].body_names = ee_body
        self.rewards.end_effector_position_tracking_fine_grained.params[
            "asset_cfg"
        ].body_names = ee_body
        self.rewards.end_effector_orientation_tracking.params[
            "asset_cfg"
        ].body_names = ee_body

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            scale=0.5,
            use_default_offset=True,
        )

        self.commands.ee_pose.body_name = "panda_hand"
        self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)


@configclass
class FrankaEETrajectoryTrackingEnvCfg_PLAY(FrankaEETrajectoryTrackingEnvCfg):
    """Smaller, noise-free trajectory variant for visual evaluation.

    Jumps straight to curriculum stage 6 (circle + figure-8 mix) so eval
    immediately exercises the trajectory task.
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.curriculum.pose_tracking_stage.params["stage_steps"] = (0, 0, 0, 0, 0)


##
# Keypoint variant — same robot + control mode, keypoint pose representation.
##


@configclass
class FrankaEEKeypointTrackingEnvCfg(EEKeypointTrackingEnvCfg):
    """Keypoint-encoded pose tracking on a Franka Panda.

    Same Franka articulation, joint-position control, and EE body name as
    :class:`FrankaEEPoseTrackingEnvCfg`; only the command type differs via
    the keypoint base cfg.
    """

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        ee_body = ["panda_hand"]
        self.rewards.end_effector_position_tracking.params[
            "asset_cfg"
        ].body_names = ee_body
        self.rewards.end_effector_position_tracking_fine_grained.params[
            "asset_cfg"
        ].body_names = ee_body
        self.rewards.end_effector_orientation_tracking.params[
            "asset_cfg"
        ].body_names = ee_body

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            scale=0.5,
            use_default_offset=True,
        )

        self.commands.ee_pose.body_name = "panda_hand"
        self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)


@configclass
class FrankaEEKeypointTrackingEnvCfg_PLAY(FrankaEEKeypointTrackingEnvCfg):
    """Smaller, noise-free keypoint variant for visual evaluation.

    Forces the pose-tracking curriculum to stage 5 (moving pose with
    unreachable targets) from step 0 so eval immediately exercises the
    full keypoint pose task, including a fraction of out-of-reach
    targets — otherwise the curriculum would gate on
    ``env.common_step_counter`` and start play at stage 1 (stationary
    position, reachable only).
    """

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        # Collapse all stage thresholds to 0 → step >= s1..s4 from the
        # first reset → curriculum jumps straight to stage 5, which swaps
        # the cmd's position ranges to ``unreachable_pos_ranges`` so a
        # fraction of resampled targets sit past the Franka's reach.
        self.curriculum.pose_tracking_stage.params["stage_steps"] = (0, 0, 0, 0)


@configclass
class FrankaEEKeypointMovingTrackingEnvCfg_PLAY(EEKeypointMovingTrackingEnvCfg):
    """Keypoint play variant with a *moving* target.

    Same Franka articulation, joint-position control, and EE body name as
    :class:`FrankaEEKeypointTrackingEnvCfg_PLAY` — the only differences are
    the command (drifting keypoint cmd instead of stationary) and the
    curriculum collapse (forced to stage 5 so velocity drift and unreachable
    sampling are both active from step 0). Use this when you want to
    visually confirm the policy tracks a moving keypoint target.
    """

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = FRANKA_PANDA_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

        ee_body = ["panda_hand"]
        self.rewards.end_effector_position_tracking.params[
            "asset_cfg"
        ].body_names = ee_body
        self.rewards.end_effector_position_tracking_fine_grained.params[
            "asset_cfg"
        ].body_names = ee_body
        self.rewards.end_effector_orientation_tracking.params[
            "asset_cfg"
        ].body_names = ee_body

        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            scale=0.5,
            use_default_offset=True,
        )

        self.commands.ee_pose.body_name = "panda_hand"
        self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)

        # Play sizing + no obs noise — match the stationary play variant.
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False

        # Force stage 5 from step 0 so the curriculum's ``velocity_range``
        # ramp takes effect immediately (it now reaches the cmd because
        # KeypointPoseWithVelocityCommandCfg.ranges exposes vel_x/y/z) AND
        # the position-sampling region expands to ``unreachable_pos_ranges``.
        self.curriculum.pose_tracking_stage.params["stage_steps"] = (0, 0, 0, 0)
