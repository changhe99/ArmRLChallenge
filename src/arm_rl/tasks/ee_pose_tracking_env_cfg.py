"""Manager-based RL environment for end-effector pose tracking.

Structured after Isaac Lab's
``isaaclab_tasks.manager_based.locomotion.velocity.velocity_env_cfg`` and
specialised for arm pose tracking. MDP terms come from
:mod:`arm_rl.tasks.mdp`, which re-exports the generic ``isaaclab.envs.mdp``
terms and adds the EE position/orientation tracking rewards we use here.

This is the *robot-agnostic* base config: the robot articulation, the arm
action term, the end-effector body name, and the pose-command pitch range
are left :data:`MISSING` so a robot-specific subclass (Franka, UR10, custom
humanoid arm, ...) can fill them in.
"""

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ActionTermCfg as ActionTerm
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise

# Our own MDP module — re-exports isaaclab.envs.mdp.* plus the
# position/orientation tracking rewards in arm_rl.tasks.mdp.rewards.
from arm_rl.tasks import mdp

##
# Scene definition
##


@configclass
class ArmSceneCfg(InteractiveSceneCfg):
    """Scene with a robotic arm mounted on a table."""

    # world
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.0, 0.0, -1.05)),
    )

    table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"{ISAAC_NUCLEUS_DIR}/Props/Mounts/SeattleLabTable/table_instanceable.usd",
        ),
        init_state=AssetBaseCfg.InitialStateCfg(
            pos=(0.55, 0.0, 0.0), rot=(0.70711, 0.0, 0.0, 0.70711)
        ),
    )

    # robots — filled in by a robot-specific subclass
    robot: ArticulationCfg = MISSING

    # lights
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2500.0),
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command terms for the MDP."""

    # End-effector target pose in the robot base frame. At each resample (every
    # 4 s) we sample an initial pose AND a constant linear velocity per env; the
    # position then drifts at that velocity between resamples, so the policy has
    # to track a moving target rather than a sequence of static waypoints.
    # ``body_name`` and the ``pitch`` range depend on the end-effector axis
    # convention of the chosen robot and are filled in downstream.
    ee_pose = mdp.UniformPoseWithVelocityCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        ranges=mdp.UniformPoseWithVelocityCommandCfg.Ranges(
            pos_x=(0.35, 0.65),
            pos_y=(-0.20, 0.20),
            pos_z=(0.15, 0.50),
            roll=(0.0, 0.0),
            pitch=MISSING,
            yaw=(-3.14, 3.14),
            vel_x=(-0.05, 0.05),
            vel_y=(-0.05, 0.05),
            vel_z=(-0.05, 0.05),
        ),
    )


@configclass
class ActionsCfg:
    """Action terms for the MDP."""

    # ``arm_action`` is filled in by robot-specific subclasses with one of
    # mdp.JointPositionActionCfg / DifferentialInverseKinematicsActionCfg /
    # OperationalSpaceControllerActionCfg, depending on the chosen control mode.
    arm_action: ActionTerm = MISSING


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for the policy group (order is preserved on concat)."""

        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        pose_command = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "ee_pose"}
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class EventCfg:
    """Reset / randomisation events."""

    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )


@configclass
class RewardsCfg:
    """Reward terms — tracking task + light action regularisation."""

    # -- task: end-effector pose tracking
    # Settling variants — tracking error is only credited during the final
    # ``settle_window`` seconds of each 4 s command interval, so the policy is
    # graded on where the EE *ends up* rather than the integral of its
    # transient error. body_names are MISSING so a subclass can point them at
    # the right link (e.g. "panda_hand" for Franka, "ee_link" for UR10).
    end_effector_position_tracking = RewTerm(
        func=mdp.position_command_error_settling,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "command_name": "ee_pose",
            "settle_window": 2.0,
        },
    )
    end_effector_position_tracking_fine_grained = RewTerm(
        func=mdp.position_command_error_tanh_settling,
        weight=0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "std": 0.1,
            "command_name": "ee_pose",
            "settle_window": 2.0,
        },
    )
    end_effector_orientation_tracking = RewTerm(
        func=mdp.orientation_command_error_settling,
        weight=0.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "command_name": "ee_pose",
            "settle_window": 2.0,
        },
    )

    # -- regularisation
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1.0e-4)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class TerminationsCfg:
    """Termination terms — episode ends on timeout only (no failure modes for pose tracking)."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)


@configclass
class CurriculumCfg:
    """Five-stage task curriculum + regularisation ramps.

    The task progresses through stationary position → stationary pose →
    moving position → moving pose → **moving pose with unreachable targets**.
    The cfg defaults on :class:`CommandsCfg` express stages 1-4 (sampling
    inside the Franka workspace); :func:`mdp.pose_tracking_stage_with_unreachable`
    overrides the orientation weight, target velocity, and pose-command
    sampling ranges at runtime based on ``env.common_step_counter``.

    Stage 5 widens the pose-command position ranges past the Franka's
    ~0.855 m reach (and below the table) so a fraction of resampled targets
    sit outside the workspace, training the policy to make a best-effort
    approach rather than overfitting to always-attainable goals.
    """

    pose_tracking_stage = CurrTerm(
        func=mdp.pose_tracking_stage_with_unreachable,
        params={
            "orientation_term_name": "end_effector_orientation_tracking",
            "command_name": "ee_pose",
            "orientation_weight": -0.1,
            "velocity_range": (-0.05, 0.05),
            # Stage 1-4 sampling region — matches CommandsCfg.ee_pose.ranges.
            "reachable_pos_ranges": (
                (0.35, 0.65),
                (-0.20, 0.20),
                (0.15, 0.50),
            ),
            # Stage 5 sampling region — extends past the arm's reach in +x/±y
            # and below/above the nominal vertical window.
            "unreachable_pos_ranges": (
                (0.30, 0.95),
                (-0.45, 0.45),
                (-0.10, 0.85),
            ),
            "stage_steps": (1500, 3000, 4500, 6000),
        },
    )

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -5.0e-3, "num_steps": 4500},
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "joint_vel", "weight": -1.0e-3, "num_steps": 4500},
    )


##
# Environment configuration
##


@configclass
class EEPoseTrackingEnvCfg(ManagerBasedRLEnvCfg):
    """Robot-agnostic configuration for end-effector pose tracking."""

    # Scene
    scene: ArmSceneCfg = ArmSceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        # general
        self.decimation = 2
        self.episode_length_s = 12.0
        self.viewer.eye = (3.5, 3.5, 3.5)
        # simulation
        self.sim.dt = 1.0 / 60.0
        self.sim.render_interval = self.decimation


##
# Trajectory-tracking variant: circle + figure-8 in addition to linear drift.
##


@configclass
class TrajectoryCommandsCfg:
    """Pose command parameterised as a linear / circle / figure-8 trajectory."""

    ee_pose = mdp.TrajectoryPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        make_quat_unique=True,
        # ``mode_probs`` is mutated by ``trajectory_tracking_stage`` — the
        # default here is the final-stage mix and is what eval / play sees.
        mode_probs=(0.2, 0.4, 0.4),
        ranges=mdp.TrajectoryPoseCommandCfg.Ranges(
            pos_x=(0.40, 0.60),
            pos_y=(-0.15, 0.15),
            pos_z=(0.20, 0.45),
            roll=(0.0, 0.0),
            pitch=MISSING,
            yaw=(-3.14, 3.14),
            vel_x=(-0.05, 0.05),
            vel_y=(-0.05, 0.05),
            vel_z=(-0.05, 0.05),
            # 5-10 cm radius / amplitude — keeps the trajectory inside the
            # nominal workspace given the tightened anchor ranges above.
            amplitude=(0.05, 0.10),
            # Roughly one period per 2-4 s (2π/4 ≈ 1.57 to 2π/2 ≈ 3.14 rad/s).
            omega=(1.5, 3.0),
        ),
    )


@configclass
class TrajectoryObservationsCfg(ObservationsCfg):
    """Trajectory variant additionally exposes the target's velocity."""

    @configclass
    class PolicyCfg(ObservationsCfg.PolicyCfg):
        # Adding the instantaneous trajectory velocity removes the need for
        # the policy to differentiate the (noised) pose command over time.
        target_velocity = ObsTerm(
            func=mdp.target_velocity,
            params={"command_name": "ee_pose"},
            noise=Unoise(n_min=-0.005, n_max=0.005),
        )

    policy: PolicyCfg = PolicyCfg()


@configclass
class TrajectoryRewardsCfg(RewardsCfg):
    """Reward variant with the settling gate effectively disabled.

    Trajectory tracking is *continuous* — we grade the policy on every step
    of the command interval, not just the final 2 s. We do that by setting
    ``settle_window`` to the full resampling interval so the settling mask
    is always 1.
    """

    def __post_init__(self):
        for term in (
            self.end_effector_position_tracking,
            self.end_effector_position_tracking_fine_grained,
            self.end_effector_orientation_tracking,
        ):
            term.params["settle_window"] = 4.0


@configclass
class TrajectoryCurriculumCfg:
    """Six-stage curriculum: stationary → linear-drift → circle → circle+figure-8."""

    pose_tracking_stage = CurrTerm(
        func=mdp.trajectory_tracking_stage,
        params={
            "orientation_term_name": "end_effector_orientation_tracking",
            "command_name": "ee_pose",
            "orientation_weight": -0.1,
            "velocity_range": (-0.05, 0.05),
            # Stages 1-4 mirror the master curriculum; stages 5+6 ramp in
            # circle and figure-8 trajectories.
            "stage_steps": (1500, 3000, 4500, 6000, 7500),
        },
    )

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -5.0e-3, "num_steps": 6000},
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "joint_vel", "weight": -1.0e-3, "num_steps": 6000},
    )


@configclass
class EETrajectoryTrackingEnvCfg(EEPoseTrackingEnvCfg):
    """Robot-agnostic config for the trajectory-tracking task.

    Subclasses :class:`EEPoseTrackingEnvCfg` and swaps in the trajectory
    command, target-velocity observation, and 6-stage curriculum. Robot
    specialisations (e.g. Franka) still need to fill in the EE body name,
    pose-command pitch, and the arm action term.
    """

    commands: TrajectoryCommandsCfg = TrajectoryCommandsCfg()
    observations: TrajectoryObservationsCfg = TrajectoryObservationsCfg()
    rewards: TrajectoryRewardsCfg = TrajectoryRewardsCfg()
    curriculum: TrajectoryCurriculumCfg = TrajectoryCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        # Episodes hold ~3 command intervals — enough to see a couple of
        # trajectory periods at the lower end of omega.
        self.episode_length_s = 12.0


##
# Keypoint-representation variant: same sampling as the master task, but the
# policy sees the target as 3 cube-corner keypoints instead of (pos, quat).
##


@configclass
class KeypointObservationsCfg:
    """Observation specifications for the Keypoint method."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for the policy group (order is preserved on concat)."""

        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.01, n_max=0.01)
        )
        pose_command = ObsTerm(
            func=mdp.generated_commands, params={"command_name": "ee_pose"}
        )
        actions = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


@configclass
class KeypointCommandsCfg:
    """Pose command exposed as 3 cube-vertex keypoints (arXiv:2409.16048).

    Same range / sampling semantics as the master :class:`CommandsCfg` —
    only the command-term *type* differs. The :attr:`command` tensor the
    policy observes is the flattened 9-d keypoint vector; the orientation /
    position rewards still grade against the underlying ``pose_command_b``
    buffer, so reward shaping is unchanged.
    """

    ee_pose = mdp.KeypointPoseCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        ranges=mdp.KeypointPoseCommandCfg.Ranges(
            pos_x=(0.35, 0.65),
            pos_y=(-0.20, 0.20),
            pos_z=(0.15, 0.50),
            roll=(0.0, 0.0),
            pitch=MISSING,
            yaw=(-3.14, 3.14),
        ),
    )


@configclass
class KeypointRewardCfg:
    end_effector_keypoint_tracking = RewTerm(
        func=mdp.keypoint_command_error_settling,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "command_name": "ee_pose",
            "settle_window": 2.0,
        },
    )
    end_effector_keypoint_tracking_fine_grained = RewTerm(
        func=mdp.keypoint_command_error_tanh_settling,
        weight=0.1,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=MISSING),
            "std": 0.1,
            "command_name": "ee_pose",
            "settle_window": 2.0,
        },
    )

    # -- regularisation
    action_rate = RewTerm(func=mdp.action_rate_l2, weight=-1.0e-4)
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2,
        weight=-1.0e-4,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )


@configclass
class KeypointCurriculumCfg:
    """Two-stage curriculum for the keypoint variant.

    The master :class:`CurriculumCfg` ramps both target velocity and
    orientation weight via :func:`mdp.pose_tracking_stage`, which mutates
    ``cmd_cfg.ranges.vel_x/y/z`` — those fields don't exist on the
    keypoint command (the target is stationary), so we swap in a simpler
    orientation-weight ramp via :func:`mdp.modify_reward_weight`.
    Regularisation ramps mirror the master cfg so the policy learns to
    track first and then is squeezed for smoothness.
    """

    action_rate = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "action_rate", "weight": -5.0e-3, "num_steps": 20000},
    )
    joint_vel = CurrTerm(
        func=mdp.modify_reward_weight,
        params={"term_name": "joint_vel", "weight": -1.0e-3, "num_steps": 20000},
    )
    pose_tracking_stage = CurrTerm(
        func=mdp.pose_tracking_stage_with_unreachable,
        params={
            "orientation_term_name": "end_effector_orientation_tracking",
            "command_name": "ee_pose",
            "orientation_weight": -0.1,
            "velocity_range": (-0.05, 0.05),
            # Stage 1-4 sampling region — matches CommandsCfg.ee_pose.ranges.
            "reachable_pos_ranges": (
                (0.35, 0.65),
                (-0.20, 0.20),
                (0.15, 0.50),
            ),
            # Stage 5 sampling region — extends past the arm's reach in +x/±y
            # and below/above the nominal vertical window.
            "unreachable_pos_ranges": (
                (0.30, 0.95),
                (-0.45, 0.45),
                (-0.10, 0.85),
            ),
            "stage_steps": (5000, 10000, 20000, 40000),
        },
    )


@configclass
class KeypointMovingCommandsCfg:
    """Drifting-target variant of :class:`KeypointCommandsCfg`.

    Same sampling region and resample cadence as the stationary keypoint
    cfg, plus per-axis linear-velocity ranges so the target translates
    between resamples. Backed by
    :class:`mdp.KeypointPoseWithVelocityCommand`, which combines
    :class:`UniformPoseWithVelocityCommand`'s drift with the keypoint
    observation override. Used by the moving-target keypoint *play* env
    — train still uses the stationary :class:`KeypointCommandsCfg`
    because the keypoint task focuses on the representation, not on
    tracking motion.
    """

    ee_pose = mdp.KeypointPoseWithVelocityCommandCfg(
        asset_name="robot",
        body_name=MISSING,
        resampling_time_range=(4.0, 4.0),
        debug_vis=True,
        ranges=mdp.KeypointPoseWithVelocityCommandCfg.Ranges(
            pos_x=(0.35, 0.65),
            pos_y=(-0.20, 0.20),
            pos_z=(0.15, 0.50),
            roll=(0.0, 0.0),
            pitch=MISSING,
            yaw=(-3.14, 3.14),
            vel_x=(-0.05, 0.05),
            vel_y=(-0.05, 0.05),
            vel_z=(-0.05, 0.05),
        ),
    )


@configclass
class EEKeypointTrackingEnvCfg(EEPoseTrackingEnvCfg):
    """Robot-agnostic config for keypoint-representation pose tracking.

    Subclasses :class:`EEPoseTrackingEnvCfg` and swaps the pose command for
    :class:`KeypointCommandsCfg`. The policy's ``pose_command`` observation
    (``mdp.generated_commands``) now reads the 9-d keypoint vector
    directly because :class:`mdp.KeypointPoseCommand` overrides
    ``command``; the position / orientation rewards still grade against
    the term's underlying ``pose_command_b`` buffer so shaping is
    unchanged.

    The target is stationary between resamples — the keypoint encoding is
    the focus of this env, so we drop the constant-velocity drift used by
    the master cfg and use a 2-stage orient-weight curriculum
    (:class:`KeypointCurriculumCfg`) instead. Robot specialisations still
    need to fill in the EE body name, pose-command pitch, and the arm
    action term.
    """

    commands: KeypointCommandsCfg = KeypointCommandsCfg()
    curriculum: KeypointCurriculumCfg = KeypointCurriculumCfg()


@configclass
class EEKeypointMovingTrackingEnvCfg(EEKeypointTrackingEnvCfg):
    """Keypoint env variant with a drifting target.

    Swaps the stationary :class:`KeypointCommandsCfg` for
    :class:`KeypointMovingCommandsCfg` so the keypoint observation now
    encodes a translating target. Everything else (rewards, observations,
    curriculum) is inherited from :class:`EEKeypointTrackingEnvCfg` — the
    curriculum's ``velocity_range`` argument now actually takes effect
    because the moving cmd's ranges expose ``vel_x/y/z``.

    Intended for play / eval: lets the operator visually confirm the
    policy tracks a moving keypoint target rather than a sequence of
    static waypoints. Robot specialisations still need to fill in the EE
    body name, pose-command pitch, and the arm action term.
    """

    commands: KeypointMovingCommandsCfg = KeypointMovingCommandsCfg()
