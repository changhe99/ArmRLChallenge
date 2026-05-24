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
    """Four-stage task curriculum + regularisation ramps.

    The task progresses through stationary position → stationary pose →
    moving position → moving pose. The cfg defaults express the final task
    (orientation on, target velocity on); :func:`mdp.pose_tracking_stage`
    overrides those at runtime based on ``env.common_step_counter`` so early
    training sees a strictly simpler task.
    """

    pose_tracking_stage = CurrTerm(
        func=mdp.pose_tracking_stage,
        params={
            "orientation_term_name": "end_effector_orientation_tracking",
            "command_name": "ee_pose",
            "orientation_weight": -0.1,
            "velocity_range": (-0.05, 0.05),
            "stage_steps": (1500, 3000, 4500),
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
