"""PPO runner cfg for Franka EE pose tracking with rsl_rl.

Hyperparameters mirror the reach task's Franka PPO baseline
(``isaaclab_tasks.manager_based.manipulation.reach.config.franka.agents.rsl_rl_ppo_cfg``)
since our task is a reach-equivalent. The only deviation is the experiment
name, so checkpoints / tensorboard runs land in a separate directory.
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class FrankaEEPoseTrackingPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    experiment_name = "franka_ee_pose_tracking"
    run_name = ""
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        actor_hidden_dims=[64, 64],
        critic_hidden_dims=[64, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.001,
        num_learning_epochs=8,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class FrankaEETrajectoryTrackingPPORunnerCfg(FrankaEEPoseTrackingPPORunnerCfg):
    """PPO runner cfg for trajectory tracking.

    Same hyperparameters as the master pose-tracking runner; only the
    experiment name and iteration budget differ. Logs land in their own
    directory so checkpoints / tensorboard runs are separate, and the
    iteration budget is raised to cover the two extra curriculum stages
    (5 and 6) that the trajectory task adds on top of the master 4-stage
    curriculum.
    """

    experiment_name = "franka_ee_trajectory_tracking"
    max_iterations = 6000


@configclass
class FrankaEEKeypointTrackingPPORunnerCfg(FrankaEEPoseTrackingPPORunnerCfg):
    """PPO runner cfg for keypoint-encoded pose tracking.

    Same hyperparameters as the master pose-tracking runner — only the
    experiment name differs so checkpoints / tensorboard runs land in
    their own directory. The policy observation is 1 element larger
    (9-d keypoints vs. 7-d pose), well within the [64, 64] MLP's
    capacity, so no architectural changes are needed.
    """

    experiment_name = "franka_ee_keypoint_tracking"
