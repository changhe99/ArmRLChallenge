"""Franka Panda configurations for the EE pose tracking task.

Registers gym IDs for the Franka task variants. Entry points are passed as
import strings so registration itself does *not* import the cfg modules,
which keeps this import pxr-free — important because gym registration has
to fire *before* IsaacLab's ``SimulationApp`` boots (the ``@hydra_task_config``
decorator in IsaacLab's training scripts resolves the env spec at module
load time).
"""

import gymnasium as gym

from . import agents

##
# Joint-position control — baseline EE pose tracking task.
##

gym.register(
    id="Isaac-EE-Pose-Tracking-Franka-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:FrankaEEPoseTrackingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaEEPoseTrackingPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-EE-Pose-Tracking-Franka-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:FrankaEEPoseTrackingEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaEEPoseTrackingPPORunnerCfg",
    },
)


##
# Trajectory tracking — circle + figure-8, builds on the master pose task.
##

gym.register(
    id="Isaac-EE-Trajectory-Tracking-Franka-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:FrankaEETrajectoryTrackingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaEETrajectoryTrackingPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-EE-Trajectory-Tracking-Franka-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:FrankaEETrajectoryTrackingEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaEETrajectoryTrackingPPORunnerCfg",
    },
)


##
# Keypoint pose tracking — same Franka + control, keypoint command encoding.
##

gym.register(
    id="Isaac-EE-Keypoint-Tracking-Franka-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:FrankaEEKeypointTrackingEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaEEKeypointTrackingPPORunnerCfg",
    },
)

gym.register(
    id="Isaac-EE-Keypoint-Tracking-Franka-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:FrankaEEKeypointTrackingEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaEEKeypointTrackingPPORunnerCfg",
    },
)

# Moving-target keypoint play env — same Franka + PPO cfg as the stationary
# play env, but the cmd drifts at a constant linear velocity so the policy
# can be visually evaluated on a translating keypoint target.
gym.register(
    id="Isaac-EE-Keypoint-Tracking-Franka-Moving-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.joint_pos_env_cfg:FrankaEEKeypointMovingTrackingEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:FrankaEEKeypointTrackingPPORunnerCfg",
    },
)
