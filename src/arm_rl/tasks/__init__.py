"""arm_rl.tasks — task-specific environments and configs.

Importing ``arm_rl.tasks`` registers every task ID with gym (via the chained
``from . import config`` below). The registration uses string entry points,
so it does *not* import the env-cfg modules — those would pull in ``pxr``
and require a running ``SimulationApp``. Resolution happens lazily inside
``gym.make`` / ``hydra_task_config`` after Isaac Sim is up.

Direct cfg imports (only safe after ``SimulationApp`` has launched):

    from arm_rl.tasks.ee_pose_tracking_env_cfg import EEPoseTrackingEnvCfg
    from arm_rl.tasks.config.franka.joint_pos_env_cfg import FrankaEEPoseTrackingEnvCfg
"""

from . import config  # noqa: F401  — fires gym registration
