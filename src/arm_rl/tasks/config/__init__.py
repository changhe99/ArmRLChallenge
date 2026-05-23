"""arm_rl.tasks.config — robot-specific subclasses of the EE pose tracking env.

Importing this package triggers gym registration of every robot's task IDs
(via each ``config/<robot>/__init__.py``).
"""

from . import franka  # noqa: F401  — fires gym.register for the Franka task
