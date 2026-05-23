"""Train an ``arm_rl`` task with RSL-RL via IsaacLab's stock training script.

This is a thin wrapper around
``IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py``. It exists for two
reasons:

1. **Gym registration.** IsaacLab's ``train.py`` resolves the env / agent
   cfgs through ``gym.spec(--task)`` at module-load time (the
   ``@hydra_task_config`` decorator). Our task IDs live in
   :mod:`arm_rl.tasks`, so we have to import that package *before* the
   IsaacLab script runs. The import only registers IDs with gym (string
   entry points), so it does not pull in ``pxr`` / SimulationApp.

2. **No vendoring.** Reusing IsaacLab's script verbatim means we
   automatically pick up upstream improvements to logging, video capture,
   distributed training, etc. We just inject our registration step.

Usage (run from the repo root, with the venv active)::

    .venv/bin/python scripts/train_rslrl.py \\
        --task Isaac-EE-Pose-Tracking-Franka-v0 \\
        --num_envs 4096 \\
        --headless \\
        --rendering_mode performance

``--rendering_mode performance`` is recommended on machines where the
default RTX preset is unstable (see ``tests/test_simulation_app.py``).

The location of the IsaacLab repo is resolved in this order:

* the ``ISAACLAB_PATH`` environment variable, if set;
* a sibling directory ``../IsaacLab`` next to this repo (the layout this
  repo ships with).
"""

from __future__ import annotations

import os
import pathlib
import runpy
import sys

# Fire gym registration for every arm_rl task ID. String entry points only,
# so this does NOT import pxr — safe to do before AppLauncher.
import arm_rl.tasks  # noqa: F401  — import-as-side-effect is the point


def _resolve_isaaclab_train_dir() -> pathlib.Path:
    """Locate IsaacLab's rsl_rl scripts directory."""
    override = os.environ.get("ISAACLAB_PATH")
    if override:
        root = pathlib.Path(override).expanduser().resolve()
    else:
        # scripts/train_rslrl.py → repo root → workspace → sibling IsaacLab/
        root = pathlib.Path(__file__).resolve().parents[2] / "IsaacLab"

    train_dir = root / "scripts" / "reinforcement_learning" / "rsl_rl"
    if not (train_dir / "train.py").is_file():
        raise FileNotFoundError(
            f"Could not find IsaacLab's rsl_rl train.py under {train_dir}. "
            "Set ISAACLAB_PATH to the IsaacLab repo root."
        )
    return train_dir


def main() -> None:
    train_dir = _resolve_isaaclab_train_dir()
    # train.py imports its sibling cli_args module — make sure it is importable.
    sys.path.insert(0, str(train_dir))
    # Hand off to IsaacLab's script as __main__. sys.argv passes through
    # unchanged so all of train.py's flags (--task, --num_envs, --headless,
    # --rendering_mode, --video, ...) work as documented upstream.
    runpy.run_path(str(train_dir / "train.py"), run_name="__main__")


if __name__ == "__main__":
    main()
