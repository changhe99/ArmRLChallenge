"""End-to-end training-pipeline smoke test.

Runs ``scripts/train_rslrl.py`` for a single PPO iteration on the Franka
EE pose tracking task in a *subprocess* and verifies it exited cleanly and
produced the expected on-disk artifacts (checkpoint + dumped configs).

The subprocess is deliberate: the existing ``test_simulation_app.py`` boots
``SimulationApp`` in the pytest worker process via a module-scoped fixture,
and Isaac Sim doesn't support two ``SimulationApp`` instances inside the
same process. Running the wrapper in a child process keeps the two tests
independent regardless of collection order.

Gated behind the ``simulation`` marker (slow, GPU-bound, ~30 s wall time).
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys

import pytest

pytestmark = pytest.mark.simulation

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "scripts" / "train_rslrl.py"
TASK_ID = "Isaac-EE-Pose-Tracking-Franka-v0"
EXPERIMENT_NAME = "franka_ee_pose_tracking"


def test_train_rslrl_one_iteration_franka(tmp_path: pathlib.Path) -> None:
    """One PPO iteration completes and writes a checkpoint + dumped configs.

    Uses a small env count (4) and ``--max_iterations 1`` to keep the run
    short. ``cwd=tmp_path`` so the IsaacLab training script writes its
    ``logs/rsl_rl/...`` tree into the per-test temp dir, leaving the repo
    clean and giving us a sealed assertion target.
    """
    cmd = [
        sys.executable,
        str(WRAPPER),
        "--task", TASK_ID,
        "--headless",
        "--rendering_mode", "performance",
        "--num_envs", "4",
        "--max_iterations", "1",
    ]
    result = subprocess.run(
        cmd,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
        env=os.environ.copy(),
        check=False,
    )

    assert result.returncode == 0, (
        f"train_rslrl.py exited {result.returncode}\n"
        f"--- stdout (last 2000 chars) ---\n{result.stdout[-2000:]}\n"
        f"--- stderr (last 2000 chars) ---\n{result.stderr[-2000:]}\n"
    )

    # rsl_rl prints these banners on a successful iteration.
    assert "Learning iteration 0/1" in result.stdout, "training did not print iteration banner"
    assert "Training time" in result.stdout, "training did not print final timing"

    # On-disk artifacts: checkpoint + frozen env / agent configs.
    log_root = tmp_path / "logs" / "rsl_rl" / EXPERIMENT_NAME
    assert log_root.is_dir(), f"expected log root {log_root} not found"
    run_dirs = [p for p in log_root.iterdir() if p.is_dir()]
    assert run_dirs, f"no timestamped run directory created under {log_root}"
    run = max(run_dirs, key=lambda p: p.stat().st_mtime)

    assert (run / "model_0.pt").is_file(), f"model_0.pt missing in {run}"
    assert (run / "params" / "env.yaml").is_file(), f"env.yaml missing in {run / 'params'}"
    assert (run / "params" / "agent.yaml").is_file(), f"agent.yaml missing in {run / 'params'}"
