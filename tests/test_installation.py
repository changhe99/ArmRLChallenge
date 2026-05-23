"""Installation smoke tests for the HumanoidRLChallenge RL framework.

These tests intentionally avoid launching ``SimulationApp`` — importing
``isaaclab`` eagerly pulls in ``pxr`` and the Omniverse/RTX runtime, which
cannot be initialised inside a headless pytest worker on every machine.
We therefore verify that:

* the Python packages are *installed* (via ``importlib.util.find_spec``),
* their declared versions are sane,
* torch is built with CUDA (the framework is GPU-only),
* gymnasium can construct a trivial env (sanity-check of the RL plumbing),
* the in-repo ``arm_rl`` package is importable.

Anything that requires ``SimulationApp`` belongs in a separate
integration suite, not here.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util

import pytest


# Packages that must be installed for the RL framework to function.
# Each entry is (distribution_name_for_metadata, import_name_for_find_spec).
REQUIRED_PACKAGES: list[tuple[str, str]] = [
    ("isaacsim", "isaacsim"),
    ("isaaclab", "isaaclab"),
    ("isaaclab_assets", "isaaclab_assets"),
    ("isaaclab_rl", "isaaclab_rl"),
    ("isaaclab_tasks", "isaaclab_tasks"),
    ("gymnasium", "gymnasium"),
    ("torch", "torch"),
    ("rsl-rl-lib", "rsl_rl"),
]


@pytest.mark.parametrize(("dist_name", "import_name"), REQUIRED_PACKAGES)
def test_package_is_installed(dist_name: str, import_name: str) -> None:
    """Each required dependency is discoverable by the import system."""
    assert importlib.util.find_spec(import_name) is not None, (
        f"`{import_name}` is not importable — install requirements.txt into the venv."
    )
    # Distribution metadata exists too (catches half-installed editable installs).
    version = importlib.metadata.version(dist_name)
    assert version, f"`{dist_name}` reports an empty version string."


def test_torch_has_cuda() -> None:
    """Isaac Lab requires a CUDA-enabled torch build."""
    import torch

    assert torch.cuda.is_available(), (
        "torch.cuda.is_available() is False — Isaac Lab needs a CUDA build."
    )
    assert torch.cuda.device_count() >= 1


def test_gymnasium_basic_env() -> None:
    """gymnasium itself is wired up: a trivial classic-control env round-trips."""
    import gymnasium as gym

    env = gym.make("CartPole-v1")
    try:
        obs, info = env.reset(seed=0)
        assert obs.shape == env.observation_space.shape
        action = env.action_space.sample()
        step = env.step(action)
        # gymnasium step returns (obs, reward, terminated, truncated, info)
        assert len(step) == 5
    finally:
        env.close()


def test_arm_rl_package_importable() -> None:
    """The in-repo package installed from src/ is discoverable.

    ``arm_rl.tasks`` must import without ``SimulationApp`` running — it only
    registers gym IDs (with string entry points), so it can be imported by
    train / play wrappers before they call ``AppLauncher``.
    """
    import gymnasium as gym

    arm_rl = importlib.import_module("arm_rl")
    assert hasattr(arm_rl, "__version__")
    importlib.import_module("arm_rl.tasks")

    # Registration fires on import — Franka IDs should now be in gym's registry.
    registered = set(gym.envs.registry.keys())
    assert "Isaac-EE-Pose-Tracking-Franka-v0" in registered
    assert "Isaac-EE-Pose-Tracking-Franka-Play-v0" in registered


def test_isaaclab_editable_install_points_at_repo() -> None:
    """isaaclab is installed editable from the IsaacLab source tree, not from PyPI."""
    spec = importlib.util.find_spec("isaaclab")
    assert spec is not None and spec.origin is not None
    assert "IsaacLab" in spec.origin, (
        f"isaaclab should be installed editable from the IsaacLab repo, got origin={spec.origin}"
    )
