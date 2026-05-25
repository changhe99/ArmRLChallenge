"""Tests for the keypoint-pose-tracking env cfg + Franka registrations.

The cfg modules themselves cannot be imported without ``SimulationApp``
(they pull in ``pxr`` through Isaac Lab), so this suite checks the wiring
in two cheap ways:

* Inspect ``gymnasium``'s registry to confirm the new train / play IDs
  resolve to the expected ``module:Class`` entry points.
* AST-parse the cfg source files to confirm the expected classes and
  inheritance edges exist — no execution required.

Anything that needs the cfg objects fully instantiated belongs in a
simulation-marked test (see ``test_simulation_app.py`` for the pattern).
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

# --- Constants for the new task ------------------------------------------------

TRAIN_ID = "Isaac-EE-Keypoint-Tracking-Franka-v0"
PLAY_ID = "Isaac-EE-Keypoint-Tracking-Franka-Play-v0"

EXPECTED_TRAIN_ENV_CFG = (
    "arm_rl.tasks.config.franka.joint_pos_env_cfg:FrankaEEKeypointTrackingEnvCfg"
)
EXPECTED_PLAY_ENV_CFG = (
    "arm_rl.tasks.config.franka.joint_pos_env_cfg:FrankaEEKeypointTrackingEnvCfg_PLAY"
)
EXPECTED_PPO_RUNNER_CFG = (
    "arm_rl.tasks.config.franka.agents.rsl_rl_ppo_cfg:FrankaEEKeypointTrackingPPORunnerCfg"
)


# --- Fixture: gym registry after arm_rl.tasks import --------------------------


@pytest.fixture(scope="module")
def gym_registry():
    """Import ``arm_rl.tasks`` once (fires gym.register) and return the registry."""
    import gymnasium as gym

    importlib.import_module("arm_rl.tasks")
    return gym.envs.registry


# --- Gym registration ---------------------------------------------------------


def test_train_id_is_registered(gym_registry) -> None:
    assert TRAIN_ID in gym_registry


def test_play_id_is_registered(gym_registry) -> None:
    assert PLAY_ID in gym_registry


def test_train_id_entry_points(gym_registry) -> None:
    """Train task points at the train env cfg + the PPO runner cfg."""
    spec = gym_registry[TRAIN_ID]
    assert spec.kwargs["env_cfg_entry_point"] == EXPECTED_TRAIN_ENV_CFG
    assert spec.kwargs["rsl_rl_cfg_entry_point"] == EXPECTED_PPO_RUNNER_CFG


def test_play_id_entry_points(gym_registry) -> None:
    """Play task points at the play env cfg + the same PPO runner cfg as train."""
    spec = gym_registry[PLAY_ID]
    assert spec.kwargs["env_cfg_entry_point"] == EXPECTED_PLAY_ENV_CFG
    assert spec.kwargs["rsl_rl_cfg_entry_point"] == EXPECTED_PPO_RUNNER_CFG


def test_train_id_uses_managed_rl_env(gym_registry) -> None:
    """Same entry point as the master / trajectory IDs — consistent dispatch."""
    spec = gym_registry[TRAIN_ID]
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.disable_env_checker is True


# --- AST: cfg classes exist with the expected inheritance ---------------------


def _module_path(dotted: str) -> Path:
    """Resolve ``arm_rl.tasks.x.y`` → the ``.py`` file on disk via the importer."""
    spec = importlib.util.find_spec(dotted)
    assert spec is not None and spec.origin is not None, f"cannot resolve {dotted}"
    return Path(spec.origin)


def _classes(module_dotted: str) -> dict[str, ast.ClassDef]:
    """AST-parse the module and return ``{class_name: ClassDef}``.

    Importing the module would trigger ``pxr`` (via Isaac Lab); parsing the
    source instead lets us assert structure without booting SimulationApp.
    """
    tree = ast.parse(_module_path(module_dotted).read_text())
    return {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}


def _base_names(cls: ast.ClassDef) -> list[str]:
    """Names of the bases of ``cls`` (handles ``Foo`` and ``pkg.Foo``)."""
    out: list[str] = []
    for b in cls.bases:
        if isinstance(b, ast.Name):
            out.append(b.id)
        elif isinstance(b, ast.Attribute):
            out.append(b.attr)
    return out


def test_keypoint_cfg_classes_defined() -> None:
    """Robot-agnostic cfg module exposes the keypoint cfg + curriculum."""
    classes = _classes("arm_rl.tasks.ee_pose_tracking_env_cfg")
    assert "KeypointCommandsCfg" in classes
    assert "KeypointCurriculumCfg" in classes
    assert "EEKeypointTrackingEnvCfg" in classes
    assert _base_names(classes["EEKeypointTrackingEnvCfg"]) == ["EEPoseTrackingEnvCfg"]


def test_franka_keypoint_cfg_inherits_from_base() -> None:
    """Franka cfg subclasses the robot-agnostic keypoint env cfg."""
    classes = _classes("arm_rl.tasks.config.franka.joint_pos_env_cfg")
    assert "FrankaEEKeypointTrackingEnvCfg" in classes
    assert "FrankaEEKeypointTrackingEnvCfg_PLAY" in classes
    assert _base_names(classes["FrankaEEKeypointTrackingEnvCfg"]) == [
        "EEKeypointTrackingEnvCfg"
    ]
    assert _base_names(classes["FrankaEEKeypointTrackingEnvCfg_PLAY"]) == [
        "FrankaEEKeypointTrackingEnvCfg"
    ]


def test_franka_keypoint_ppo_runner_defined() -> None:
    """Dedicated PPO runner cfg with its own experiment_name."""
    classes = _classes("arm_rl.tasks.config.franka.agents.rsl_rl_ppo_cfg")
    assert "FrankaEEKeypointTrackingPPORunnerCfg" in classes
    cls = classes["FrankaEEKeypointTrackingPPORunnerCfg"]
    # experiment_name = "..."  — verify the literal in the class body so a
    # rename later trips the test.
    for node in cls.body:
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "experiment_name" for t in node.targets)
            and isinstance(node.value, ast.Constant)
        ):
            assert node.value.value == "franka_ee_keypoint_tracking"
            return
    pytest.fail("experiment_name literal not found on FrankaEEKeypointTrackingPPORunnerCfg")


# --- Pure-torch wiring check --------------------------------------------------


def test_keypoint_command_cfg_default_cube_size() -> None:
    """Cfg default matches the paper's fixed side length (0.3 m).

    Pulled from :mod:`arm_rl.keypoint` (pxr-free) — we don't import the
    actual ``mdp.KeypointPoseCommandCfg`` here because doing so would
    chain through Isaac Lab and load ``pxr``.
    """
    from arm_rl.keypoint import CUBE_SIDE_LENGTH

    assert CUBE_SIDE_LENGTH == pytest.approx(0.3)
