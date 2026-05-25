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
MOVING_PLAY_ID = "Isaac-EE-Keypoint-Tracking-Franka-Moving-Play-v0"

EXPECTED_TRAIN_ENV_CFG = (
    "arm_rl.tasks.config.franka.joint_pos_env_cfg:FrankaEEKeypointTrackingEnvCfg"
)
EXPECTED_PLAY_ENV_CFG = (
    "arm_rl.tasks.config.franka.joint_pos_env_cfg:FrankaEEKeypointTrackingEnvCfg_PLAY"
)
EXPECTED_MOVING_PLAY_ENV_CFG = (
    "arm_rl.tasks.config.franka.joint_pos_env_cfg:FrankaEEKeypointMovingTrackingEnvCfg_PLAY"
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


def test_moving_play_id_is_registered(gym_registry) -> None:
    """The new moving-target keypoint play env is registered under its own ID."""
    assert MOVING_PLAY_ID in gym_registry


def test_moving_play_id_entry_points(gym_registry) -> None:
    """Moving play env points at the moving-play cfg + the shared PPO runner cfg."""
    spec = gym_registry[MOVING_PLAY_ID]
    assert spec.kwargs["env_cfg_entry_point"] == EXPECTED_MOVING_PLAY_ENV_CFG
    assert spec.kwargs["rsl_rl_cfg_entry_point"] == EXPECTED_PPO_RUNNER_CFG


def test_moving_play_env_cfg_uses_moving_keypoint_command() -> None:
    """Moving play env's robot-agnostic base swaps in ``KeypointMovingCommandsCfg``.

    The moving keypoint cmd is what gives the play env an actually-drifting
    target — without it the curriculum's ``velocity_range`` is a no-op (the
    stationary keypoint cmd has no ``vel_*`` fields).
    """
    classes = _classes("arm_rl.tasks.ee_pose_tracking_env_cfg")
    assert "KeypointMovingCommandsCfg" in classes
    assert "EEKeypointMovingTrackingEnvCfg" in classes
    assert _base_names(classes["EEKeypointMovingTrackingEnvCfg"]) == [
        "EEKeypointTrackingEnvCfg"
    ]
    # The base cfg's ``commands`` field defaults to KeypointMovingCommandsCfg().
    cls = classes["EEKeypointMovingTrackingEnvCfg"]
    annotated = [
        node
        for node in cls.body
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)
    ]
    cmd_assign = next(a for a in annotated if a.target.id == "commands")
    assert isinstance(cmd_assign.annotation, ast.Name)
    assert cmd_assign.annotation.id == "KeypointMovingCommandsCfg"


def test_moving_keypoint_commands_cfg_has_velocity_ranges() -> None:
    """The drifting cmd's ranges must expose vel_x/y/z — otherwise curriculum is a no-op."""
    src = _module_path("arm_rl.tasks.ee_pose_tracking_env_cfg").read_text()
    tree = ast.parse(src)
    cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "KeypointMovingCommandsCfg"
    )
    # Find ee_pose = mdp.KeypointPoseWithVelocityCommandCfg(...) and check the
    # ``ranges=`` kwarg's keyword list.
    for node in cls.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        t = node.targets[0]
        if not (isinstance(t, ast.Name) and t.id == "ee_pose"):
            continue
        call = node.value
        assert isinstance(call, ast.Call)
        # The cfg type matters — needs to be the velocity-aware variant.
        assert isinstance(call.func, ast.Attribute)
        assert call.func.attr == "KeypointPoseWithVelocityCommandCfg"
        # Pull the Ranges(...) constructor call out of the ``ranges=`` kwarg.
        ranges_kw = next(kw for kw in call.keywords if kw.arg == "ranges")
        assert isinstance(ranges_kw.value, ast.Call)
        range_keys = {kw.arg for kw in ranges_kw.value.keywords}
        for axis in ("vel_x", "vel_y", "vel_z"):
            assert axis in range_keys, f"KeypointMovingCommandsCfg.ranges missing {axis}"
        return
    pytest.fail("ee_pose attribute not found on KeypointMovingCommandsCfg")


def test_franka_moving_play_cfg_inherits_from_moving_base() -> None:
    """Franka moving-play cfg subclasses the robot-agnostic moving keypoint env."""
    classes = _classes("arm_rl.tasks.config.franka.joint_pos_env_cfg")
    assert "FrankaEEKeypointMovingTrackingEnvCfg_PLAY" in classes
    assert _base_names(classes["FrankaEEKeypointMovingTrackingEnvCfg_PLAY"]) == [
        "EEKeypointMovingTrackingEnvCfg"
    ]


def test_franka_moving_play_collapses_stage_steps_to_zero() -> None:
    """Moving play env forces stage 5 from step 0 so drift + unreachable both engage."""
    classes = _classes("arm_rl.tasks.config.franka.joint_pos_env_cfg")
    cls = classes["FrankaEEKeypointMovingTrackingEnvCfg_PLAY"]
    for fn in cls.body:
        if not (isinstance(fn, ast.FunctionDef) and fn.name == "__post_init__"):
            continue
        for stmt in fn.body:
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
                continue
            tgt = stmt.targets[0]
            if not (isinstance(tgt, ast.Subscript) and isinstance(tgt.slice, ast.Constant)):
                continue
            if tgt.slice.value != "stage_steps":
                continue
            assert isinstance(stmt.value, ast.Tuple)
            assert [e.value for e in stmt.value.elts if isinstance(e, ast.Constant)] == [0, 0, 0, 0]
            return
    pytest.fail("stage_steps override not found on FrankaEEKeypointMovingTrackingEnvCfg_PLAY")


def test_franka_keypoint_play_collapses_stage_steps_to_zero() -> None:
    """Play variant forces the curriculum to stage 5 (unreachable targets).

    Without this override, ``play`` would gate on
    ``env.common_step_counter`` and start at stage 1 (stationary,
    reachable-only) — eval would have to wait 1500 env steps just to see
    the orientation target turn on, and another 4500 to see any
    out-of-reach commands. AST-checking the literal keeps SimulationApp
    out of the test loop.
    """
    classes = _classes("arm_rl.tasks.config.franka.joint_pos_env_cfg")
    cls = classes["FrankaEEKeypointTrackingEnvCfg_PLAY"]

    # Locate the __post_init__ assignment:
    #     self.curriculum.pose_tracking_stage.params["stage_steps"] = (0, 0, 0, 0)
    for fn in cls.body:
        if not (isinstance(fn, ast.FunctionDef) and fn.name == "__post_init__"):
            continue
        for stmt in fn.body:
            if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1):
                continue
            tgt = stmt.targets[0]
            if not (isinstance(tgt, ast.Subscript) and isinstance(tgt.slice, ast.Constant)):
                continue
            if tgt.slice.value != "stage_steps":
                continue
            # The RHS should be a 4-tuple of zeros.
            assert isinstance(stmt.value, ast.Tuple)
            assert [e.value for e in stmt.value.elts if isinstance(e, ast.Constant)] == [0, 0, 0, 0]
            return
    pytest.fail("stage_steps override not found on FrankaEEKeypointTrackingEnvCfg_PLAY.__post_init__")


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
