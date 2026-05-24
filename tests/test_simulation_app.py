"""Manual test: launch Isaac Sim's ``SimulationApp`` headless.

This test is **not** run by default — it is gated behind the ``simulation``
pytest marker (see ``pyproject.toml``) because it:

* boots the full Omniverse / RTX runtime,
* needs a working GPU + driver stack,
* takes tens of seconds to start and shut down,
* cannot run concurrently with another ``SimulationApp`` in the same process.

Run it explicitly when you want to verify the end-to-end Isaac Sim install:

    .venv/bin/python -m pytest -m simulation -s

The fixture launches via Isaac Lab's :class:`AppLauncher` with
``rendering_mode="performance"`` to use the lightest RTX preset — this
trims renderer startup cost and helps on machines where the heavier RTX
plugins are unstable. Passing this test proves that ``pxr`` and the
``isaaclab`` modules (which import ``pxr`` at module load time) come up
successfully — i.e. the framework is ready for env construction and RL
training.
"""

from __future__ import annotations

import importlib
import sys

import pytest

pytestmark = pytest.mark.simulation


@pytest.fixture(scope="module")
def simulation_app():
    """Boot SimulationApp headless once, tear it down at the end of the module.

    Uses Isaac Lab's :class:`AppLauncher` rather than ``SimulationApp`` directly
    so we can pass ``rendering_mode="performance"`` — the lightest of the three
    RTX presets (``performance`` / ``balanced`` / ``quality``). This trims the
    renderer's startup cost and avoids some of the heavier RTX plugins, which
    matters for both speed and stability on lower-end GPUs.

    ``sys.argv`` is temporarily stripped while the launcher runs because the
    underlying ``omni.kit.app`` plugin parses ``sys.argv`` itself and segfaults
    on pytest-style flags such as ``-m simulation``.
    """
    from isaaclab.app import AppLauncher

    saved_argv = sys.argv
    sys.argv = sys.argv[:1]
    try:
        launcher = AppLauncher(headless=True, rendering_mode="performance")
    finally:
        sys.argv = saved_argv

    app = launcher.app
    try:
        yield app
    finally:
        app.close()


def test_simulation_app_starts(simulation_app) -> None:
    """SimulationApp came up and exposes the running-app handle."""
    assert simulation_app is not None
    # `is_running()` is the public health check exposed by SimulationApp.
    assert simulation_app.is_running(), "SimulationApp reported is_running() == False"


def test_pxr_importable_after_launch(simulation_app) -> None:
    """``pxr`` is only available after SimulationApp has loaded the USD runtime."""
    from pxr import Usd, UsdGeom  # noqa: F401  — import-time check is the assertion

    stage = Usd.Stage.CreateInMemory()
    assert stage is not None
    UsdGeom.Xform.Define(stage, "/World")
    assert stage.GetPrimAtPath("/World").IsValid()


def test_isaaclab_importable_after_launch(simulation_app) -> None:
    """isaaclab modules can be imported once Isaac Sim is running."""
    isaaclab = importlib.import_module("isaaclab")
    importlib.import_module("isaaclab.envs")
    importlib.import_module("isaaclab_tasks")
    assert isaaclab.__version__


def test_ee_pose_tracking_env_cfg_constructs(simulation_app) -> None:
    """The robot-agnostic EE pose tracking cfg dataclass instantiates cleanly.

    The robot, arm action, end-effector body and pitch range are intentionally
    ``MISSING`` — this test only validates that the config tree itself is
    well-formed (managers, terms, scene). A robot-specific subclass fills in
    the MISSING fields before passing the cfg to ``ManagerBasedRLEnv``.
    """
    from arm_rl.tasks.ee_pose_tracking_env_cfg import EEPoseTrackingEnvCfg

    cfg = EEPoseTrackingEnvCfg()
    # Scene sized as documented.
    assert cfg.scene.num_envs == 4096
    assert cfg.scene.env_spacing == 2.5
    # Episode + sim cadence resolved by __post_init__.
    assert cfg.decimation == 2
    assert cfg.episode_length_s == 12.0
    assert cfg.sim.dt == pytest.approx(1.0 / 60.0)
    assert cfg.sim.render_interval == cfg.decimation
    # MDP wiring is in place.
    assert cfg.commands.ee_pose.asset_name == "robot"
    assert cfg.rewards.end_effector_position_tracking.weight < 0
    assert cfg.rewards.end_effector_position_tracking_fine_grained.weight > 0
    assert "policy" in cfg.observations.__dict__


def test_franka_ee_pose_tracking_env_cfg_fills_all_missing(simulation_app) -> None:
    """The Franka joint-position subclass resolves every base-class MISSING field."""
    from dataclasses import MISSING

    from arm_rl.tasks.config.franka.joint_pos_env_cfg import FrankaEEPoseTrackingEnvCfg

    cfg = FrankaEEPoseTrackingEnvCfg()

    # All five fields the base config leaves MISSING are now bound.
    assert cfg.scene.robot is not MISSING
    assert cfg.actions.arm_action is not MISSING
    assert cfg.commands.ee_pose.body_name == "panda_hand"
    assert cfg.commands.ee_pose.ranges.pitch is not MISSING
    for term_name in (
        "end_effector_position_tracking",
        "end_effector_position_tracking_fine_grained",
        "end_effector_orientation_tracking",
    ):
        body_names = getattr(cfg.rewards, term_name).params["asset_cfg"].body_names
        assert body_names == ["panda_hand"], f"{term_name} should target panda_hand, got {body_names}"

    # Robot is the standard-PD Franka variant (disable_gravity=False is the marker —
    # FRANKA_PANDA_HIGH_PD_CFG overrides this to True).
    assert cfg.scene.robot.spawn.rigid_props.disable_gravity is False
    # Action is joint-position over the seven arm joints.
    assert cfg.actions.arm_action.joint_names == ["panda_joint.*"]


def test_franka_ee_pose_tracking_ppo_runner_cfg(simulation_app) -> None:
    """The PPO runner cfg dataclass instantiates and exposes the expected wiring."""
    from arm_rl.tasks.config.franka.agents.rsl_rl_ppo_cfg import FrankaEEPoseTrackingPPORunnerCfg

    cfg = FrankaEEPoseTrackingPPORunnerCfg()
    # Runner basics.
    assert cfg.experiment_name == "franka_ee_pose_tracking"
    assert cfg.num_steps_per_env == 24
    assert cfg.max_iterations == 1000
    assert cfg.save_interval == 50
    # Policy + algorithm sub-cfgs got constructed.
    assert cfg.policy.actor_hidden_dims == [64, 64]
    assert cfg.policy.critic_hidden_dims == [64, 64]
    assert cfg.policy.activation == "elu"
    assert cfg.algorithm.schedule == "adaptive"
    assert cfg.algorithm.learning_rate == pytest.approx(1.0e-3)
    assert 0.0 < cfg.algorithm.clip_param < 1.0


# ---------------------------------------------------------------------------
# Settling-window tracking-reward tests
# ---------------------------------------------------------------------------
# These exercise the per-env masking in
# :func:`arm_rl.tasks.mdp.rewards._settling_mask` via its three public
# consumers. They stub out the env / asset / command-manager with
# ``SimpleNamespace`` because the reward functions only read a small,
# duck-typed slice of those interfaces (``env.scene[name]``,
# ``env.command_manager.get_command/get_term``, asset ``.data``).
#
# The tests live under the ``simulation`` marker because importing
# ``arm_rl.tasks.mdp.rewards`` transitively pulls in ``isaaclab.utils`` which
# imports ``pxr`` at module load — so SimulationApp has to be up first.


def _build_mock_env(
    time_left_values,
    *,
    body_pos=(1.0, 0.0, 0.0),
    body_quat=(1.0, 0.0, 0.0, 0.0),
    target_pos_b=(0.0, 0.0, 0.0),
    target_quat_b=(1.0, 0.0, 0.0, 0.0),
):
    """Build a minimal duck-typed env for the settling reward tests.

    * Root is at the world origin with identity orientation, so the base
      frame and world frame coincide — ``target_pos_b`` and ``target_quat_b``
      land in world unchanged.
    * One body (index 0) on the asset, posed at ``body_pos`` / ``body_quat``.
    * Per-env ``time_left`` driven by the input list.
    """
    import torch
    from types import SimpleNamespace

    num_envs = len(time_left_values)
    device = "cpu"

    root_pos_w = torch.zeros(num_envs, 3, device=device)
    root_quat_w = torch.zeros(num_envs, 4, device=device)
    root_quat_w[:, 0] = 1.0  # identity (w, x, y, z)

    body_pos_w = torch.tensor(body_pos, device=device).expand(num_envs, 1, 3).clone()
    body_quat_w = torch.tensor(body_quat, device=device).expand(num_envs, 1, 4).clone()

    robot = SimpleNamespace(
        data=SimpleNamespace(
            root_pos_w=root_pos_w,
            root_quat_w=root_quat_w,
            body_pos_w=body_pos_w,
            body_quat_w=body_quat_w,
        )
    )

    command = torch.zeros(num_envs, 7, device=device)
    command[:, :3] = torch.tensor(target_pos_b, device=device)
    command[:, 3:7] = torch.tensor(target_quat_b, device=device)

    time_left = torch.tensor(time_left_values, device=device, dtype=torch.float32)
    cmd_term = SimpleNamespace(time_left=time_left, command=command)
    command_manager = SimpleNamespace(
        get_term=lambda name: cmd_term,
        get_command=lambda name: command,
    )
    asset_cfg = SimpleNamespace(name="robot", body_ids=[0])
    env = SimpleNamespace(scene={"robot": robot}, command_manager=command_manager)
    return env, asset_cfg


def test_position_settling_masks_outside_window(simulation_app) -> None:
    """Position tracking error is multiplied by 1 inside the window, 0 outside.

    With ``settle_window=2.0`` and ``time_left=[3.0, 2.0, 1.0, 0.5]``, the
    mask is ``[False, True, True, True]``. Compare against the un-gated
    function to make sure the only change is the mask.
    """
    import torch

    from arm_rl.tasks.mdp.rewards import position_command_error, position_command_error_settling

    env, asset_cfg = _build_mock_env([3.0, 2.0, 1.0, 0.5])

    base = position_command_error(env, "ee_pose", asset_cfg)
    expected = base * torch.tensor([0.0, 1.0, 1.0, 1.0])
    result = position_command_error_settling(env, "ee_pose", asset_cfg, settle_window=2.0)

    # Sanity: the base error itself must be the EE-to-target distance (1 m).
    assert torch.allclose(base, torch.ones(4))
    assert torch.allclose(result, expected)
    # And the masked-out env truly is zero (catches a subtle bug where the
    # mask is applied but to the wrong axis / broadcasted incorrectly).
    assert result[0].item() == 0.0


def test_position_tanh_settling_masks_outside_window(simulation_app) -> None:
    """The tanh shaping variant respects the same per-env mask."""
    import torch

    from arm_rl.tasks.mdp.rewards import (
        position_command_error_tanh,
        position_command_error_tanh_settling,
    )

    env, asset_cfg = _build_mock_env([10.0, 1.99, 1.0, 0.0])

    base_tanh = position_command_error_tanh(env, std=0.1, command_name="ee_pose", asset_cfg=asset_cfg)
    expected = base_tanh * torch.tensor([0.0, 1.0, 1.0, 1.0])
    result = position_command_error_tanh_settling(
        env, std=0.1, command_name="ee_pose", asset_cfg=asset_cfg, settle_window=2.0
    )

    assert torch.allclose(result, expected)


def test_orientation_settling_masks_outside_window(simulation_app) -> None:
    """Orientation error is gated by the same window as position error.

    Body orientation is set to a 90° rotation about z so the base error is a
    known non-zero ``pi/2`` radians (target is identity). Only the env whose
    ``time_left`` is inside ``settle_window=1.0`` should be credited.
    """
    import math

    import torch

    from arm_rl.tasks.mdp.rewards import orientation_command_error, orientation_command_error_settling

    sqrt2_over_2 = math.sqrt(2.0) / 2.0
    env, asset_cfg = _build_mock_env(
        [5.0, 3.0, 2.0, 0.5],
        body_quat=(sqrt2_over_2, 0.0, 0.0, sqrt2_over_2),  # 90° about world z
    )

    base = orientation_command_error(env, "ee_pose", asset_cfg)
    # The base error magnitude is pi/2 for every env (geometry is identical
    # across envs; only ``time_left`` differs).
    assert torch.allclose(base, torch.full((4,), math.pi / 2), atol=1e-5)

    result = orientation_command_error_settling(env, "ee_pose", asset_cfg, settle_window=1.0)
    expected = base * torch.tensor([0.0, 0.0, 0.0, 1.0])
    assert torch.allclose(result, expected, atol=1e-5)


def test_settling_window_boundary_is_inclusive(simulation_app) -> None:
    """``time_left == settle_window`` is treated as inside the window.

    The mask uses ``<=``, so the transition step where ``time_left`` hits the
    threshold exactly should already credit the reward.
    """
    import torch

    from arm_rl.tasks.mdp.rewards import position_command_error_settling

    env, asset_cfg = _build_mock_env([2.0, 2.0, 2.0])
    result = position_command_error_settling(env, "ee_pose", asset_cfg, settle_window=2.0)
    # Base error is 1 m for every env; all should be credited.
    assert torch.allclose(result, torch.ones(3))


def test_settling_window_zero_silences_all_envs(simulation_app) -> None:
    """``settle_window=0`` zeroes out every env unless ``time_left`` already hit 0.

    Sanity check on the parameterisation: passing the smallest possible
    window should match the un-gated reward only on the (rare) tick where the
    timer is exactly at zero, and produce 0 everywhere else.
    """
    import torch

    from arm_rl.tasks.mdp.rewards import position_command_error_settling

    env, asset_cfg = _build_mock_env([1.0, 0.5, 0.0, 0.0])
    result = position_command_error_settling(env, "ee_pose", asset_cfg, settle_window=0.0)
    expected = torch.tensor([0.0, 0.0, 1.0, 1.0])  # only time_left == 0 envs
    assert torch.allclose(result, expected)
