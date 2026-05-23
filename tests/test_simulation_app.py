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
