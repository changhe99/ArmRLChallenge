"""Tests for the pose-tracking curriculum on the Keypoint env cfg.

The bug these tests guard against: ``KeypointCurriculumCfg.pose_tracking_stage``
wires :func:`mdp.pose_tracking_stage_with_unreachable` onto a
:class:`KeypointPoseCommandCfg` whose ``ranges`` (a plain
:class:`UniformPoseCommandCfg.Ranges`) has no ``vel_x``/``vel_y``/``vel_z``
fields — the keypoint target is stationary. An earlier revision of
``_set_velocity_range`` blindly read ``cmd_cfg.ranges.vel_x`` and crashed on
the very first curriculum tick. We now silently skip the velocity ramp when
the command has no velocity ranges, so the same function works for both the
moving (master) and stationary (keypoint) commands.

The curriculum module is loaded via :mod:`importlib.util` so we don't drag in
``arm_rl.tasks.mdp.__init__`` (which imports ``isaaclab.envs.mdp`` and
therefore ``pxr``). The functions under test are pure Python with no Isaac
Sim dependency — duck-typed env / cmd_cfg / asset stubs are enough.
"""

from __future__ import annotations

import ast
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest


# --- Module loader ------------------------------------------------------------


def _load_curriculums():
    """Load ``arm_rl.tasks.mdp.curriculums`` without triggering the package init.

    The package ``__init__`` does ``from isaaclab.envs.mdp import *``, which
    chains through ``pxr`` and only resolves inside a live ``SimulationApp``.
    The curriculum module itself is pure-Python (collections.abc + typing),
    so we can load it directly off disk.
    """
    here = Path(__file__).resolve().parent
    src = here.parent / "src" / "arm_rl" / "tasks" / "mdp" / "curriculums.py"
    spec = importlib.util.spec_from_file_location("_arm_rl_curriculums", src)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


_curriculums = _load_curriculums()


# --- Duck-typed stubs ---------------------------------------------------------


@dataclass
class _RangesWithVel:
    """Mirrors ``UniformPoseWithVelocityCommandCfg.Ranges`` — pos + vel."""

    pos_x: tuple[float, float] = (0.0, 0.0)
    pos_y: tuple[float, float] = (0.0, 0.0)
    pos_z: tuple[float, float] = (0.0, 0.0)
    vel_x: tuple[float, float] = (0.0, 0.0)
    vel_y: tuple[float, float] = (0.0, 0.0)
    vel_z: tuple[float, float] = (0.0, 0.0)


@dataclass
class _RangesNoVel:
    """Mirrors ``KeypointPoseCommandCfg.ranges`` — pos only, no velocity fields."""

    pos_x: tuple[float, float] = (0.0, 0.0)
    pos_y: tuple[float, float] = (0.0, 0.0)
    pos_z: tuple[float, float] = (0.0, 0.0)


@dataclass
class _CmdCfg:
    ranges: Any = None


@dataclass
class _RewTermCfg:
    weight: float = 0.0


class _RewardManager:
    """Tracks set/get calls so the tests can assert weights end up correct."""

    def __init__(self) -> None:
        self._terms: dict[str, _RewTermCfg] = {}
        self.set_calls: list[tuple[str, float]] = []

    def add_term(self, name: str, weight: float = 0.0) -> None:
        self._terms[name] = _RewTermCfg(weight=weight)

    def get_term_cfg(self, name: str) -> _RewTermCfg:
        return self._terms[name]

    def set_term_cfg(self, name: str, cfg: _RewTermCfg) -> None:
        self._terms[name] = cfg
        self.set_calls.append((name, cfg.weight))


class _CommandManager:
    def __init__(self, cmd_cfg: _CmdCfg) -> None:
        self._cmd_cfg = cmd_cfg

    def get_term(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(cfg=self._cmd_cfg)


def _make_env(step: int, cmd_cfg: _CmdCfg, *, term_names=("end_effector_orientation_tracking",)):
    rm = _RewardManager()
    for n in term_names:
        rm.add_term(n, weight=0.0)
    return SimpleNamespace(
        common_step_counter=step,
        command_manager=_CommandManager(cmd_cfg),
        reward_manager=rm,
    )


# --- Common args (mirror KeypointCurriculumCfg defaults) ----------------------


REACHABLE = ((0.35, 0.65), (-0.20, 0.20), (0.15, 0.50))
UNREACHABLE = ((0.30, 0.95), (-0.45, 0.45), (-0.10, 0.85))
STAGE_STEPS = (1500, 3000, 4500, 6000)
ORIENT_W = -0.1
VEL_RANGE = (-0.05, 0.05)


def _call_stage(env, cmd_cfg) -> dict[str, float]:
    return _curriculums.pose_tracking_stage_with_unreachable(
        env=env,
        env_ids=[0],
        orientation_term_name="end_effector_orientation_tracking",
        command_name="ee_pose",
        orientation_weight=ORIENT_W,
        velocity_range=VEL_RANGE,
        reachable_pos_ranges=REACHABLE,
        unreachable_pos_ranges=UNREACHABLE,
        stage_steps=STAGE_STEPS,
    )


# --- The actual bug: keypoint cmd has no vel_x ---------------------------------


def test_keypoint_cmd_does_not_crash_on_stage_1() -> None:
    """Regression: ``_set_velocity_range`` used to AttributeError on stage 1.

    With the cfg the user added, the very first curriculum tick (step 0,
    stage 1) attempts ``cmd_cfg.ranges.vel_x = (0.0, 0.0)``, which doesn't
    exist on the keypoint command's range dataclass. The fix makes the
    velocity update a no-op when the command has no ``vel_x`` field.
    """
    cmd_cfg = _CmdCfg(ranges=_RangesNoVel(pos_x=REACHABLE[0], pos_y=REACHABLE[1], pos_z=REACHABLE[2]))
    env = _make_env(step=0, cmd_cfg=cmd_cfg)

    out = _call_stage(env, cmd_cfg)

    assert out == {"stage": 1.0}
    # No vel_x silently grown onto the ranges dataclass (don't fix the bug by
    # mutating the schema).
    assert not hasattr(cmd_cfg.ranges, "vel_x")


@pytest.mark.parametrize(
    "step,expected_stage",
    [
        (0, 1),
        (STAGE_STEPS[0] - 1, 1),
        (STAGE_STEPS[0], 2),
        (STAGE_STEPS[1] - 1, 2),
        (STAGE_STEPS[1], 3),
        (STAGE_STEPS[2] - 1, 3),
        (STAGE_STEPS[2], 4),
        (STAGE_STEPS[3] - 1, 4),
        (STAGE_STEPS[3], 5),
        (STAGE_STEPS[3] + 100_000, 5),
    ],
)
def test_keypoint_cmd_runs_for_all_stages(step: int, expected_stage: int) -> None:
    """All 5 stages execute without error on a no-velocity command."""
    cmd_cfg = _CmdCfg(ranges=_RangesNoVel(pos_x=REACHABLE[0], pos_y=REACHABLE[1], pos_z=REACHABLE[2]))
    env = _make_env(step=step, cmd_cfg=cmd_cfg)

    out = _call_stage(env, cmd_cfg)

    assert out == {"stage": float(expected_stage)}


@pytest.mark.parametrize(
    "step,expected_pos",
    [
        (0, REACHABLE),
        (STAGE_STEPS[0], REACHABLE),
        (STAGE_STEPS[1], REACHABLE),
        (STAGE_STEPS[2], REACHABLE),
        (STAGE_STEPS[3], UNREACHABLE),
    ],
)
def test_keypoint_cmd_position_ranges_track_stages(step, expected_pos) -> None:
    """Position ranges narrow to ``reachable`` in stages 1-4 and widen at stage 5."""
    cmd_cfg = _CmdCfg(ranges=_RangesNoVel())
    env = _make_env(step=step, cmd_cfg=cmd_cfg)

    _call_stage(env, cmd_cfg)

    assert (cmd_cfg.ranges.pos_x, cmd_cfg.ranges.pos_y, cmd_cfg.ranges.pos_z) == expected_pos


@pytest.mark.parametrize(
    "step,expected_weight",
    [
        (0, 0.0),                    # stage 1: orient off
        (STAGE_STEPS[0], ORIENT_W),  # stage 2: orient on
        (STAGE_STEPS[1], 0.0),       # stage 3: orient off
        (STAGE_STEPS[2], ORIENT_W),  # stage 4: orient on
        (STAGE_STEPS[3], ORIENT_W),  # stage 5: orient on
    ],
)
def test_keypoint_cmd_orientation_weight_tracks_stages(step, expected_weight) -> None:
    """Orientation reward weight toggles between 0 and ``orientation_weight``."""
    cmd_cfg = _CmdCfg(ranges=_RangesNoVel())
    env = _make_env(step=step, cmd_cfg=cmd_cfg)

    _call_stage(env, cmd_cfg)

    assert env.reward_manager.get_term_cfg("end_effector_orientation_tracking").weight == expected_weight


# --- Velocity ramp on a command that DOES support velocity --------------------


@pytest.mark.parametrize(
    "step,expected_vel",
    [
        (0, (0.0, 0.0)),                  # stage 1: stationary
        (STAGE_STEPS[0], (0.0, 0.0)),     # stage 2: stationary
        (STAGE_STEPS[1], VEL_RANGE),      # stage 3: moving
        (STAGE_STEPS[2], VEL_RANGE),      # stage 4: moving
        (STAGE_STEPS[3], VEL_RANGE),      # stage 5: moving + unreachable
    ],
)
def test_velocity_ramp_still_applies_to_moving_command(step, expected_vel) -> None:
    """Fix preserves the original behaviour for commands that DO have vel_x."""
    cmd_cfg = _CmdCfg(ranges=_RangesWithVel())
    env = _make_env(step=step, cmd_cfg=cmd_cfg)

    _call_stage(env, cmd_cfg)

    assert cmd_cfg.ranges.vel_x == expected_vel
    assert cmd_cfg.ranges.vel_y == expected_vel
    assert cmd_cfg.ranges.vel_z == expected_vel


# --- Direct unit tests on the velocity helper ---------------------------------


def test_set_velocity_range_no_op_when_vel_x_absent() -> None:
    """``_set_velocity_range`` must not raise when the ranges have no vel_x."""
    cmd_cfg = _CmdCfg(ranges=_RangesNoVel())

    _curriculums._set_velocity_range(cmd_cfg, (-0.1, 0.1))

    # The dataclass must not have grown a vel_x attribute as a side effect.
    assert not hasattr(cmd_cfg.ranges, "vel_x")


def test_set_velocity_range_mutates_in_place_when_vel_x_present() -> None:
    cmd_cfg = _CmdCfg(ranges=_RangesWithVel())

    _curriculums._set_velocity_range(cmd_cfg, (-0.1, 0.1))

    assert cmd_cfg.ranges.vel_x == (-0.1, 0.1)
    assert cmd_cfg.ranges.vel_y == (-0.1, 0.1)
    assert cmd_cfg.ranges.vel_z == (-0.1, 0.1)


def test_set_velocity_range_skips_write_when_unchanged() -> None:
    """The guard avoids unnecessary mutation — a paranoia check on the helper.

    Wrap the ranges dataclass with a __setattr__ that records writes, then
    call with the same tuple already in place and assert no write happened.
    """
    writes: list[str] = []

    class _Tracked(_RangesWithVel):
        def __setattr__(self, name, value):
            writes.append(name)
            object.__setattr__(self, name, value)

    cmd_cfg = _CmdCfg(ranges=_Tracked(vel_x=(0.0, 0.0), vel_y=(0.0, 0.0), vel_z=(0.0, 0.0)))
    writes.clear()

    _curriculums._set_velocity_range(cmd_cfg, (0.0, 0.0))

    assert writes == []


# --- AST: KeypointCurriculumCfg is wired to the right curriculum function -----


_CFG_SRC = Path(__file__).resolve().parent.parent / "src" / "arm_rl" / "tasks" / "ee_pose_tracking_env_cfg.py"


def _keypoint_curriculum_class() -> ast.ClassDef:
    tree = ast.parse(_CFG_SRC.read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "KeypointCurriculumCfg":
            return node
    pytest.fail("KeypointCurriculumCfg not found in ee_pose_tracking_env_cfg.py")


def _curr_term_kwargs(cls: ast.ClassDef, attr_name: str) -> dict[str, ast.AST]:
    """Return the keyword args of a ``CurrTerm(...)`` assignment in ``cls``."""
    for node in cls.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1):
            continue
        t = node.targets[0]
        if not (isinstance(t, ast.Name) and t.id == attr_name):
            continue
        call = node.value
        assert isinstance(call, ast.Call), f"{attr_name} should be a CurrTerm(...) call"
        return {kw.arg: kw.value for kw in call.keywords}
    pytest.fail(f"{attr_name} not found on KeypointCurriculumCfg")


def test_keypoint_curriculum_has_pose_tracking_stage() -> None:
    cls = _keypoint_curriculum_class()
    kwargs = _curr_term_kwargs(cls, "pose_tracking_stage")

    func = kwargs["func"]
    assert isinstance(func, ast.Attribute)
    assert func.attr == "pose_tracking_stage_with_unreachable"


def test_keypoint_pose_tracking_stage_passes_required_params() -> None:
    """All params the curriculum function expects are present on the cfg."""
    cls = _keypoint_curriculum_class()
    kwargs = _curr_term_kwargs(cls, "pose_tracking_stage")

    params_dict = kwargs["params"]
    assert isinstance(params_dict, ast.Dict)
    keys = {k.value for k in params_dict.keys if isinstance(k, ast.Constant)}

    expected = {
        "orientation_term_name",
        "command_name",
        "orientation_weight",
        "velocity_range",
        "reachable_pos_ranges",
        "unreachable_pos_ranges",
        "stage_steps",
    }
    missing = expected - keys
    assert not missing, f"pose_tracking_stage params missing: {missing}"


def test_keypoint_pose_tracking_stage_targets_inherited_orient_reward() -> None:
    """The orientation term name must exist on the inherited RewardsCfg.

    ``EEKeypointTrackingEnvCfg`` inherits ``rewards: RewardsCfg`` from
    ``EEPoseTrackingEnvCfg`` (it does *not* swap in ``KeypointRewardCfg``),
    so ``end_effector_orientation_tracking`` is the only correct target. If
    a future refactor swaps the rewards class, this test fires before the
    curriculum starts silently failing in ``_set_orientation_weight``.
    """
    cls = _keypoint_curriculum_class()
    kwargs = _curr_term_kwargs(cls, "pose_tracking_stage")
    params_dict = kwargs["params"]
    for k, v in zip(params_dict.keys, params_dict.values):
        if isinstance(k, ast.Constant) and k.value == "orientation_term_name":
            assert isinstance(v, ast.Constant)
            assert v.value == "end_effector_orientation_tracking"
            break
    else:
        pytest.fail("orientation_term_name key not found")

    # And the rewards class still defines that attribute.
    tree = ast.parse(_CFG_SRC.read_text())
    rewards_cls = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RewardsCfg"
    )
    rew_attrs = {
        t.id
        for node in rewards_cls.body
        if isinstance(node, ast.Assign)
        for t in node.targets
        if isinstance(t, ast.Name)
    }
    assert "end_effector_orientation_tracking" in rew_attrs
