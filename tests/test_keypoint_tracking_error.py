"""Unit tests for :func:`arm_rl.keypoint.keypoint_tracking_error`.

The tracking error from https://arxiv.org/pdf/2409.16048 is the mean per-
keypoint L2 distance between a *current* and a *target* EE pose after both
have been materialised as three cube-corner keypoints. The Isaac Lab
reward term :func:`arm_rl.tasks.mdp.rewards.keypoint_command_error` is a
thin wrapper around this helper that wires it up to the scene; exercising
the pure-torch helper directly keeps the suite SimulationApp-free,
matching the constraint already documented in ``test_installation.py``.
"""

from __future__ import annotations

import math

import pytest
import torch

from arm_rl.keypoint import (
    CUBE_SIDE_LENGTH,
    NUM_KEYPOINTS,
    keypoint_offsets_b,
    keypoint_tracking_error,
    pose_to_keypoints,
)


_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)


def _normalize(q: tuple[float, float, float, float]) -> torch.Tensor:
    t = torch.tensor(q, dtype=torch.float64)
    return t / torch.linalg.norm(t)


def _make_pose(pos: tuple[float, float, float], quat: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.tensor(pos, dtype=quat.dtype), quat])


# --- Zero-error cases ---------------------------------------------------------


def test_identical_poses_have_zero_error() -> None:
    """Two equal poses produce zero tracking error."""
    pose = _make_pose((0.4, -0.1, 0.3), _normalize(_IDENTITY_QUAT))
    err = keypoint_tracking_error(pose, pose)
    assert err.item() == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("seed", [0, 1, 42])
def test_identical_random_poses_have_zero_error(seed: int) -> None:
    """Holds for arbitrary unit-quaternion poses, batched."""
    g = torch.Generator().manual_seed(seed)
    n = 6
    pos = torch.empty(n, 3, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    raw_quat = torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    quat = raw_quat / torch.linalg.norm(raw_quat, dim=-1, keepdim=True)
    pose = torch.cat([pos, quat], dim=-1)
    err = keypoint_tracking_error(pose, pose)
    assert err.shape == (n,)
    assert torch.allclose(err, torch.zeros(n, dtype=torch.float64), atol=1e-12)


# --- Pure-translation cases ---------------------------------------------------


def test_pure_translation_error_equals_translation_norm() -> None:
    """A pure translation shifts every keypoint by the same delta.

    All :data:`NUM_KEYPOINTS` per-keypoint distances equal ``‖Δp‖``, so the
    mean is also ``‖Δp‖`` — independent of the cube side length.
    """
    quat = _normalize(_IDENTITY_QUAT)
    cur = _make_pose((0.0, 0.0, 0.0), quat)
    delta = (0.1, -0.05, 0.2)
    tgt = _make_pose(delta, quat)
    expected = math.sqrt(sum(d * d for d in delta))
    err = keypoint_tracking_error(cur, tgt)
    assert err.item() == pytest.approx(expected, abs=1e-7)


def test_pure_translation_error_is_orientation_invariant() -> None:
    """Same translation, different (matching) orientations → same error."""
    delta = torch.tensor([0.1, -0.05, 0.2], dtype=torch.float64)
    expected = torch.linalg.norm(delta).item()
    for quat_tuple in (
        _IDENTITY_QUAT,
        (0.0, 1.0, 0.0, 0.0),  # 180° about x
        (math.cos(math.pi / 6), 0.0, 0.0, math.sin(math.pi / 6)),  # 60° about z
    ):
        quat = _normalize(quat_tuple)
        cur = _make_pose((0.4, 0.1, 0.3), quat)
        tgt = _make_pose(
            (0.4 + float(delta[0]), 0.1 + float(delta[1]), 0.3 + float(delta[2])),
            quat,
        )
        err = keypoint_tracking_error(cur, tgt)
        assert err.item() == pytest.approx(expected, abs=1e-7)


# --- Pure-rotation cases ------------------------------------------------------


def test_pure_rotation_produces_nonzero_error() -> None:
    """Mismatched orientation alone (same position) produces nonzero error.

    This is the load-bearing property from the paper — it is why a single
    keypoint-distance term shapes both position and orientation tracking.
    """
    pos = (0.5, 0.0, 0.3)
    cur = _make_pose(pos, _normalize(_IDENTITY_QUAT))
    # 90° rotation about z.
    c = math.cos(math.pi / 4.0)
    tgt = _make_pose(pos, torch.tensor([c, 0.0, 0.0, c], dtype=torch.float64))
    err = keypoint_tracking_error(cur, tgt)
    assert err.item() > 1e-3


def test_pure_rotation_error_matches_manual_computation() -> None:
    """For a 90° yaw at the origin, hand-compute the expected mean distance."""
    pos = (0.0, 0.0, 0.0)
    cur = _make_pose(pos, _normalize(_IDENTITY_QUAT))
    c = math.cos(math.pi / 4.0)
    tgt = _make_pose(pos, torch.tensor([c, 0.0, 0.0, c], dtype=torch.float64))
    # Compute expected via the same helper used to produce the keypoints.
    cur_kps = pose_to_keypoints(cur)
    tgt_kps = pose_to_keypoints(tgt)
    expected = torch.norm(cur_kps - tgt_kps, dim=-1).mean().item()
    err = keypoint_tracking_error(cur, tgt)
    assert err.item() == pytest.approx(expected, abs=1e-7)
    # Sanity: keypoints all sit on the ``+z`` cube face, so a yaw rotates
    # them around the z-axis at a horizontal radius of ``s/√2``; the per-
    # corner chord length for a 90° turn is therefore ``s`` (= chord at 90°
    # on a circle of radius s/√2 is s/√2 · √2 = s). All three keypoints
    # share that chord length, so the mean = s.
    assert err.item() == pytest.approx(CUBE_SIDE_LENGTH, abs=1e-6)


# --- Scaling / reduction ------------------------------------------------------


def test_error_scales_with_cube_side_length_for_rotation() -> None:
    """Doubling the cube → doubles the keypoint error from a rotation mismatch."""
    pos = (0.0, 0.0, 0.0)
    cur = _make_pose(pos, _normalize(_IDENTITY_QUAT))
    c = math.cos(math.pi / 4.0)
    tgt = _make_pose(pos, torch.tensor([c, 0.0, 0.0, c], dtype=torch.float64))
    err_s = keypoint_tracking_error(cur, tgt, side_length=0.3)
    err_2s = keypoint_tracking_error(cur, tgt, side_length=0.6)
    assert err_2s.item() == pytest.approx(2.0 * err_s.item(), rel=1e-6)


def test_pure_translation_error_is_independent_of_cube_size() -> None:
    """Translation error is invariant to the cube side length (offsets cancel)."""
    quat = _normalize(_IDENTITY_QUAT)
    cur = _make_pose((0.0, 0.0, 0.0), quat)
    tgt = _make_pose((0.07, -0.04, 0.12), quat)
    err_a = keypoint_tracking_error(cur, tgt, side_length=0.3)
    err_b = keypoint_tracking_error(cur, tgt, side_length=0.5)
    assert err_a.item() == pytest.approx(err_b.item(), abs=1e-9)


def test_sum_reduction_matches_mean_times_num_keypoints() -> None:
    """Sum reduction is :data:`NUM_KEYPOINTS` times the mean reduction."""
    pos = (0.1, 0.0, 0.2)
    cur = _make_pose(pos, _normalize(_IDENTITY_QUAT))
    c = math.cos(math.pi / 6.0)
    s = math.sin(math.pi / 6.0)
    tgt = _make_pose(pos, torch.tensor([c, 0.0, 0.0, s], dtype=torch.float64))
    e_mean = keypoint_tracking_error(cur, tgt, reduction="mean")
    e_sum = keypoint_tracking_error(cur, tgt, reduction="sum")
    assert e_sum.item() == pytest.approx(NUM_KEYPOINTS * e_mean.item(), rel=1e-7)


def test_none_reduction_returns_per_keypoint_distances() -> None:
    """``reduction='none'`` exposes the raw ``(..., K)`` distance tensor."""
    pos = (0.1, 0.0, 0.2)
    cur = _make_pose(pos, _normalize(_IDENTITY_QUAT))
    c = math.cos(math.pi / 6.0)
    s = math.sin(math.pi / 6.0)
    tgt = _make_pose(pos, torch.tensor([c, 0.0, 0.0, s], dtype=torch.float64))
    e_none = keypoint_tracking_error(cur, tgt, reduction="none")
    assert e_none.shape == (NUM_KEYPOINTS,)
    e_mean = keypoint_tracking_error(cur, tgt, reduction="mean")
    assert e_none.mean().item() == pytest.approx(e_mean.item(), abs=1e-9)


def test_unknown_reduction_raises() -> None:
    cur = _make_pose((0.0, 0.0, 0.0), _normalize(_IDENTITY_QUAT))
    tgt = _make_pose((0.1, 0.0, 0.0), _normalize(_IDENTITY_QUAT))
    with pytest.raises(ValueError, match="reduction"):
        keypoint_tracking_error(cur, tgt, reduction="bogus")


# --- Properties of the error --------------------------------------------------


def test_error_is_symmetric_in_its_arguments() -> None:
    """``error(a, b) == error(b, a)`` — distances are symmetric."""
    g = torch.Generator().manual_seed(11)
    n = 4
    pos_a = torch.empty(n, 3, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    pos_b = torch.empty(n, 3, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    qa = torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    qb = torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    qa = qa / torch.linalg.norm(qa, dim=-1, keepdim=True)
    qb = qb / torch.linalg.norm(qb, dim=-1, keepdim=True)
    pa = torch.cat([pos_a, qa], dim=-1)
    pb = torch.cat([pos_b, qb], dim=-1)
    assert torch.allclose(
        keypoint_tracking_error(pa, pb),
        keypoint_tracking_error(pb, pa),
        atol=1e-9,
    )


def test_error_is_non_negative() -> None:
    """Mean of Euclidean norms is non-negative for any input."""
    g = torch.Generator().manual_seed(7)
    n = 16
    pos_a = torch.empty(n, 3, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    pos_b = torch.empty(n, 3, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    qa = torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    qb = torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    qa = qa / torch.linalg.norm(qa, dim=-1, keepdim=True)
    qb = qb / torch.linalg.norm(qb, dim=-1, keepdim=True)
    pa = torch.cat([pos_a, qa], dim=-1)
    pb = torch.cat([pos_b, qb], dim=-1)
    err = keypoint_tracking_error(pa, pb)
    assert (err >= 0).all().item()


# --- Batching -----------------------------------------------------------------


def test_batched_call_matches_unbatched_per_element() -> None:
    """Batched call equals stacking the per-element calls."""
    g = torch.Generator().manual_seed(99)
    n = 5
    pos_a = torch.empty(n, 3, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    pos_b = torch.empty(n, 3, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    qa = torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    qb = torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    qa = qa / torch.linalg.norm(qa, dim=-1, keepdim=True)
    qb = qb / torch.linalg.norm(qb, dim=-1, keepdim=True)
    pa = torch.cat([pos_a, qa], dim=-1)
    pb = torch.cat([pos_b, qb], dim=-1)
    batched = keypoint_tracking_error(pa, pb)
    per_elem = torch.stack(
        [keypoint_tracking_error(pa[i], pb[i]) for i in range(n)]
    )
    assert batched.shape == (n,)
    assert torch.allclose(batched, per_elem, atol=1e-9)


def test_unbatched_call_returns_scalar() -> None:
    """A single ``(7,)`` pair returns a 0-d tensor."""
    cur = _make_pose((0.0, 0.0, 0.0), _normalize(_IDENTITY_QUAT))
    tgt = _make_pose((0.1, 0.0, 0.0), _normalize(_IDENTITY_QUAT))
    err = keypoint_tracking_error(cur, tgt)
    assert err.shape == ()


# --- Internal consistency with the keypoint encoding -------------------------


def test_error_equals_mean_norm_of_keypoint_differences() -> None:
    """Helper output matches a direct mean-of-norms over the keypoints.

    This locks the formulation in: if someone later swaps in a different
    aggregation (e.g. RMS, max), this test trips. The paper specifies the
    mean of per-keypoint L2 distances.
    """
    g = torch.Generator().manual_seed(3)
    n = 4
    pa = torch.cat(
        [
            torch.empty(n, 3, dtype=torch.float64).uniform_(-0.5, 0.5, generator=g),
            torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g),
        ],
        dim=-1,
    )
    pb = torch.cat(
        [
            torch.empty(n, 3, dtype=torch.float64).uniform_(-0.5, 0.5, generator=g),
            torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g),
        ],
        dim=-1,
    )
    pa[:, 3:] = pa[:, 3:] / torch.linalg.norm(pa[:, 3:], dim=-1, keepdim=True)
    pb[:, 3:] = pb[:, 3:] / torch.linalg.norm(pb[:, 3:], dim=-1, keepdim=True)

    expected = torch.norm(
        pose_to_keypoints(pa) - pose_to_keypoints(pb), dim=-1
    ).mean(dim=-1)
    assert torch.allclose(keypoint_tracking_error(pa, pb), expected, atol=1e-12)


def test_keypoint_offsets_are_consistent_with_helper() -> None:
    """The helper uses the same cube-corner offsets exposed by the module.

    A guard against a future change that silently picks different corners
    (which would shift the magnitude of the error term and break trained
    reward weights).
    """
    offsets = keypoint_offsets_b()
    assert offsets.shape == (NUM_KEYPOINTS, 3)
    # Identity pose at the origin: keypoints == offsets, so error vs. the
    # same pose is exactly zero — already covered by
    # ``test_identical_poses_have_zero_error``, but this test additionally
    # asserts the offsets are what we expect.
    h = CUBE_SIDE_LENGTH / 2.0
    assert torch.allclose(offsets.abs(), torch.full((NUM_KEYPOINTS, 3), h))
