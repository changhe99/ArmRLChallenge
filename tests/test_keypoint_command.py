"""Unit tests for the keypoint pose representation.

These tests exercise :mod:`arm_rl.keypoint` directly — the pure-torch
helper module that backs :class:`arm_rl.tasks.mdp.KeypointPoseCommand`.
Going through the helpers (rather than the full command term) keeps the
suite runnable without ``SimulationApp`` / ``pxr``, which the existing
``tests/test_installation.py`` already documents as a hard constraint.
"""

from __future__ import annotations

import math

import pytest
import torch

from arm_rl.keypoint import (
    CUBE_SIDE_LENGTH,
    NUM_KEYPOINTS,
    _matrix_to_quat,
    keypoint_offsets_b,
    keypoints_to_pose,
    pose_to_keypoints,
)


# Common (w, x, y, z) quaternions used across cases. ``w_only`` is identity;
# ``xyz`` are 180° rotations around each principal axis; ``mixed`` is a
# numerically arbitrary unit quaternion.
_IDENTITY_QUAT = (1.0, 0.0, 0.0, 0.0)
_ROT_X_180 = (0.0, 1.0, 0.0, 0.0)
_ROT_Y_180 = (0.0, 0.0, 1.0, 0.0)
_ROT_Z_180 = (0.0, 0.0, 0.0, 1.0)


def _normalize(q: tuple[float, float, float, float]) -> torch.Tensor:
    t = torch.tensor(q, dtype=torch.float64)
    return t / torch.linalg.norm(t)


def _make_pose(pos: tuple[float, float, float], quat: torch.Tensor) -> torch.Tensor:
    return torch.cat([torch.tensor(pos, dtype=quat.dtype), quat])


def test_cube_side_length_matches_paper() -> None:
    """The paper fixes the cube side length to 0.3 m."""
    assert CUBE_SIDE_LENGTH == pytest.approx(0.3)


def test_num_keypoints_is_three() -> None:
    """Three is the minimum non-degenerate count for a 6-DoF pose."""
    assert NUM_KEYPOINTS == 3


def test_offsets_lie_on_cube_corners() -> None:
    """Each of the 3 offsets is at ``±s/2`` on every axis (a cube corner)."""
    offsets = keypoint_offsets_b(side_length=0.3)
    h = 0.15
    assert offsets.shape == (3, 3)
    assert torch.allclose(offsets.abs(), torch.full((3, 3), h))


def test_offsets_are_non_collinear() -> None:
    """The chosen triple must span a plane — otherwise rotation is not pinned."""
    offsets = keypoint_offsets_b(side_length=0.3)
    edge_a = offsets[1] - offsets[0]
    edge_b = offsets[2] - offsets[0]
    cross = torch.cross(edge_a, edge_b, dim=-1)
    assert torch.linalg.norm(cross) > 1e-6


def test_offset_edges_match_cube_side() -> None:
    """``k0–k1`` and ``k0–k2`` are both cube edges of length ``s``."""
    s = 0.3
    offsets = keypoint_offsets_b(side_length=s)
    assert torch.linalg.norm(offsets[0] - offsets[1]).item() == pytest.approx(s)
    assert torch.linalg.norm(offsets[0] - offsets[2]).item() == pytest.approx(s)
    # k1–k2 is a face diagonal (two perpendicular edges away).
    assert torch.linalg.norm(offsets[1] - offsets[2]).item() == pytest.approx(
        s * math.sqrt(2.0)
    )


def test_identity_pose_returns_body_offsets() -> None:
    """At identity pose, keypoints equal the body-frame offsets."""
    pose = _make_pose((0.0, 0.0, 0.0), _normalize(_IDENTITY_QUAT))
    kps = pose_to_keypoints(pose)
    assert torch.allclose(kps, keypoint_offsets_b(dtype=pose.dtype), atol=1e-6)


def test_translation_only_shifts_all_keypoints_equally() -> None:
    """A pure translation moves all 3 keypoints by the same offset."""
    quat = _normalize(_IDENTITY_QUAT)
    pose_a = _make_pose((0.0, 0.0, 0.0), quat)
    pose_b = _make_pose((1.0, -2.0, 3.5), quat)
    delta = (pose_b[:3] - pose_a[:3]).unsqueeze(0)  # (1, 3)
    kps_a = pose_to_keypoints(pose_a)
    kps_b = pose_to_keypoints(pose_b)
    assert torch.allclose(kps_b - kps_a, delta.expand_as(kps_a), atol=1e-6)


def test_rotation_preserves_pairwise_distances() -> None:
    """Pairwise keypoint distances are rotation-invariant (rigid cube)."""
    s = CUBE_SIDE_LENGTH
    expected = torch.tensor(
        [
            [0.0, s, s],
            [s, 0.0, s * math.sqrt(2.0)],
            [s, s * math.sqrt(2.0), 0.0],
        ],
        dtype=torch.float64,
    )
    for quat_tuple in (_IDENTITY_QUAT, _ROT_X_180, _ROT_Y_180, _ROT_Z_180):
        pose = _make_pose((0.4, 0.1, 0.25), _normalize(quat_tuple))
        kps = pose_to_keypoints(pose)
        dists = torch.cdist(kps, kps)
        assert torch.allclose(dists, expected, atol=1e-6)


def test_rotation_about_z_rotates_keypoints_around_position() -> None:
    """A 90° yaw maps body ``+x`` → world ``+y`` etc., so offsets rotate too."""
    # 90° about z: quaternion (cos(45°), 0, 0, sin(45°)).
    c = math.cos(math.pi / 4.0)
    pose = _make_pose((0.0, 0.0, 0.0), torch.tensor([c, 0.0, 0.0, c], dtype=torch.float64))
    kps = pose_to_keypoints(pose)
    h = CUBE_SIDE_LENGTH / 2.0
    # Body offsets (+h, +h, +h), (-h, +h, +h), (+h, -h, +h) rotated +90° about z
    # become (-h, +h, +h), (-h, -h, +h), (+h, +h, +h).
    expected = torch.tensor(
        [[-h, h, h], [-h, -h, h], [h, h, h]], dtype=torch.float64
    )
    assert torch.allclose(kps, expected, atol=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 7, 42])
def test_pose_round_trip_recovers_input(seed: int) -> None:
    """``keypoints_to_pose ∘ pose_to_keypoints`` is the identity on valid poses."""
    g = torch.Generator().manual_seed(seed)
    n = 8
    pos = torch.empty(n, 3, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    raw_quat = torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    quat = raw_quat / torch.linalg.norm(raw_quat, dim=-1, keepdim=True)
    # Canonicalise input quat to w >= 0 so the comparison is sign-aware.
    quat = torch.where(quat[..., :1] < 0, -quat, quat)
    pose = torch.cat([pos, quat], dim=-1)

    kps = pose_to_keypoints(pose)
    pose_rec = keypoints_to_pose(kps)

    assert torch.allclose(pose_rec[:, :3], pose[:, :3], atol=1e-6)
    assert torch.allclose(pose_rec[:, 3:], pose[:, 3:], atol=1e-6)


def test_pose_to_keypoints_batched_matches_unbatched() -> None:
    """Batched call equals stacking the per-element calls — broadcasting check."""
    g = torch.Generator().manual_seed(123)
    n = 5
    pos = torch.empty(n, 3, dtype=torch.float64).uniform_(-0.5, 0.5, generator=g)
    raw_quat = torch.empty(n, 4, dtype=torch.float64).uniform_(-1.0, 1.0, generator=g)
    quat = raw_quat / torch.linalg.norm(raw_quat, dim=-1, keepdim=True)
    pose = torch.cat([pos, quat], dim=-1)

    batched = pose_to_keypoints(pose)
    per_env = torch.stack([pose_to_keypoints(pose[i]) for i in range(n)])
    assert torch.allclose(batched, per_env, atol=1e-9)


def test_pose_to_keypoints_unbatched_shape() -> None:
    """A single un-batched pose yields a ``(NUM_KEYPOINTS, 3)`` tensor."""
    pose = _make_pose((0.1, 0.2, 0.3), _normalize(_IDENTITY_QUAT))
    kps = pose_to_keypoints(pose)
    assert kps.shape == (NUM_KEYPOINTS, 3)


def test_matrix_to_quat_round_trip_via_identity() -> None:
    """Sanity check on the helper used by ``keypoints_to_pose``."""
    eye = torch.eye(3, dtype=torch.float64)
    q = _matrix_to_quat(eye)
    assert torch.allclose(q, torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64))
