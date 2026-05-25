"""Keypoint representation of an end-effector pose.

A pose ``(position, orientation)`` is encoded as three vertices of a cube
centred on ``position`` and aligned with ``orientation``. While 8 corners
fully describe the cube, three non-collinear vertices are enough to
uniquely recover both position and orientation — this matches the
formulation in https://arxiv.org/pdf/2409.16048.

This module is intentionally dependency-free (torch only) so it can be
unit-tested without launching ``SimulationApp``. The class wrapper that
plugs the representation into Isaac Lab's command pipeline lives in
:mod:`arm_rl.tasks.mdp.commands`.
"""

from __future__ import annotations

import torch

# Side length of the keypoint cube (m). Fixed by the paper.
CUBE_SIDE_LENGTH: float = 0.3

# Number of keypoints used to represent a pose. Three is the minimum
# non-degenerate count: two corners only define a line (rotation about
# that line stays unresolved), three non-collinear corners pin down all
# six pose DoF.
NUM_KEYPOINTS: int = 3


def keypoint_offsets_b(
    side_length: float = CUBE_SIDE_LENGTH,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """The three cube-vertex offsets in the end-effector body frame.

    The chosen triple shares the ``+z`` face and forms a right angle at
    the ``(+x, +y, +z)`` corner: ``k0 - k1`` is along the body ``+x``
    axis (length ``s``) and ``k0 - k2`` is along the body ``+y`` axis,
    so the body frame is recoverable from the three world-frame points
    via two subtractions and a cross product.

    Returns:
        Tensor of shape ``(3, 3)``: rows are ``k0, k1, k2``.
    """
    h = side_length / 2.0
    return torch.tensor(
        [
            [h, h, h],
            [-h, h, h],
            [h, -h, h],
        ],
        device=device,
        dtype=dtype,
    )


def _quat_apply(quat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate ``vec`` by ``quat`` — matches ``isaaclab.utils.math.quat_apply``.

    Inlined to keep this module independent of Isaac Lab so the tests can
    run without ``SimulationApp``. Quaternion convention is Hamilton with
    real part first: ``(w, x, y, z)``.
    """
    xyz = quat[..., 1:]
    t = torch.cross(xyz, vec, dim=-1) * 2.0
    return vec + quat[..., 0:1] * t + torch.cross(xyz, t, dim=-1)


def pose_to_keypoints(
    pose: torch.Tensor, side_length: float = CUBE_SIDE_LENGTH
) -> torch.Tensor:
    """Convert ``(position, quaternion)`` poses to cube-vertex keypoints.

    Args:
        pose: Shape ``(..., 7)`` — ``(x, y, z, qw, qx, qy, qz)``.
        side_length: Cube side length in metres.

    Returns:
        Tensor of shape ``(..., NUM_KEYPOINTS, 3)`` with the three
        keypoints expressed in the same frame as ``pose``.
    """
    pos = pose[..., :3]
    quat = pose[..., 3:]
    offsets = keypoint_offsets_b(side_length, device=pose.device, dtype=pose.dtype)
    # Broadcast offsets across the batch and rotate each row by the pose quat.
    # ``_quat_apply`` uses ``torch.cross``, which historically required
    # matching shapes, so explicitly expand both args to ``(..., 3, 3)``.
    batch_shape = pose.shape[:-1]
    for _ in range(len(batch_shape)):
        offsets = offsets.unsqueeze(0)
    offsets_b = offsets.expand(*batch_shape, NUM_KEYPOINTS, 3)
    quat_exp = quat.unsqueeze(-2).expand(*batch_shape, NUM_KEYPOINTS, 4)
    rotated = _quat_apply(quat_exp, offsets_b)
    return pos.unsqueeze(-2) + rotated


def keypoint_tracking_error(
    current_pose: torch.Tensor,
    target_pose: torch.Tensor,
    side_length: float = CUBE_SIDE_LENGTH,
    reduction: str = "mean",
) -> torch.Tensor:
    """Per-keypoint L2 tracking error between two ``(pos, quat)`` poses.

    Implements the keypoint tracking error from
    https://arxiv.org/pdf/2409.16048 (Portela et al. 2024): the two poses
    are each materialised as :data:`NUM_KEYPOINTS` cube-corner keypoints
    via :func:`pose_to_keypoints`, and the error is the (mean / sum) of
    per-keypoint Euclidean distances in the shared frame.

    Because the keypoints sit off the pose origin, a pure rotation
    mismatch between ``current_pose`` and ``target_pose`` shows up as
    *position* error at the corners — so a single positive scalar
    captures both translation and orientation deviation. This is what
    lets the paper drop the explicit quaternion-error term.

    Args:
        current_pose: Shape ``(..., 7)`` — current EE pose ``(x, y, z, qw, qx, qy, qz)``.
        target_pose: Shape ``(..., 7)`` — commanded EE pose, same frame
            and layout as ``current_pose``.
        side_length: Cube side length in metres. Must match the cube
            used by the corresponding command term so the same physical
            keypoints are compared.
        reduction: ``"mean"`` (default) or ``"sum"`` over the
            :data:`NUM_KEYPOINTS` keypoints. ``"none"`` returns the raw
            per-keypoint distances with shape ``(..., NUM_KEYPOINTS)``.

    Returns:
        For ``reduction="mean"`` / ``"sum"``: tensor of shape ``(...,)``
        with the per-pose aggregated error in metres.
        For ``reduction="none"``: tensor of shape ``(..., NUM_KEYPOINTS)``.
    """
    cur_kps = pose_to_keypoints(current_pose, side_length)
    tgt_kps = pose_to_keypoints(target_pose, side_length)
    per_kp = torch.norm(cur_kps - tgt_kps, dim=-1)
    if reduction == "mean":
        return per_kp.mean(dim=-1)
    if reduction == "sum":
        return per_kp.sum(dim=-1)
    if reduction == "none":
        return per_kp
    raise ValueError(
        f"unknown reduction {reduction!r}; expected 'mean', 'sum', or 'none'"
    )


def keypoints_to_pose(
    keypoints: torch.Tensor, side_length: float = CUBE_SIDE_LENGTH
) -> torch.Tensor:
    """Inverse of :func:`pose_to_keypoints`.

    Recovers ``(position, quaternion)`` from the three keypoints by
    rebuilding the body-frame axes:

    * body ``x`` = ``(k0 - k1) / s``
    * body ``y`` = ``(k0 - k2) / s``
    * body ``z`` = ``x × y``
    * ``position = k0 - (s/2) (x + y + z)``

    Used by tests to verify the encoding is lossless; can also feed an
    evaluation metric that compares recovered poses.

    Args:
        keypoints: Shape ``(..., NUM_KEYPOINTS, 3)``.
        side_length: Cube side length in metres.

    Returns:
        Tensor of shape ``(..., 7)`` — ``(x, y, z, qw, qx, qy, qz)``.
    """
    h = side_length / 2.0
    k0 = keypoints[..., 0, :]
    k1 = keypoints[..., 1, :]
    k2 = keypoints[..., 2, :]
    x_axis = (k0 - k1) / side_length
    y_axis = (k0 - k2) / side_length
    z_axis = torch.cross(x_axis, y_axis, dim=-1)
    pos = k0 - h * (x_axis + y_axis + z_axis)
    rot_mat = torch.stack([x_axis, y_axis, z_axis], dim=-1)
    quat = _matrix_to_quat(rot_mat)
    return torch.cat([pos, quat], dim=-1)


def _matrix_to_quat(matrix: torch.Tensor) -> torch.Tensor:
    """Rotation matrix → quaternion ``(w, x, y, z)`` via Shepperd's method.

    Handles arbitrary leading batch dimensions. Inlined here (instead of
    importing from ``isaaclab.utils.math``) so this module stays free of
    the Isaac Lab import chain.
    """
    batch_shape = matrix.shape[:-2]
    m = matrix.reshape(-1, 3, 3)
    trace = m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]

    quat = torch.empty(m.shape[0], 4, device=m.device, dtype=m.dtype)

    # Pick the largest of (1 + trace, 1 + 2*m[i,i] - trace) for numerical
    # stability — this avoids dividing by a near-zero ``w`` when trace ≈ -1.
    cond_w = trace > 0
    cond_x = (~cond_w) & (m[:, 0, 0] >= m[:, 1, 1]) & (m[:, 0, 0] >= m[:, 2, 2])
    cond_y = (~cond_w) & (~cond_x) & (m[:, 1, 1] >= m[:, 2, 2])
    cond_z = ~(cond_w | cond_x | cond_y)

    if cond_w.any():
        s = torch.sqrt(trace[cond_w] + 1.0) * 2.0
        quat[cond_w, 0] = 0.25 * s
        quat[cond_w, 1] = (m[cond_w, 2, 1] - m[cond_w, 1, 2]) / s
        quat[cond_w, 2] = (m[cond_w, 0, 2] - m[cond_w, 2, 0]) / s
        quat[cond_w, 3] = (m[cond_w, 1, 0] - m[cond_w, 0, 1]) / s
    if cond_x.any():
        s = torch.sqrt(1.0 + m[cond_x, 0, 0] - m[cond_x, 1, 1] - m[cond_x, 2, 2]) * 2.0
        quat[cond_x, 0] = (m[cond_x, 2, 1] - m[cond_x, 1, 2]) / s
        quat[cond_x, 1] = 0.25 * s
        quat[cond_x, 2] = (m[cond_x, 0, 1] + m[cond_x, 1, 0]) / s
        quat[cond_x, 3] = (m[cond_x, 0, 2] + m[cond_x, 2, 0]) / s
    if cond_y.any():
        s = torch.sqrt(1.0 + m[cond_y, 1, 1] - m[cond_y, 0, 0] - m[cond_y, 2, 2]) * 2.0
        quat[cond_y, 0] = (m[cond_y, 0, 2] - m[cond_y, 2, 0]) / s
        quat[cond_y, 1] = (m[cond_y, 0, 1] + m[cond_y, 1, 0]) / s
        quat[cond_y, 2] = 0.25 * s
        quat[cond_y, 3] = (m[cond_y, 1, 2] + m[cond_y, 2, 1]) / s
    if cond_z.any():
        s = torch.sqrt(1.0 + m[cond_z, 2, 2] - m[cond_z, 0, 0] - m[cond_z, 1, 1]) * 2.0
        quat[cond_z, 0] = (m[cond_z, 1, 0] - m[cond_z, 0, 1]) / s
        quat[cond_z, 1] = (m[cond_z, 0, 2] + m[cond_z, 2, 0]) / s
        quat[cond_z, 2] = (m[cond_z, 1, 2] + m[cond_z, 2, 1]) / s
        quat[cond_z, 3] = 0.25 * s

    # Canonicalise to w >= 0 so the same rotation always maps to the same quat.
    neg = quat[:, 0] < 0
    quat[neg] = -quat[neg]
    return quat.reshape(*batch_shape, 4)
