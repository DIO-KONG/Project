"""Unit tests for server/control.py (SE(3) math, OpenCV relative poses, clamping, reset)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from server.control import (
    ControlRolloutReset,
    StreamingControl,
    normalize_key_name,
    project_to_so3,
    sanitize_se3,
)


def test_normalize_key_aliases() -> None:
    assert normalize_key_name("w") == "KeyW"
    assert normalize_key_name("KeyW") == "KeyW"
    assert normalize_key_name("SHIFT") == "ShiftLeft"
    assert normalize_key_name("left") == "ArrowLeft"
    assert normalize_key_name("J") == "ArrowLeft"


def test_chunk0_slot0_anchor_is_identity_and_walk_vs_sprint() -> None:
    ctrl = StreamingControl()
    ctrl.update_actions(["W"])
    rel_walk = ctrl.sample_relative_poses(chunk_id=0, n_latents=4)
    assert rel_walk.shape == (4, 4, 4)
    assert rel_walk.dtype == np.float32
    assert np.allclose(rel_walk[0], np.eye(4), atol=1e-6)
    # Walk speed = 0.5 along +Z (OpenCV forward)
    assert np.allclose(rel_walk[1, :3, 3], [0.0, 0.0, 0.5], atol=1e-5)

    ctrl.update_actions(["W", "SHIFT"])
    rel_sprint = ctrl.sample_relative_poses(chunk_id=1, n_latents=4)
    assert np.allclose(rel_sprint[0, :3, 3], [0.0, 0.0, 1.0], atol=1e-5)


def test_se3_pose_mode_relative_conversion_and_clamping() -> None:
    ctrl = StreamingControl(max_translation_step=1.0)
    # Build 4 target c2w poses moving +0.5 along +Z per latent (chunk 1 starts after identity)
    _ = ctrl.sample_relative_poses(chunk_id=0, n_latents=4)
    targets = []
    for k in range(1, 5):
        T = np.eye(4, dtype=np.float64)
        T[2, 3] = 0.5 * k
        targets.append(T)
    ctrl.update_se3_poses(targets)
    rel = ctrl.sample_relative_poses(chunk_id=1, n_latents=4)
    assert rel.shape == (4, 4, 4)
    for k in range(4):
        R = rel[k, :3, :3]
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-5)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-5)
        assert np.allclose(rel[k, :3, 3], [0.0, 0.0, 0.5], atol=1e-5)

    # Excessive jump (> 1.0) must be clamped to max_translation_step = 1.0
    huge = np.eye(4, dtype=np.float64)
    huge[2, 3] = 100.0
    ctrl.update_se3_poses([huge, huge, huge, huge])
    rel_clamped = ctrl.sample_relative_poses(chunk_id=2, n_latents=4)
    assert np.linalg.norm(rel_clamped[0, :3, 3]) <= 1.0 + 1e-5


def test_yaw_rate_clamping_and_so3_projection() -> None:
    ctrl = StreamingControl(max_rot_deg_per_s=45.0)
    # Inject absurdly huge mouse delta; per-slot yaw must still stay clamped <= 11.25 deg
    ctrl.add_mouse_delta(dx_px=100000.0, dy_px=0.0)
    rel = ctrl.sample_relative_poses(chunk_id=1, n_latents=4)
    for k in range(4):
        R = rel[k, :3, :3]
        # Rotation angle from trace: cos(theta) = (tr(R) - 1) / 2
        angle_deg = math.degrees(math.acos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
        assert angle_deg <= 11.25 + 1e-3

    noisy = np.eye(3) + 0.05 * np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]])
    R_clean = project_to_so3(noisy)
    assert np.allclose(R_clean.T @ R_clean, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R_clean), 1.0, atol=1e-6)
    T = sanitize_se3(np.eye(4))
    assert T.shape == (4, 4)


def test_rollout_switch_raises_reset_on_next_chunk() -> None:
    ctrl = StreamingControl()
    ctrl.request_rollout_switch(prompt="Thunderstorm over ruins", preserve_last_frame=True, reason="dynamic_prompt")
    with pytest.raises(ControlRolloutReset, match="dynamic_prompt"):
        ctrl.sample_relative_poses(chunk_id=1, n_latents=4)
    sw = ctrl.consume_rollout_switch()
    assert sw is not None
    assert sw.prompt == "Thunderstorm over ruins"
    assert sw.preserve_last_frame is True
    assert ctrl.consume_rollout_switch() is None


def test_intro_sweep_preset_sequence_and_clean_handoff() -> None:
    ctrl = StreamingControl()
    ctrl.arm_intro_sweep(n_latents=4, delta_xyz=(0.35, 0.0, 0.15))
    # Player holds S and violently moves mouse during deterministic intro
    ctrl.update_actions(["S"])
    ctrl.add_mouse_delta(dx_px=5000.0, dy_px=-2000.0)

    rel0 = ctrl.sample_relative_poses(chunk_id=0, n_latents=4)
    assert np.allclose(rel0[0], np.eye(4), atol=1e-6)
    for k in (1, 2, 3):
        assert np.allclose(rel0[k, :3, :3], np.eye(3), atol=1e-6)
        assert np.allclose(rel0[k, :3, 3], [0.35, 0.0, 0.15], atol=1e-5)
    assert ctrl.intro_sweep_remaining == 1

    # Chunk 1 slot 0 finishes the 4th intro latent; slots 1..3 hand off cleanly to player "S"
    rel1 = ctrl.sample_relative_poses(chunk_id=1, n_latents=4)
    assert ctrl.intro_sweep_remaining == 0
    assert np.allclose(rel1[0, :3, :3], np.eye(3), atol=1e-6)
    assert np.allclose(rel1[0, :3, 3], [0.35, 0.0, 0.15], atol=1e-5)
    for k in (1, 2, 3):
        # Zero snap-jerk from stale intro mouse delta; pure backward walk [0, 0, -0.5]
        assert np.allclose(rel1[k, :3, :3], np.eye(3), atol=1e-6)
        assert np.allclose(rel1[k, :3, 3], [0.0, 0.0, -0.5], atol=1e-5)


def test_se3_pose_rotation_clamping_nan_rejection_and_dynamic_prompt_continuity() -> None:
    ctrl = StreamingControl(max_rot_deg_per_s=45.0)
    # Chunk 0 moves camera to z = +0.5
    ctrl.update_actions(["W"])
    _ = ctrl.sample_relative_poses(chunk_id=0, n_latents=4)
    pose_after_c0 = np.asarray(ctrl.get_current_pose_c2w(), dtype=np.float64)
    assert pose_after_c0[2, 3] > 1.0

    # Inject a huge 90-degree yaw target via se3_pose; per-latent rotation must be clamped <= 11.25 deg
    rad90 = math.pi / 2.0
    huge_rot = np.eye(4, dtype=np.float64)
    huge_rot[:3, :3] = np.array(
        [[math.cos(rad90), 0.0, math.sin(rad90)], [0.0, 1.0, 0.0], [-math.sin(rad90), 0.0, math.cos(rad90)]]
    )
    huge_rot[2, 3] = pose_after_c0[2, 3]
    ctrl.update_se3_poses([huge_rot], event_id=7)
    rel_c1 = ctrl.sample_relative_poses(chunk_id=1, n_latents=4)
    for k in range(4):
        R = rel_c1[k, :3, :3]
        angle_deg = math.degrees(math.acos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))
        assert angle_deg <= 11.25 + 1e-2

    latent_c2ws, ack_eid = ctrl.get_chunk_pose_meta(1)
    assert ack_eid == 7
    assert latent_c2ws is not None and len(latent_c2ws) == 4

    # Calling sample_relative_poses(chunk_id=0) WITHOUT reset_pose() preserves world pose (dynamic_prompt)
    pose_before_dp = np.asarray(ctrl.get_current_pose_c2w(), dtype=np.float64)
    _ = ctrl.sample_relative_poses(chunk_id=0, n_latents=4)
    pose_after_dp = np.asarray(ctrl.get_current_pose_c2w(), dtype=np.float64)
    assert pose_after_dp[2, 3] >= pose_before_dp[2, 3]

    # Non-finite SE(3) matrix must raise ValueError cleanly
    bad = np.eye(4, dtype=np.float64)
    bad[0, 3] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        sanitize_se3(bad)
