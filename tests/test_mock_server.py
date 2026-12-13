"""Unit tests for scripts/mock_server.py protocol helpers (docs/protocol.md v0.2)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np


def _load_mock_server():
    path = Path(__file__).resolve().parents[1] / "scripts" / "mock_server.py"
    spec = importlib.util.spec_from_file_location("mock_server", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_pose_is_valid_se3() -> None:
    ms = _load_mock_server()
    st = ms.MockWorldState(x=1.5, z=-2.0, yaw=0.4, pitch=-0.2)
    T = np.array(ms.build_pose_c2w(st), dtype=np.float64)
    assert T.shape == (4, 4)
    R = T[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-6)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-6)
    assert np.allclose(T[3], [0, 0, 0, 1])


def test_render_and_map_payloads() -> None:
    ms = _load_mock_server()
    st = ms.MockWorldState()
    img_bytes, encode_ms = ms.render_mock_frame(st, frame_id=0)
    assert len(img_bytes) > 500
    assert encode_ms >= 0.0

    map_msg = ms.build_mock_map_update(st, chunk_id=0)
    assert map_msg["type"] == "map_update"
    pts = np.asarray(map_msg["points_xyz"], dtype=np.float32)
    rgb = np.asarray(map_msg["points_rgb"], dtype=np.uint8)
    pose_map = np.asarray(map_msg["pose_map_c2w"], dtype=np.float32)
    assert pts.shape == (512, 3)
    assert rgb.shape == (512, 3)
    assert pose_map.shape == (4, 4)
    assert 0.0 <= map_msg["collision_risk"] <= 1.0
    assert 0.0 <= map_msg["explored_ratio"] <= 1.0
    assert map_msg["consensus_points"] == 512
