"""Unit tests for scripts/mock_server.py protocol helpers (docs/protocol.md v0.2)."""
from __future__ import annotations

import asyncio
import importlib.util
import io
import sys
from pathlib import Path

import msgspec.msgpack
import numpy as np
import pytest
from PIL import Image
import websockets


def _encode_png(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (40, 80, 120)).save(buf, format="PNG")
    return buf.getvalue()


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


def test_validate_first_frame_bytes_enforces_16_9() -> None:
    ms = _load_mock_server()
    assert ms.validate_first_frame_bytes(_encode_png(832, 464)) == (832, 464)
    assert ms.validate_first_frame_bytes(_encode_png(1920, 1080)) == (1920, 1080)
    for bad_w, bad_h in [(832, 480), (640, 480)]:
        with pytest.raises(ValueError, match="16:9"):
            ms.validate_first_frame_bytes(_encode_png(bad_w, bad_h))
    with pytest.raises(ValueError):
        ms.validate_first_frame_bytes(b"not-an-image")


def test_mock_server_ws_rejects_non_16_9_and_recovers() -> None:
    ms = _load_mock_server()

    async def _run() -> None:
        async with websockets.serve(lambda ws: ms.handle_client(ws, 16), "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}/v1/realtime_video/generate") as ws:
                await ws.send(
                    msgspec.msgpack.encode(
                        {
                            "type": "init",
                            "prompt": "bad ratio test",
                            "first_frame": _encode_png(832, 480),
                        }
                    )
                )
                err = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert err["type"] == "error"
                assert err["code"] == "invalid_first_frame"

                await ws.send(
                    msgspec.msgpack.encode(
                        {
                            "type": "init",
                            "prompt": "valid 16:9 recovery test",
                            "first_frame": _encode_png(832, 464),
                        }
                    )
                )
                ready = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert ready["type"] == "ready"
                assert ready["width"] == 832
                assert ready["height"] == 464

                await ws.send(
                    msgspec.msgpack.encode(
                        {
                            "type": "event",
                            "kind": "camera_actions",
                            "event_id": 7,
                            "payload": {"transitions": [{"actions": ["W"]}]},
                        }
                    )
                )

                saw_frame = False
                for _ in range(16):
                    msg = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if msg.get("type") == "frame" and msg.get("ack_event_id") == 7:
                        saw_frame = True
                        break
                assert saw_frame

    asyncio.run(_run())
