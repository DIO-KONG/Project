"""Unit tests for scripts/mock_server.py protocol helpers (docs/protocol.md v0.2)."""
from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import struct
import sys
import urllib.request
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


def _write_test_recording(path: Path, messages: list[tuple[float, dict]]) -> None:
    with open(path, "wb") as fp:
        fp.write(b"C414REC1")
        for ts, msg in messages:
            raw = msgspec.msgpack.encode(msg)
            fp.write(struct.pack("<dI", ts, len(raw)))
            fp.write(raw)


def test_load_replay_recording_validation(tmp_path: Path) -> None:
    ms = _load_mock_server()

    bad_hdr = tmp_path / "bad_magic.msgpack"
    bad_hdr.write_bytes(b"BADMAGIC123456")
    with pytest.raises(ValueError, match="Invalid recording header"):
        ms.load_replay_recording(bad_hdr)

    no_frames = tmp_path / "no_frames.msgpack"
    _write_test_recording(
        no_frames,
        [(0.01, {"type": "ready", "engine": "lingbot-world-v2-realtime", "width": 832, "height": 464})],
    )
    with pytest.raises(ValueError, match="no frame packets"):
        ms.load_replay_recording(no_frames)


def test_mock_server_replay_mode_streams_loops_acks_and_resets(tmp_path: Path) -> None:
    ms = _load_mock_server()
    rec_path = tmp_path / "recorded.msgpack"
    records: list[tuple[float, dict]] = [
        (
            0.01,
            {
                "type": "ready",
                "engine": "lingbot-world-v2-realtime",
                "recon_backend": "lingbot_map2",
                "width": 832,
                "height": 464,
                "fps": 16,
                "chunk_frames": 4,
            },
        ),
        (
            0.02,
            {
                "type": "map_update",
                "chunk_id": 0,
                "points_xyz": [[0.1, 0.2, 1.5], [-0.4, 0.0, 2.2]],
                "points_rgb": [[200, 180, 150], [90, 120, 210]],
                "pose_map_c2w": np.eye(4).tolist(),
                "explored_ratio": 0.25,
                "nearest_obstacle_dist": 1.2,
                "collision_risk": 0.0,
                "d_ref": 1.5,
                "total_voxels": 100,
                "consensus_points": 2,
                "recon_ms": 85.0,
            },
        ),
    ]
    for fidx in range(4):
        records.append(
            (
                0.03 + fidx * 0.05,
                {
                    "type": "frame",
                    "chunk_id": 0,
                    "frame_idx_in_chunk": fidx,
                    "frame_id": fidx,
                    "format": "webp",
                    "image_bytes": f"WEBP-MARKER-{fidx}".encode("ascii"),
                    "pose_c2w": np.eye(4).tolist(),
                    "ack_event_id": 0,
                    "telemetry": {"chunk_gen_ms": 180.0, "encode_ms": 2.0, "vram_used_gb": 36.2},
                },
            )
        )
    _write_test_recording(rec_path, records)
    rec = ms.load_replay_recording(rec_path)
    assert rec.frame_count == 4
    assert rec.map_count == 1
    assert rec.source_engine == "lingbot-world-v2-realtime"
    assert rec.recon_backend == "lingbot_map2"

    async def _run() -> None:
        health_handler = ms.make_health_handler(200, rec)
        async with websockets.serve(
            lambda ws: ms.handle_client(ws, 200, replay=rec, replay_pacing="fps", replay_loop=True),
            "127.0.0.1",
            0,
            process_request=health_handler,
            max_size=2**23,
        ) as server:
            port = server.sockets[0].getsockname()[1]

            def _fetch_health() -> dict:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as resp:
                    assert resp.status == 200
                    return json.loads(resp.read().decode("utf-8"))

            health = await asyncio.to_thread(_fetch_health)
            assert health["engine"] == "replay"
            assert health["source_engine"] == "lingbot-world-v2-realtime"
            assert health["replay_frames"] == 4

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
                            "prompt": "valid 16:9 replay init",
                            "first_frame": _encode_png(832, 464),
                        }
                    )
                )
                ready = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert ready["type"] == "ready"
                assert ready["engine"] == "replay"
                assert ready["source_engine"] == "lingbot-world-v2-realtime"
                assert ready["recon_backend"] == "lingbot_map2"
                assert ready["width"] == 832 and ready["height"] == 464

                # Read past first 4 frames + loop wrap into second cycle (chunk_id increments, map_update preserved)
                frames = []
                maps = []
                while len(frames) < 6:
                    pkt = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if pkt["type"] == "map_update":
                        maps.append(pkt)
                    elif pkt["type"] == "frame":
                        frames.append(pkt)
                        if len(frames) == 5:
                            await ws.send(
                                msgspec.msgpack.encode(
                                    {
                                        "type": "event",
                                        "kind": "camera_actions",
                                        "event_id": 42,
                                        "payload": {"transitions": [{"actions": ["W"]}]},
                                    }
                                )
                            )

                assert [f["frame_id"] for f in frames] == [0, 1, 2, 3, 4, 5]
                assert frames[0]["chunk_id"] == 0
                assert frames[4]["chunk_id"] == 1
                assert len(maps) >= 2
                assert maps[0]["points_xyz"] == [[0.1, 0.2, 1.5], [-0.4, 0.0, 2.2]]

                # Wait briefly for an acked frame (event_id=42), then test reset rewind
                acked = None
                for _ in range(8):
                    pkt = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if pkt["type"] == "frame" and pkt.get("ack_event_id") == 42:
                        acked = pkt
                        break
                assert acked is not None

                await ws.send(msgspec.msgpack.encode({"type": "reset", "event_id": 43}))
                rewound = None
                prev_fid = acked["frame_id"]
                for _ in range(10):
                    pkt = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if pkt["type"] == "frame":
                        assert pkt["frame_id"] > prev_fid
                        prev_fid = pkt["frame_id"]
                        if pkt["ack_event_id"] == 43 and pkt["frame_idx_in_chunk"] == 0:
                            rewound = pkt
                            break
                assert rewound is not None
                assert rewound["image_bytes"] == b"WEBP-MARKER-0"

    asyncio.run(_run())


def test_se3_pose_roundtrip_updates_rotation_and_translation() -> None:
    ms = _load_mock_server()
    expected = ms.MockWorldState(x=1.25, y=-0.35, z=2.75, yaw=0.55, pitch=-0.28)
    pose = ms.build_pose_c2w(expected)

    actual = ms.MockWorldState()
    assert ms.apply_se3_pose(actual, pose) is True
    assert actual.use_se3_control is True
    assert np.isclose(actual.x, expected.x, atol=1e-5)
    assert np.isclose(actual.y, expected.y, atol=1e-5)
    assert np.isclose(actual.z, expected.z, atol=1e-5)
    assert np.isclose(actual.yaw, expected.yaw, atol=1e-5)
    assert np.isclose(actual.pitch, expected.pitch, atol=1e-5)

    # Malformed / NaN inputs are ignored cleanly
    assert ms.apply_se3_pose(actual, [[1, 0], [0, 1]]) is False
    bad = np.eye(4)
    bad[0, 3] = float("nan")
    assert ms.apply_se3_pose(actual, bad) is False


def test_mock_map_update_uses_stable_world_landmarks() -> None:
    ms = _load_mock_server()
    st = ms.MockWorldState(x=0.2, y=0.0, z=0.4, yaw=0.15, pitch=0.0)
    m0 = ms.build_mock_map_update(st, chunk_id=0)
    m1 = ms.build_mock_map_update(st, chunk_id=1)
    m2 = ms.build_mock_map_update(st, chunk_id=2)
    assert m0["points_xyz"] == m1["points_xyz"] == m2["points_xyz"]
    assert m0["points_rgb"] == m1["points_rgb"] == m2["points_rgb"]


def test_mock_collision_risk_increases_near_landmark() -> None:
    ms = _load_mock_server()
    open_state = ms.MockWorldState(x=0.0, y=0.0, z=0.0)
    m_open = ms.build_mock_map_update(open_state, chunk_id=0)
    assert m_open["collision_risk"] == 0.0
    assert m_open["nearest_obstacle_dist"] > 1.0

    # Place camera ~0.35 units from the ahead-right amber pillar at (1.6, 0.0, 3.0)
    near_state = ms.MockWorldState(x=1.6, y=0.0, z=2.37)
    m_near = ms.build_mock_map_update(near_state, chunk_id=1)
    assert m_near["nearest_obstacle_dist"] < m_open["nearest_obstacle_dist"]
    assert m_near["collision_risk"] > 0.5


def test_mock_server_ws_se3_pose_and_intro_sweep() -> None:
    ms = _load_mock_server()

    async def _run() -> None:
        async with websockets.serve(
            lambda ws: ms.handle_client(ws, 160, enable_intro_sweep=True),
            "127.0.0.1",
            0,
        ) as server:
            port = server.sockets[0].getsockname()[1]
            async with websockets.connect(f"ws://127.0.0.1:{port}/v1/realtime_video/generate") as ws:
                await ws.send(msgspec.msgpack.encode({"type": "init", "prompt": "se3 + intro"}))
                ready = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=2.0))
                assert ready["type"] == "ready"

                # During the 16-frame intro sweep, player se3_pose is ignored and pose moves laterally (+X, +Z)
                target_state = ms.MockWorldState(x=-2.0, y=0.0, z=-2.0, yaw=0.75, pitch=0.2)
                await ws.send(
                    msgspec.msgpack.encode(
                        {
                            "type": "event",
                            "kind": "se3_pose",
                            "event_id": 10,
                            "payload": {"poses_c2w": [ms.build_pose_c2w(target_state)]},
                        }
                    )
                )
                intro_frames = []
                while len(intro_frames) < 16:
                    pkt = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if pkt["type"] == "frame":
                        intro_frames.append(pkt)
                last_intro_pose = np.asarray(intro_frames[-1]["pose_c2w"], dtype=np.float64)
                assert np.isclose(last_intro_pose[0, 3], 1.40, atol=1e-4)
                assert np.isclose(last_intro_pose[2, 3], 0.60, atol=1e-4)

                # After intro sweep finishes, explicit se3_pose drives both translation and rotation
                post_target = ms.MockWorldState(x=1.5, y=-0.1, z=1.2, yaw=0.65, pitch=-0.22)
                expected_pose = np.asarray(ms.build_pose_c2w(post_target), dtype=np.float64)
                await ws.send(
                    msgspec.msgpack.encode(
                        {
                            "type": "event",
                            "kind": "se3_pose",
                            "event_id": 11,
                            "payload": {"poses_c2w": [expected_pose.tolist()]},
                        }
                    )
                )
                matched = False
                for _ in range(20):
                    pkt = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=2.0))
                    if pkt["type"] == "frame" and pkt.get("ack_event_id") == 11:
                        got = np.asarray(pkt["pose_c2w"], dtype=np.float64)
                        if np.allclose(got, expected_pose, atol=1e-5):
                            matched = True
                            break
                assert matched

    asyncio.run(_run())
