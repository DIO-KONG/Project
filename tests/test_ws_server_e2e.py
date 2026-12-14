"""End-to-end async WebSocket + MessagePack test against server/ws_server.py (dry backend)."""
from __future__ import annotations

import asyncio
import io
import time

import msgspec.msgpack
import numpy as np
from PIL import Image
import pytest
import websockets

from server.world_engine import EngineConfig, WorldEngine, validate_first_frame_16_9
from server.ws_server import RealtimeStreamingServer


def test_ws_server_dry_e2e_init_actions_se3_dynamic_prompt_and_reset() -> None:
    asyncio.run(_run_e2e())


async def _run_e2e() -> None:
    cfg = EngineConfig(
        backend="dry",
        width=256,
        height=144,
        chunk_size=2,
        frame_num=81,
        dry_chunk_seconds=0.02,
    )
    engine = WorldEngine(cfg)
    engine.build_and_start()
    srv = RealtimeStreamingServer(engine, max_send_queue=16)
    srv.attach_loop(asyncio.get_running_loop())

    # Bind to ephemeral port 0 so test never collides with local dev servers
    async with websockets.serve(srv.handle_client, "127.0.0.1", 0, max_size=2**23) as ws_srv:
        port = ws_srv.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}/v1/realtime_video/generate"

        # Prepare a tiny 16:9 JPEG seed image
        buf = io.BytesIO()
        Image.new("RGB", (256, 144), (40, 80, 120)).save(buf, format="JPEG")
        seed_bytes = buf.getvalue()

        async with websockets.connect(url, max_size=2**23) as ws:
            await ws.send(
                msgspec.msgpack.encode(
                    {
                        "type": "init",
                        "prompt": "Test floating ruins",
                        "first_frame": seed_bytes,
                        "realtime_output_format": "webp",
                        "output_compression": 80,
                    }
                )
            )
            ready = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
            assert ready["type"] == "ready"
            assert ready["engine"] == "dry"
            assert ready["width"] == 256 and ready["height"] == 144

            # Send camera_actions + se3_pose + dynamic prompt + reset across frames
            frames = []
            while len(frames) < 12:
                msg = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
                if msg["type"] == "frame":
                    assert msg["format"] == "webp"
                    assert len(msg["image_bytes"]) > 100
                    assert np.asarray(msg["pose_c2w"]).shape == (4, 4)
                    frames.append(msg)
                    if len(frames) == 2:
                        await ws.send(
                            msgspec.msgpack.encode(
                                {
                                    "type": "event",
                                    "kind": "camera_actions",
                                    "event_id": 1,
                                    "payload": {"mode": "state", "transitions": [{"actions": ["W", "SHIFT"]}]},
                                }
                            )
                        )
                    elif len(frames) == 5:
                        T = np.eye(4, dtype=np.float32)
                        T[2, 3] = 0.4
                        await ws.send(
                            msgspec.msgpack.encode(
                                {
                                    "type": "event",
                                    "kind": "se3_pose",
                                    "event_id": 2,
                                    "payload": {"poses_c2w": [T.tolist(), T.tolist()]},
                                }
                            )
                        )
                    elif len(frames) == 8:
                        await ws.send(
                            msgspec.msgpack.encode(
                                {
                                    "type": "event",
                                    "kind": "composite_input",
                                    "event_id": 3,
                                    "payload": {
                                        "input_types": ["prompt", "camera_actions"],
                                        "prompt": "Sudden crimson lightning storm",
                                        "camera_actions": [["W"], ["W"]],
                                    },
                                }
                            )
                        )
                    elif len(frames) == 10:
                        await ws.send(msgspec.msgpack.encode({"type": "reset", "event_id": 4}))

            assert len(frames) == 12
            assert engine.error is None

    engine.close(timeout=5.0)


def test_validate_first_frame_16_9_accepts_and_rejects() -> None:
    for w, h in [(832, 464), (1920, 1080), (1280, 720), (256, 144), (854, 480)]:
        validate_first_frame_16_9(w, h)

    for w, h in [(832, 480), (1024, 768), (1024, 1024), (160, 96)]:
        with pytest.raises(ValueError, match="16:9"):
            validate_first_frame_16_9(w, h)


def test_ws_server_rejects_non_16_9_first_frame_and_recovers() -> None:
    asyncio.run(_run_reject_and_recover())


async def _run_reject_and_recover() -> None:
    cfg = EngineConfig(backend="dry", width=832, height=464, chunk_size=2, frame_num=81, dry_chunk_seconds=0.02)
    engine = WorldEngine(cfg)
    engine.build_and_start()
    srv = RealtimeStreamingServer(engine, max_send_queue=16)
    srv.attach_loop(asyncio.get_running_loop())

    bad_buf = io.BytesIO()
    Image.new("RGB", (160, 120), (20, 40, 60)).save(bad_buf, format="JPEG")

    good_buf = io.BytesIO()
    Image.new("RGB", (256, 144), (40, 80, 120)).save(good_buf, format="JPEG")

    async with websockets.serve(srv.handle_client, "127.0.0.1", 0, max_size=2**23) as ws_srv:
        port = ws_srv.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}/v1/realtime_video/generate"
        async with websockets.connect(url, max_size=2**23) as ws:
            await ws.send(
                msgspec.msgpack.encode(
                    {
                        "type": "init",
                        "prompt": "Bad aspect test",
                        "first_frame": bad_buf.getvalue(),
                    }
                )
            )
            err = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
            assert err["type"] == "error"
            assert err["code"] == "invalid_first_frame"
            assert engine.error is None

            await ws.send(
                msgspec.msgpack.encode(
                    {
                        "type": "init",
                        "prompt": "Valid 16:9 recovery",
                        "first_frame": good_buf.getvalue(),
                    }
                )
            )
            ready = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
            assert ready["type"] == "ready"
            assert engine.error is None

    engine.close(timeout=5.0)


def test_prefix_sampling_exact_8_indices_and_raw_first_frame_toggle() -> None:
    for chunk_size in (2, 4):
        cfg = EngineConfig(
            backend="dry",
            width=256,
            height=144,
            chunk_size=chunk_size,
            frame_num=65,
            dry_chunk_seconds=0.01,
            use_raw_first_frame=True,
        )
        engine = WorldEngine(cfg)
        raw_buf = io.BytesIO()
        # Solid bright-red 16:9 seed image so frame 0 raw RGB is unambiguously identifiable
        Image.new("RGB", (256, 144), (240, 10, 10)).save(raw_buf, format="PNG")
        events: list[tuple[int, int, int, np.ndarray]] = []
        engine.register_3d_callback(
            lambda gc, rc, fidx, rgb, _pose: events.append((gc, rc, fidx, rgb))
        )
        engine.build_and_start()
        try:
            engine.configure_session(prompt="Red ruin", first_frame_bytes=raw_buf.getvalue())
            deadline = time.monotonic() + 5.0
            # Wait until a few rollouts/chunks after init settle
            while time.monotonic() < deadline and len(events) < 10:
                time.sleep(0.02)
            assert len(events) >= 9
        finally:
            engine.close(timeout=5.0)

        # Find the rollout chunk_id=0 start after configure_session
        start_pos = next(i for i, e in enumerate(events) if e[1] == 0 and e[2] == 0 and e[0] > 0)
        post_init = events[start_pos:]
        chunk0_frames = 4 * (chunk_size - 1) + 1
        ridxs = [
            (0 if rc == 0 else chunk0_frames + (rc - 1) * (4 * chunk_size)) + fidx
            for _gc, rc, fidx, _rgb in post_init[:8]
        ]
        assert ridxs == [0, 2, 4, 6, 8, 10, 12, 14]
        # Frame 0 with use_raw_first_frame=True matches raw red seed image
        mean_rgb0 = post_init[0][3].mean(axis=(0, 1))
        assert mean_rgb0[0] > 230 and mean_rgb0[1] < 20 and mean_rgb0[2] < 20

    # dynamic_prompt must preserve player control and NOT re-arm intro sweep
    engine2 = WorldEngine(EngineConfig(backend="dry", width=256, height=144, enable_intro_sweep=True))
    engine2.control.arm_intro_sweep(0)
    engine2.update_dynamic_prompt("Sudden storm")
    engine2._apply_pending_switch()
    assert engine2.control.intro_sweep_remaining == 0
