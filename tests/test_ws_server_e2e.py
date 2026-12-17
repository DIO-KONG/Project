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
            while len(frames) < 22:
                msg = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
                if msg["type"] == "frame":
                    assert msg["format"] == "webp"
                    assert len(msg["image_bytes"]) > 100
                    assert np.asarray(msg["pose_c2w"]).shape == (4, 4)
                    assert isinstance(msg.get("ack_event_id"), int)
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

            assert len(frames) == 22
            assert max(f["ack_event_id"] for f in frames) >= 1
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


def test_malformed_se3_event_does_not_kill_connection_and_map_priority() -> None:
    asyncio.run(_run_malformed_and_map_priority())


async def _run_malformed_and_map_priority() -> None:
    from server.recon_3d import MapUpdatePacket
    from server.world_engine import EncodedFramePacket

    cfg = EngineConfig(backend="dry", width=256, height=144, chunk_size=2, frame_num=81, dry_chunk_seconds=0.01)
    engine = WorldEngine(cfg)
    engine.build_and_start()
    srv = RealtimeStreamingServer(engine, max_send_queue=2)
    srv.attach_loop(asyncio.get_running_loop())

    async with websockets.serve(srv.handle_client, "127.0.0.1", 0, max_size=2**23) as ws_srv:
        port = ws_srv.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}/v1/realtime_video/generate"
        async with websockets.connect(url, max_size=2**23) as ws:
            await ws.send(msgspec.msgpack.encode({"type": "init", "prompt": "Fault tolerance test"}))
            ready = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
            assert ready["type"] == "ready"

            # Wait for 1 frame, then inject malformed NaN se3_pose event
            first = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
            assert first["type"] == "frame"
            bad_pose = np.eye(4, dtype=np.float32)
            bad_pose[0, 3] = float("nan")
            await ws.send(
                msgspec.msgpack.encode(
                    {
                        "type": "event",
                        "kind": "se3_pose",
                        "event_id": 99,
                        "payload": {"poses_c2w": [bad_pose.tolist()]},
                    }
                )
            )

            # Connection must remain alive and keep streaming frames cleanly
            more_frames = 0
            while more_frames < 4:
                msg = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
                if msg["type"] == "frame":
                    more_frames += 1
            assert more_frames == 4
            assert engine.error is None

    engine.close(timeout=5.0)

    # Verify map_update lives in its own non-evictable slot ahead of saturated frame_q
    srv2 = RealtimeStreamingServer(WorldEngine(cfg), max_send_queue=2)
    srv2.attach_loop(asyncio.get_running_loop())
    srv2._active_frame_queue = asyncio.Queue(maxsize=2)
    srv2._active_map_queue = asyncio.Queue(maxsize=1)
    srv2._active_send_wake = asyncio.Event()

    for fid in range(4):
        srv2._on_engine_frame(
            EncodedFramePacket(
                chunk_id=0,
                frame_idx_in_chunk=fid,
                frame_id=fid,
                fmt="webp",
                image_bytes=b"abc",
                pose_c2w=np.eye(4).tolist(),
                chunk_gen_ms=10.0,
                encode_ms=1.0,
                server_ts_ms=1,
                vram_used_gb=0.0,
                ack_event_id=fid,
            )
        )
    srv2._on_map_update(
        MapUpdatePacket(
            chunk_id=0,
            points_xyz=[[0.0, 0.0, 1.0]],
            points_rgb=[[255, 255, 255]],
            pose_map_c2w=np.eye(4).tolist(),
            explored_ratio=0.1,
            nearest_obstacle_dist=1.0,
            collision_risk=0.0,
            d_ref=1.0,
            total_voxels=1,
            consensus_points=1,
            recon_ms=1.0,
            server_ts_ms=1,
        )
    )
    await asyncio.sleep(0)
    assert srv2._active_frame_queue.qsize() == 2
    assert srv2._dropped_ws_frames == 2
    assert srv2._active_map_queue.qsize() == 1
    first_out = msgspec.msgpack.decode(srv2._active_map_queue.get_nowait())
    assert first_out["type"] == "map_update"


def test_world_engine_pauses_when_idle_and_wakes_on_init() -> None:
    cfg = EngineConfig(
        backend="dry",
        width=256,
        height=144,
        chunk_size=2,
        frame_num=65,
        dry_chunk_seconds=0.01,
        pause_when_idle=True,
    )
    engine = WorldEngine(cfg)
    engine.build_and_start()
    try:
        time.sleep(0.15)
        assert engine.is_warm
        assert engine.total_frames_emitted == 0

        engine.configure_session(prompt="Wake on client init")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and engine.total_frames_emitted < 8:
            time.sleep(0.02)
        assert engine.total_frames_emitted >= 8
        assert engine.error is None
    finally:
        engine.close(timeout=3.0)


def test_ws_server_health_endpoint_and_ws_coexist() -> None:
    asyncio.run(_run_health_and_ws_coexist())


async def _run_health_and_ws_coexist() -> None:
    import json
    import urllib.request

    cfg = EngineConfig(
        backend="dry",
        width=256,
        height=144,
        chunk_size=2,
        frame_num=81,
        dry_chunk_seconds=0.02,
        enable_intro_sweep=False,
        use_raw_first_frame=True,
        pause_when_idle=True,
    )
    engine = WorldEngine(cfg)
    engine.build_and_start()
    srv = RealtimeStreamingServer(engine, max_send_queue=8)
    srv.attach_loop(asyncio.get_running_loop())

    def _get_health(url: str) -> tuple[int, list[str], dict]:
        with urllib.request.urlopen(url, timeout=3.0) as resp:
            ct_headers = resp.headers.get_all("Content-Type") or []
            return resp.status, ct_headers, json.loads(resp.read().decode("utf-8"))

    async with websockets.serve(
        srv.handle_client,
        "127.0.0.1",
        0,
        process_request=srv.process_request,
        max_size=2**23,
    ) as ws_srv:
        port = ws_srv.sockets[0].getsockname()[1]
        for path in ("/health", "/healthz"):
            status, ct_headers, payload = await asyncio.to_thread(
                _get_health, f"http://127.0.0.1:{port}{path}"
            )
            assert status == 200
            assert len(ct_headers) == 1 and "application/json" in ct_headers[0]
            assert payload["status"] == "ok"
            assert payload["engine"] == "dry"
            assert payload["warm"] is True
            assert payload["recon_warm"] is True
            assert payload["active_client"] is False
            assert payload["flags"] == {
                "enable_intro_sweep": False,
                "use_raw_first_frame": True,
                "pause_when_idle": True,
                "enable_metric_depth_anchor": False,
                "output_quality": 88,
            }

        ws_url = f"ws://127.0.0.1:{port}/v1/realtime_video/generate"
        async with websockets.connect(ws_url, max_size=2**23) as ws:
            await ws.send(msgspec.msgpack.encode({"type": "init", "prompt": "Health probe"}))
            ready = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
            assert ready["type"] == "ready"
            status, _ct, payload_active = await asyncio.to_thread(
                _get_health, f"http://127.0.0.1:{port}/health"
            )
            assert status == 200
            assert payload_active["active_client"] is True

        await asyncio.sleep(0.05)
        status, _ct, payload_after = await asyncio.to_thread(
            _get_health, f"http://127.0.0.1:{port}/health"
        )
        assert status == 200
        assert payload_after["active_client"] is False

    engine.close(timeout=5.0)


def test_run_server_build_cmd_forwards_env_flags() -> None:
    from pathlib import Path
    from scripts.colab.run_server import build_server_cmd

    cmd_default, recon_default = build_server_cmd(
        {"MAP2_WEIGHTS": "/nonexistent-map2-weights"},
        venv_python=Path("/tmp/venv/bin/python"),
        lingbot_repo=Path("/tmp/lingbot"),
        port=31000,
    )
    assert recon_default == "none"
    assert cmd_default[:4] == ["/tmp/venv/bin/python", "-m", "server.ws_server", "--backend"]
    assert "--use-raw-first-frame" not in cmd_default
    assert "--disable-intro-sweep" not in cmd_default
    assert "--enable-metric-depth-anchor" not in cmd_default
    assert "--no-pause-when-idle" not in cmd_default

    cmd_custom, recon_custom = build_server_cmd(
        {
            "RECON_BACKEND": "lingbot_map2",
            "USE_RAW_FIRST_FRAME": "1",
            "DISABLE_INTRO_SWEEP": "true",
            "ENABLE_METRIC_DEPTH_ANCHOR": "yes",
            "NO_PAUSE_WHEN_IDLE": "on",
            "WS_QUALITY": "92",
            "WS_PRESET": "exact",
            "WS_FRAME_NUM": "1201",
            "WS_DEFAULT_IMAGE": "/tmp/a.png",
            "WS_METRICS_OUT": "/tmp/m.json",
            "RECON_CONF_THRESHOLD": "1.2",
            "RECON_WINDOW_STEPS": "3",
            "RECON_MAX_RADIUS_DREF": "3.5",
            "RECON_FOV_MARGIN_DEG": "10.0",
        },
        venv_python=Path("/tmp/venv/bin/python"),
        lingbot_repo=Path("/tmp/lingbot"),
        port=31000,
    )
    assert recon_custom == "lingbot_map2"
    for flag in (
        "--use-raw-first-frame",
        "--disable-intro-sweep",
        "--enable-metric-depth-anchor",
        "--no-pause-when-idle",
    ):
        assert flag in cmd_custom
    assert cmd_custom[cmd_custom.index("--quality") + 1] == "92"
    assert cmd_custom[cmd_custom.index("--preset") + 1] == "exact"
    assert cmd_custom[cmd_custom.index("--frame-num") + 1] == "1201"
    assert cmd_custom[cmd_custom.index("--default-image") + 1] == "/tmp/a.png"
    assert cmd_custom[cmd_custom.index("--metrics-out") + 1] == "/tmp/m.json"
    assert cmd_custom[cmd_custom.index("--recon-conf-threshold") + 1] == "1.2"
    assert cmd_custom[cmd_custom.index("--recon-window-steps") + 1] == "3"
    assert cmd_custom[cmd_custom.index("--recon-max-radius-dref") + 1] == "3.5"
    assert cmd_custom[cmd_custom.index("--recon-fov-margin-deg") + 1] == "10.0"


def test_recon_warm_flag_and_idle_wake_resets_chunk_gen_ms() -> None:
    from server.recon_3d import ReconConfig, StreamingRecon3D

    cfg = EngineConfig(
        backend="dry",
        width=256,
        height=144,
        chunk_size=2,
        frame_num=81,
        dry_chunk_seconds=0.01,
        pause_when_idle=True,
    )
    recon = StreamingRecon3D(ReconConfig(backend="dry", emit_min_interval_s=0.0))
    recon.start()
    engine = WorldEngine(cfg)
    captured = []
    engine.register_frame_callback(captured.append)
    engine.build_and_start()
    srv = RealtimeStreamingServer(engine, recon=recon)
    try:
        assert recon.is_warm is True
        assert srv.health_payload()["recon_warm"] is True

        # Wait longer than dry_chunk_seconds while idle so any stale _last_chunk_t0 would be obvious
        time.sleep(0.25)
        assert len(captured) == 0

        engine.set_client_active(True)
        engine.configure_session(prompt="Wake chunk_gen_ms check")
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and len(captured) < 6:
            time.sleep(0.02)
        assert len(captured) >= 6
        # Rollout chunk 0 after waking from idle pause must report 0.0, not the idle sleep duration (~250 ms)
        assert captured[0].chunk_gen_ms == 0.0
    finally:
        recon.close(timeout=3.0)
        engine.close(timeout=3.0)


def test_causal_zero_tail_vae_fastpath_exact_and_fallback() -> None:
    from server.world_engine import install_causal_zero_tail_vae_fastpath

    class _FakeVAE:
        def __init__(self, converged: bool = True) -> None:
            self.calls: list[int] = []
            self.converged = converged

        def encode(self, videos: list[np.ndarray]) -> list[np.ndarray]:
            out = []
            for u in videos:
                t = u.shape[1]
                self.calls.append(t)
                iters = 1 + (t - 1) // 4
                lat = np.zeros((4, iters, 2, 2), dtype=np.float32)
                lat[:, 0] = 3.0
                if iters > 1:
                    lat[:, 1] = 1.5
                if not self.converged and iters >= 2:
                    lat[:, -1] = 5.0
                out.append(lat)
            return out

    class _FakePipe:
        def __init__(self, converged: bool = True) -> None:
            self.vae = _FakeVAE(converged=converged)

    def _np_cat(tensors: list[np.ndarray], dim: int = 1) -> np.ndarray:
        return np.concatenate(tensors, axis=dim)

    # 1. Exact fast-path for zero-padded tail: 1201 frames only runs prefix=81, produces all 301 latents
    pipe = _FakePipe(converged=True)
    assert install_causal_zero_tail_vae_fastpath(pipe, prefix_iters=20, mean_tol=1e-3, max_tol=5e-2, cat_fn=_np_cat) is True
    assert install_causal_zero_tail_vae_fastpath(pipe) is False  # idempotent

    u_zero = np.zeros((3, 1201, 8, 8), dtype=np.float32)
    u_zero[:, 0] = 0.75
    res_fast = pipe.vae.encode([u_zero])[0]
    assert pipe.vae.calls == [81]
    assert res_fast.shape == (4, 301, 2, 2)
    assert np.allclose(res_fast[:, 0], 3.0)
    assert np.allclose(res_fast[:, 2:], 0.0)

    # 2. Non-zero tail falls back transparently to full encode
    u_nz = np.zeros((3, 1201, 8, 8), dtype=np.float32)
    u_nz[:, 10] = 0.25
    res_nz = pipe.vae.encode([u_nz])[0]
    assert pipe.vae.calls[-1] == 1201
    assert res_nz.shape == (4, 301, 2, 2)

    # 3. Non-converged prefix falls back transparently to full encode
    pipe_div = _FakePipe(converged=False)
    assert install_causal_zero_tail_vae_fastpath(pipe_div, prefix_iters=20, mean_tol=1e-3, max_tol=5e-2, cat_fn=_np_cat) is True
    res_div = pipe_div.vae.encode([u_zero])[0]
    assert pipe_div.vae.calls == [81, 1201]
    assert res_div.shape == (4, 301, 2, 2)
