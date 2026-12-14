"""Unit & E2E tests for server/recon_3d.py and dual-stream ws_server (`frame` + `map_update`)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import msgspec.msgpack
import numpy as np
import websockets

from server.recon_3d import MapUpdatePacket, ReconConfig, StreamingRecon3D, TemporalVoxelMap
from server.world_engine import EngineConfig, WorldEngine
from server.ws_server import RealtimeStreamingServer


def test_temporal_voxel_map_auto_scale_consensus_and_collision() -> None:
    vmap = TemporalVoxelMap(conf_threshold=1.5, min_hits=2, pixel_stride=2, max_stream_points=500)
    H, W = 48, 64
    K = np.array([[50.0, 0.0, W / 2.0], [0.0, 50.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgb = np.full((H, W, 3), 180, dtype=np.uint8)
    T = np.eye(4, dtype=np.float32)

    # Frame 1: plane at depth 0.5 with sky top strip (conf=1.0) and solid bottom (conf=2.5)
    depth1 = np.full((H, W), 0.5, dtype=np.float32)
    conf1 = np.broadcast_to(
        np.where(np.arange(H)[:, None] >= H // 2, 2.5, 1.0).astype(np.float32), (H, W)
    ).copy()
    near1, risk1 = vmap.integrate(depth1, conf1, rgb, K, T)
    assert vmap.d_ref is not None and abs(vmap.d_ref - 0.5) < 1e-3
    assert near1 > 0.8 and risk1 == 0.0

    # Frame 2: confirm same solid geometry -> voxels hit >= 2; add close obstacle in center cone
    depth2 = depth1.copy()
    depth2[H // 2 : H // 2 + 12, W // 2 - 6 : W // 2 + 6] = 0.08  # 0.16 * d_ref -> high collision risk!
    near2, risk2 = vmap.integrate(depth2, conf1, rgb, K, T)
    assert near2 < 0.25
    assert risk2 > 0.4

    xyz, cols, explored, consensus_n = vmap.snapshot()
    assert consensus_n > 0
    assert len(xyz) == len(cols) > 0
    assert 0.0 < explored <= 1.0

    vmap.clear()
    assert vmap.d_ref is None and len(vmap._voxels) == 0


def test_dual_stream_ws_server_emits_frames_and_map_updates() -> None:
    asyncio.run(_run_dual_stream())


async def _run_dual_stream() -> None:
    cfg = EngineConfig(backend="dry", width=160, height=96, chunk_size=2, frame_num=81, dry_chunk_seconds=0.02)
    recon_cfg = ReconConfig(backend="dry", emit_min_interval_s=0.01)

    engine = WorldEngine(cfg)
    engine.build_and_start()
    recon = StreamingRecon3D(recon_cfg)
    recon.start()

    srv = RealtimeStreamingServer(engine, recon=recon, max_send_queue=16)
    srv.attach_loop(asyncio.get_running_loop())

    async with websockets.serve(srv.handle_client, "127.0.0.1", 0, max_size=2**23) as ws_srv:
        port = ws_srv.sockets[0].getsockname()[1]
        url = f"ws://127.0.0.1:{port}/v1/realtime_video/generate"
        async with websockets.connect(url, max_size=2**23) as ws:
            await ws.send(msgspec.msgpack.encode({"type": "init", "prompt": "Ruins with pillars"}))
            ready = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
            assert ready["type"] == "ready"
            assert ready["recon_backend"] == "dry"

            n_frames = 0
            n_maps = 0
            while n_frames < 12 or n_maps < 2:
                msg = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=5.0))
                if msg["type"] == "frame":
                    n_frames += 1
                    if n_frames == 6:
                        await ws.send(msgspec.msgpack.encode({"type": "reset", "event_id": 1}))
                elif msg["type"] == "map_update":
                    n_maps += 1
                    assert isinstance(msg["points_xyz"], list)
                    assert 0.0 <= msg["explored_ratio"] <= 1.0
                    assert 0.0 <= msg["collision_risk"] <= 1.0
                    assert np.asarray(msg["pose_map_c2w"]).shape == (4, 4)

            assert n_frames >= 12 and n_maps >= 2
            assert engine.error is None and recon.error is None

    recon.close(timeout=5.0)
    engine.close(timeout=5.0)


def test_pose_map_c2w_translation_scaled_by_d_ref() -> None:
    recon = StreamingRecon3D(ReconConfig(backend="dry", emit_min_interval_s=0.0))
    recon._vmap.d_ref = 2.0
    captured: list[MapUpdatePacket] = []
    recon.register_map_callback(captured.append)

    pose_map = np.eye(4, dtype=np.float32)
    pose_map[:3, :3] = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32)
    pose_map[:3, 3] = np.array([1.0, -0.5, 2.0], dtype=np.float32)
    pose_orig = pose_map.copy()

    recon._maybe_emit(chunk_id=1, pose_map=pose_map, nearest_norm=0.8, risk=0.0, recon_ms=10.0, force=True)

    assert len(captured) == 1
    assert np.allclose(pose_map, pose_orig)
    emitted = np.asarray(captured[0].pose_map_c2w, dtype=np.float32)
    assert np.allclose(emitted[:3, :3], pose_orig[:3, :3], atol=1e-5)
    assert np.allclose(emitted[:3, 3], [0.5, -0.25, 1.0], atol=1e-5)


def test_process_map2_buffers_prefix_rgbs_and_clears_on_reset() -> None:
    H, W = 16, 16
    K = np.array([[16.0, 0.0, W / 2.0], [0.0, 16.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    class _FakeStream:
        def __init__(self) -> None:
            self.calls = 0

        def online(self, rgb_u8: np.ndarray, persistent: bool = True):
            self.calls += 1
            if self.calls < 3:
                return None
            poses = []
            for offset_x in (0.0, 10.0, 20.0):
                T = np.eye(4, dtype=np.float32)
                T[0, 3] = offset_x
                poses.append(T)
            return {
                "poses_c2w": poses,
                "intrinsics": [K, K, K],
                "depth": np.full((3, H, W, 1), 1.0, dtype=np.float32),
                "depth_conf": np.full((3, H, W), 2.5, dtype=np.float32),
            }

        def close(self) -> None:
            pass

    recon = StreamingRecon3D(ReconConfig(backend="dry", min_voxel_hits=1, pixel_stride=4, emit_min_interval_s=0.0))
    fake_stream = _FakeStream()
    recon._model = SimpleNamespace(
        config=SimpleNamespace(scale_frames=3),
        create_stream=lambda: _FakeStream(),
    )
    recon._stream = fake_stream

    captured: list[MapUpdatePacket] = []
    recon.register_map_callback(captured.append)

    red = np.broadcast_to(np.array([255, 0, 0], dtype=np.uint8), (H, W, 3)).copy()
    green = np.broadcast_to(np.array([0, 255, 0], dtype=np.uint8), (H, W, 3)).copy()
    blue = np.broadcast_to(np.array([0, 0, 255], dtype=np.uint8), (H, W, 3)).copy()

    recon._process_map2(chunk_id=0, rgb_u8=red)
    recon._process_map2(chunk_id=0, rgb_u8=green)
    assert len(recon._pending_rgbs) == 2
    assert len(captured) == 0

    recon._process_map2(chunk_id=0, rgb_u8=blue)
    assert len(recon._pending_rgbs) == 0
    assert len(captured) == 1

    unique_colors = {tuple(c) for c in captured[0].points_rgb}
    assert (255, 0, 0) in unique_colors
    assert (0, 255, 0) in unique_colors
    assert (0, 0, 255) in unique_colors

    # Pending buffer must also clear on world reset
    recon._reset_stream_state()
    recon._process_map2(chunk_id=1, rgb_u8=red)
    assert len(recon._pending_rgbs) == 1
    recon._reset_stream_state()
    assert len(recon._pending_rgbs) == 0


def test_joint_prefix_d_ref_ignores_sky_and_falls_back_to_top_quantile() -> None:
    H, W = 20, 20
    vmap = TemporalVoxelMap(conf_threshold=1.5, d_ref_min_valid_ratio=0.01, d_ref_fallback_quantile=0.80)

    # 85% sky/noise at depth=50.0 (conf=1.0), 15% solid structure at depth=0.8 (conf=2.5)
    depths, confs = [], []
    for _ in range(8):
        d = np.full((H, W), 50.0, dtype=np.float32)
        c = np.full((H, W), 1.0, dtype=np.float32)
        d[-3:, :] = 0.8
        c[-3:, :] = 2.5
        depths.append(d)
        confs.append(c)

    d_ref, out_scale = vmap.calibrate_from_prefix(depths, confs)
    assert abs(d_ref - 0.8) < 1e-4
    assert abs(out_scale - (1.0 / 0.8)) < 1e-4
    assert vmap.metric_calibrated is False

    # Fallback when all pixels have conf < 1.5: picks top-20% confidence quantile
    vmap.clear()
    d_fb = np.full((H, W), 30.0, dtype=np.float32)
    c_fb = np.full((H, W), 1.05, dtype=np.float32)
    d_fb[-4:, :] = 1.2  # 20% rows with highest confidence (1.4 < 1.5)
    c_fb[-4:, :] = 1.4
    d_ref_fb, _ = vmap.calibrate_from_prefix([d_fb] * 8, [c_fb] * 8)
    assert abs(d_ref_fb - 1.2) < 1e-4


def test_metric_depth_anchor_switch_scales_points_and_pose() -> None:
    H, W = 16, 16
    K = np.array([[16.0, 0.0, W / 2.0], [0.0, 16.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    class _MetricFakeStream:
        def __init__(self) -> None:
            self.calls = 0

        def online(self, rgb_u8: np.ndarray, persistent: bool = True):
            self.calls += 1
            if self.calls < 2:
                return None
            T0 = np.eye(4, dtype=np.float32)
            T1 = np.eye(4, dtype=np.float32)
            T1[2, 3] = 0.2
            return {
                "poses_c2w": [T0, T1],
                "intrinsics": [K, K],
                "depth": np.full((2, H, W, 1), 0.8, dtype=np.float32),
                "depth_conf": np.full((2, H, W), 2.5, dtype=np.float32),
            }

        def close(self) -> None:
            pass

    def _run_with_flag(enable_metric: bool) -> MapUpdatePacket:
        recon = StreamingRecon3D(
            ReconConfig(
                backend="dry",
                min_voxel_hits=1,
                pixel_stride=4,
                emit_min_interval_s=0.0,
                enable_metric_depth_anchor=enable_metric,
            )
        )
        recon._model = SimpleNamespace(config=SimpleNamespace(scale_frames=2), create_stream=lambda: _MetricFakeStream())
        recon._stream = _MetricFakeStream()
        recon.set_first_depth_m(np.full((32, 32), 4.0, dtype=np.float32))
        captured: list[MapUpdatePacket] = []
        recon.register_map_callback(captured.append)

        rgb = np.full((H, W, 3), 120, dtype=np.uint8)
        recon._process_map2(chunk_id=0, rgb_u8=rgb)
        recon._process_map2(chunk_id=0, rgb_u8=rgb)
        assert len(captured) == 1
        return captured[0]

    # Enabled: s_metric = 4.0 / 0.8 = 5.0 -> frame 0 z = 4.0 m, frame 1 z = (0.8 + 0.2) * 5.0 = 5.0 m
    pkt_metric = _run_with_flag(True)
    assert abs(pkt_metric.pose_map_c2w[2][3] - 1.0) < 1e-3
    assert len(pkt_metric.points_xyz) > 0
    assert all(abs(p[2] - 4.0) < 0.05 or abs(p[2] - 5.0) < 0.05 for p in pkt_metric.points_xyz)

    # Disabled: normalized by 1/d_ref = 1/0.8 = 1.25 -> pose z = 0.2 * 1.25 = 0.25
    pkt_norm = _run_with_flag(False)
    assert abs(pkt_norm.pose_map_c2w[2][3] - 0.25) < 1e-3
