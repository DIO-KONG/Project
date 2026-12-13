"""Unit & E2E tests for server/recon_3d.py and dual-stream ws_server (`frame` + `map_update`)."""
from __future__ import annotations

import asyncio

import msgspec.msgpack
import numpy as np
import websockets

from server.recon_3d import ReconConfig, StreamingRecon3D, TemporalVoxelMap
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
