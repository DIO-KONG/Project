"""Unit & E2E tests for server/recon_3d.py and dual-stream ws_server (`frame` + `map_update`)."""
from __future__ import annotations

import asyncio
import math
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

    # Frame 2: single-frame close obstacle flicker (1 frame < confirm=2, view_hits=1) is ignored
    depth2 = depth1.copy()
    depth2[H // 2 : H // 2 + 12, W // 2 - 6 : W // 2 + 6] = 0.08  # 0.16 * d_ref
    near2, risk2 = vmap.integrate(depth2, conf1, rgb, K, T)
    assert risk2 == 0.0

    # Frame 3: repeated observation confirms close obstacle (view_hits=2 & streak=2)
    near3, risk3 = vmap.integrate(depth2, conf1, rgb, K, T)
    assert near3 < 0.25
    assert risk3 > 0.4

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
            for offset_x in (0.0, 0.15, 0.30):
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


def test_same_frame_multiple_pixels_cannot_bypass_min_hits() -> None:
    vmap = TemporalVoxelMap(conf_threshold=1.5, min_hits=2, pixel_stride=1, voxel_size_ratio=0.5)
    H, W = 16, 16
    K = np.array([[64.0, 0.0, W / 2.0], [0.0, 64.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgb = np.full((H, W, 3), 200, dtype=np.uint8)
    depth = np.full((H, W), 1.0, dtype=np.float32)
    conf = np.full((H, W), 2.5, dtype=np.float32)
    T = np.eye(4, dtype=np.float32)

    vmap.integrate(depth, conf, rgb, K, T)
    assert len(vmap._voxels) > 0
    assert all(acc[0] == 1.0 for acc in vmap._voxels.values())
    assert any(acc[1] > 1.0 for acc in vmap._voxels.values())

    # Second frame brings true multi-frame view_hits to 2.0
    vmap.integrate(depth, conf, rgb, K, T)
    assert any(acc[0] == 2.0 for acc in vmap._voxels.values())
    _, _, _, consensus_n = vmap.snapshot()
    assert consensus_n > 0


def test_collision_ground_pitch_exclusion_near_clip_and_sky_recovery() -> None:
    H, W = 32, 32
    K = np.array([[50.0, 0.0, W / 2.0], [0.0, 50.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgb = np.full((H, W, 3), 128, dtype=np.uint8)
    vmap = TemporalVoxelMap(conf_threshold=1.5, min_hits=2, pixel_stride=2)
    vmap.calibrate_from_prefix([np.full((H, W), 1.0, dtype=np.float32)], [np.full((H, W), 2.5, dtype=np.float32)])

    # Pitch camera 60 deg downward toward ground at d=0.28 (< front_warn=0.32):
    # world-vertical offset dy_w > 0.18 excludes the floor -> risk stays 0.0!
    rad = math.radians(-60.0)
    T_pitch = np.eye(4, dtype=np.float32)
    T_pitch[:3, :3] = np.array(
        [[1.0, 0.0, 0.0], [0.0, math.cos(rad), -math.sin(rad)], [0.0, math.sin(rad), math.cos(rad)]],
        dtype=np.float32,
    )
    floor_depth = np.full((H, W), 0.28, dtype=np.float32)
    solid_conf = np.full((H, W), 2.5, dtype=np.float32)
    for _ in range(3):
        _, risk_floor = vmap.integrate(floor_depth, solid_conf, rgb, K, T_pitch)
    assert risk_floor == 0.0

    # Face-plant into wall closer than d_min=0.12 for 2 consecutive frames -> near_clip triggers!
    T_level = np.eye(4, dtype=np.float32)
    near_clip_depth = np.full((H, W), 0.04, dtype=np.float32)
    vmap.integrate(near_clip_depth, solid_conf, rgb, K, T_level)
    near_wall, risk_wall = vmap.integrate(near_clip_depth, solid_conf, rgb, K, T_level)
    assert near_wall < 0.12
    assert risk_wall > 0.5

    # Turn 180 deg away to pure open sky (conf=1.0) -> risk smoothly decays to ~0 and dist recovers
    T_away = np.eye(4, dtype=np.float32)
    T_away[:3, :3] = np.diag([-1.0, 1.0, -1.0])
    sky_depth = np.full((H, W), 5.0, dtype=np.float32)
    sky_conf = np.full((H, W), 1.0, dtype=np.float32)
    near_sky, risk_sky = 0.0, 1.0
    for _ in range(12):
        near_sky, risk_sky = vmap.query_only(sky_depth, sky_conf, K, T_away)
    assert near_sky == 8.0
    assert risk_sky < 0.05


def test_collision_360_body_envelope_for_strafe_and_reverse() -> None:
    H, W = 32, 32
    K = np.array([[40.0, 0.0, W / 2.0], [0.0, 40.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgb = np.full((H, W, 3), 160, dtype=np.uint8)
    vmap = TemporalVoxelMap(conf_threshold=1.5, min_hits=2, pixel_stride=2)
    vmap.calibrate_from_prefix([np.full((H, W), 1.0, dtype=np.float32)], [np.full((H, W), 2.5, dtype=np.float32)])

    # Map a solid vertical wall at z = 0.5 for 2 frames while facing +Z
    T_fwd = np.eye(4, dtype=np.float32)
    wall_depth = np.full((H, W), 0.5, dtype=np.float32)
    wall_conf = np.where(np.abs(np.arange(H)[:, None] - H / 2) <= 4, 2.5, 1.0).astype(np.float32)
    wall_conf = np.broadcast_to(wall_conf, (H, W)).copy()
    vmap.integrate(wall_depth, wall_conf, rgb, K, T_fwd)
    vmap.integrate(wall_depth, wall_conf, rgb, K, T_fwd)

    # Rotate 180 deg (-Z) and back up to z=0.40 (0.10*d_ref away from wall BEHIND camera);
    # current image shows only open sky, so only the 360-deg voxel body envelope detects the obstacle!
    T_back = np.eye(4, dtype=np.float32)
    T_back[:3, :3] = np.diag([-1.0, 1.0, -1.0])
    T_back[2, 3] = 0.40
    sky_depth = np.full((H, W), 5.0, dtype=np.float32)
    sky_conf = np.full((H, W), 1.0, dtype=np.float32)
    near_rev, risk_rev = vmap.query_only(sky_depth, sky_conf, K, T_back)
    assert near_rev <= 0.15
    assert risk_rev > 0.4


def test_steady_state_three_tier_persistent_gating() -> None:
    H, W = 16, 16
    K = np.array([[16.0, 0.0, W / 2.0], [0.0, 16.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    class _GatedFakeStream:
        def __init__(self) -> None:
            self.calls: list[bool] = []

        def online(self, rgb_u8: np.ndarray, persistent: bool = True):
            self.calls.append(persistent)
            n = 2 if len(self.calls) == 2 else 1
            if len(self.calls) < 2:
                return None
            return {
                "poses_c2w": [np.eye(4, dtype=np.float32) for _ in range(n)],
                "intrinsics": [K for _ in range(n)],
                "depth": np.full((n, H, W, 1), 1.0, dtype=np.float32),
                "depth_conf": np.full((n, H, W), 2.5, dtype=np.float32),
            }

        def close(self) -> None:
            pass

    recon = StreamingRecon3D(ReconConfig(backend="dry", emit_min_interval_s=0.0))
    stream = _GatedFakeStream()
    recon._model = SimpleNamespace(config=SimpleNamespace(scale_frames=2), create_stream=lambda: _GatedFakeStream())
    recon._stream = stream
    rgb = np.full((H, W, 3), 100, dtype=np.uint8)
    pose0 = np.eye(4, dtype=np.float32)

    # Prefix (2 frames -> both persistent)
    recon._process_map2(0, rgb, pose_cmd=pose0)
    recon._process_map2(0, rgb, pose_cmd=pose0)
    assert stream.calls == [True, True]
    assert recon._persistent_in_rollout == 2

    # Tier 3: identical static pose -> skipped completely, stream.online NOT called
    recon._process_map2(1, rgb, pose_cmd=pose0)
    assert recon.skipped_static_frames == 1
    assert len(stream.calls) == 2

    # Tier 2: small 5 deg yaw -> persistent=False query only, persistent count unchanged
    yaw5 = math.radians(5.0)
    pose_yaw = np.eye(4, dtype=np.float32)
    pose_yaw[:3, :3] = np.array(
        [[math.cos(yaw5), 0.0, math.sin(yaw5)], [0.0, 1.0, 0.0], [-math.sin(yaw5), 0.0, math.cos(yaw5)]],
        dtype=np.float32,
    )
    recon._process_map2(2, rgb, pose_cmd=pose_yaw)
    assert stream.calls == [True, True, False]
    assert recon.query_only_frames == 1
    assert recon._persistent_in_rollout == 2

    # Tier 1: translation 0.5 (>= 0.35) -> persistent=True
    pose_move = np.eye(4, dtype=np.float32)
    pose_move[2, 3] = 0.5
    recon._process_map2(3, rgb, pose_cmd=pose_move)
    assert stream.calls == [True, True, False, True]
    assert recon._persistent_in_rollout == 3


def test_snapshot_near_first_downsampling() -> None:
    vmap = TemporalVoxelMap(
        min_hits=1,
        max_stream_points=100,
        near_stream_radius_dref=2.5,
        near_stream_fraction=0.5,
    )
    vmap.d_ref = 1.0
    vmap.output_scale = 1.0
    vmap._last_pose_map = np.eye(4, dtype=np.float32)

    # 50 near voxels (z in [0.5, 1.48] <= 2.5) + 300 far voxels (z in [5.0, 20.0])
    for i in range(50):
        z = 0.5 + i * 0.02
        vmap._voxels[(0, 0, i)] = [2.0, 2.0, 0.0, 0.0, z * 2.0, 200.0, 100.0, 50.0, 1.0]
    for i in range(300):
        z = 5.0 + i * 0.05
        vmap._voxels[(0, 1, 100 + i)] = [2.0, 2.0, 0.0, 0.0, z * 2.0, 50.0, 100.0, 200.0, 1.0]

    xyz, _, _, consensus_n = vmap.snapshot()
    assert consensus_n == 350
    assert len(xyz) == 100
    near_in_out = [p for p in xyz if p[2] <= 2.5]
    far_in_out = [p for p in xyz if p[2] > 2.5]
    assert len(near_in_out) == 50
    assert len(far_in_out) == 50


def test_ego_frustum_and_sliding_window_pruning() -> None:
    H, W = 16, 16
    K = np.array([[16.0, 0.0, W / 2.0], [0.0, 16.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgb = np.full((H, W, 3), 150, dtype=np.uint8)
    vmap = TemporalVoxelMap(
        conf_threshold=1.15,
        collision_conf_threshold=1.5,
        min_hits=1,
        pixel_stride=4,
        sliding_window_steps=4,
        frustum_half_hfov_deg=60.0,
        frustum_half_vfov_deg=45.0,
        frustum_max_dist_dref=4.0,
        body_keep_radius_dref=0.60,
        target_explored_cells=100,
    )
    vmap.calibrate_from_prefix([np.full((H, W), 1.0, dtype=np.float32)], [np.full((H, W), 2.5, dtype=np.float32)])

    # Epoch 1: integrate front geometry at z=1.0 (> 0.60 body bubble) and close bubble point at z=0.40
    T_fwd = np.eye(4, dtype=np.float32)
    vmap.integrate(np.full((H, W), 1.0, dtype=np.float32), np.full((H, W), 2.5, dtype=np.float32), rgb, K, T_fwd)
    vmap._voxels[(900, 0, 900)] = [2.0, 2.0, 0.0, 0.0, 0.40 * 2.0, 200.0, 200.0, 200.0, float(vmap._epoch), 2.0]
    vmap._voxels[(901, 0, 901)] = [2.0, 2.0, 2.0 * 2.0, 0.0, 1.0 * 2.0, 200.0, 200.0, 200.0, float(vmap._epoch), 2.0]  # az=63.4deg > 60deg
    vmap._voxels[(902, 0, 902)] = [2.0, 2.0, 0.0, 0.0, 5.0 * 2.0, 200.0, 200.0, 200.0, float(vmap._epoch), 2.0]  # dist=5.0 > 4.0
    vmap._prune_ego_window(T_fwd)

    # Lateral > 60deg and too-far > 4.0*d_ref are pruned immediately; z=0.4 and front z=1.0 survive
    assert (901, 0, 901) not in vmap._voxels
    assert (902, 0, 902) not in vmap._voxels
    assert (900, 0, 900) in vmap._voxels
    front_keys_before = [k for k in vmap._voxels if k != (900, 0, 900)]
    assert len(front_keys_before) > 0
    _, _, explored_before, _ = vmap.snapshot()
    assert explored_before > 0.0

    # Turn 180 deg (-Z): z=1.0 behind camera (> body_keep_radius=0.60) is pruned, while z=0.40 inside bubble survives
    T_back = np.eye(4, dtype=np.float32)
    T_back[:3, :3] = np.diag([-1.0, 1.0, -1.0])
    vmap.query_only(np.full((H, W), 5.0, dtype=np.float32), np.full((H, W), 1.0, dtype=np.float32), K, T_back)
    assert all(k not in vmap._voxels for k in front_keys_before)
    assert (900, 0, 900) in vmap._voxels

    # Advance 5 epochs (> sliding_window_steps=4): old bubble voxel expires too, while explored_ratio stays monotonic
    for _ in range(5):
        vmap.integrate(np.full((H, W), 1.5, dtype=np.float32), np.full((H, W), 2.5, dtype=np.float32), rgb, K, T_back)
    assert (900, 0, 900) not in vmap._voxels
    _, _, explored_after, _ = vmap.snapshot()
    assert explored_after >= explored_before


def test_immediate_current_fov_snapshot_and_dual_confidence_collision() -> None:
    H, W = 24, 24
    K = np.array([[24.0, 0.0, W / 2.0], [0.0, 24.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rgb = np.full((H, W, 3), 90, dtype=np.uint8)
    rgb[..., 1] = 180
    T = np.eye(4, dtype=np.float32)

    vmap = TemporalVoxelMap(
        conf_threshold=1.15,
        collision_conf_threshold=1.5,
        min_hits=2,
        pixel_stride=2,
        include_current_frame_in_snapshot=True,
    )
    vmap.calibrate_from_prefix([np.full((H, W), 1.0, dtype=np.float32)], [np.full((H, W), 2.5, dtype=np.float32)])

    # Moderate-confidence foliage (conf=1.25 in [1.15, 1.5)) at close distance 0.20*d_ref:
    # must appear IMMEDIATELY in snapshot() on frame 1, yet NEVER trigger collision risk!
    foliage_d = np.full((H, W), 0.20, dtype=np.float32)
    foliage_c = np.full((H, W), 1.25, dtype=np.float32)
    for step in range(3):
        _, risk = vmap.integrate(foliage_d, foliage_c, rgb, K, T)
        assert risk == 0.0
        if step == 0:
            xyz1, _, _, cons1 = vmap.snapshot()
            assert cons1 == 0
            assert len(xyz1) > 0

    # Solid obstacle (conf=2.5 >= 1.5) requires 2 hits before triggering collision
    solid_c = np.full((H, W), 2.5, dtype=np.float32)
    _, risk_s1 = vmap.integrate(foliage_d, solid_c, rgb, K, T)
    assert risk_s1 == 0.0
    near_s2, risk_s2 = vmap.integrate(foliage_d, solid_c, rgb, K, T)
    assert near_s2 < 0.25
    assert risk_s2 > 0.4


def test_angular_stratified_snapshot_preserves_upper_and_far_regions() -> None:
    vmap = TemporalVoxelMap(
        min_hits=1,
        max_stream_points=500,
        near_stream_radius_dref=2.5,
        near_stream_fraction=0.5,
        snapshot_az_bins=16,
        snapshot_el_bins=10,
    )
    vmap.d_ref = 1.0
    vmap.output_scale = 1.0
    vmap._last_pose_map = np.eye(4, dtype=np.float32)
    vmap._epoch = 1

    # 2500 dense close bottom/ground voxels (all within 2.5 * d_ref)
    for i in range(2500):
        x = -0.8 + (i % 50) * (1.6 / 49.0)
        z = 0.5 + (i // 50) * (1.0 / 49.0)
        vmap._voxels[(0, 1, i)] = [2.0, 2.0, x * 2.0, 0.4 * 2.0, z * 2.0, 180.0, 140.0, 100.0, 1.0, 2.0]

    # 300 upper tree voxels (also within 2.5 * d_ref, farther than ground; old snapshot dropped 100% of these!)
    for i in range(300):
        x = -0.6 + (i % 30) * (1.2 / 29.0)
        z = 1.9 + (i // 30) * (0.4 / 9.0)
        vmap._voxels[(1, -1, 5000 + i)] = [2.0, 2.0, x * 2.0, -0.5 * 2.0, z * 2.0, 30.0, 180.0, 40.0, 1.0, 2.0]

    xyz, _, _, consensus_n = vmap.snapshot()
    assert consensus_n == 2800
    assert len(xyz) == 500
    upper_pts = [p for p in xyz if p[1] < 0.0]
    # 300/2800 = 10.7% of input (and farther than ground); angular stratification preserves >=50 vs 0 previously
    assert len(upper_pts) >= 50


def test_steady_state_queue_drops_stale_frames_but_preserves_prefix() -> None:
    recon = StreamingRecon3D(ReconConfig(backend="lingbot_map2"))
    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    pose = np.eye(4, dtype=np.float32).tolist()

    # During prefix acquisition, all 8 frames are preserved losslessly
    for cid in range(8):
        recon.on_keyframe(cid, 0, cid, rgb, pose)
    assert recon._queue.qsize() == 8
    while not recon._queue.empty():
        recon._queue.get_nowait()

    # In steady state, stale queued frames are dropped so only the newest frame remains
    recon._prefix_complete = True
    for cid in range(10, 15):
        recon.on_keyframe(cid, cid - 7, 0, rgb, pose)
    assert recon._queue.qsize() == 1
    assert recon._queue.get_nowait()[0] == 14

    # Hard world reset restores lossless prefix mode and empties queue
    recon.on_keyframe(15, 8, 0, rgb, pose)
    recon.on_world_reset(hard=True)
    assert recon._prefix_complete is False
    assert recon._queue.qsize() == 0


def test_query_only_refreshes_current_fov_without_mutating_voxels() -> None:
    H, W = 16, 16
    K = np.array([[16.0, 0.0, W / 2.0], [0.0, 16.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)

    class _QueryPreviewStream:
        def __init__(self) -> None:
            self.calls: list[bool] = []

        def online(self, rgb_u8: np.ndarray, persistent: bool = True):
            self.calls.append(persistent)
            n = 2 if len(self.calls) == 2 else 1
            if len(self.calls) < 2:
                return None
            T_yaw = np.eye(4, dtype=np.float32)
            rad = math.radians(8.0)
            T_yaw[:3, :3] = np.array(
                [[math.cos(rad), 0.0, math.sin(rad)], [0.0, 1.0, 0.0], [-math.sin(rad), 0.0, math.cos(rad)]],
                dtype=np.float32,
            )
            poses = [np.eye(4, dtype=np.float32), np.eye(4, dtype=np.float32)] if n == 2 else [T_yaw]
            conf_val = 2.5 if persistent else 1.3
            return {
                "poses_c2w": poses,
                "intrinsics": [K for _ in range(n)],
                "depth": np.full((n, H, W, 1), 1.0, dtype=np.float32),
                "depth_conf": np.full((n, H, W), conf_val, dtype=np.float32),
            }

        def close(self) -> None:
            pass

    recon = StreamingRecon3D(ReconConfig(backend="dry", emit_min_interval_s=0.0, pixel_stride=4))
    stream = _QueryPreviewStream()
    recon._model = SimpleNamespace(config=SimpleNamespace(scale_frames=2), create_stream=lambda: _QueryPreviewStream())
    recon._stream = stream
    captured: list[MapUpdatePacket] = []
    recon.register_map_callback(captured.append)

    green = np.broadcast_to(np.array([0, 200, 0], dtype=np.uint8), (H, W, 3)).copy()
    red = np.broadcast_to(np.array([255, 0, 0], dtype=np.uint8), (H, W, 3)).copy()
    pose0 = np.eye(4, dtype=np.float32)

    recon._process_map2(0, green, pose_cmd=pose0)
    recon._process_map2(0, green, pose_cmd=pose0)
    vox_after_prefix = len(recon._vmap._voxels)
    assert recon._persistent_in_rollout == 2

    yaw8 = math.radians(8.0)
    pose_yaw = np.eye(4, dtype=np.float32)
    pose_yaw[:3, :3] = np.array(
        [[math.cos(yaw8), 0.0, math.sin(yaw8)], [0.0, 1.0, 0.0], [-math.sin(yaw8), 0.0, math.cos(yaw8)]],
        dtype=np.float32,
    )
    recon._process_map2(1, red, pose_cmd=pose_yaw)
    assert recon.query_only_frames == 1
    assert recon._persistent_in_rollout == 2
    assert len(recon._vmap._voxels) == vox_after_prefix
    assert any(tuple(c) == (255, 0, 0) for c in captured[-1].points_rgb)
