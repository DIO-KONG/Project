"""Unit & E2E tests for `scripts/test_ws_client.py` scenario rig and diagnostic exporters."""
from __future__ import annotations

import asyncio
import csv
from pathlib import Path

import msgspec.msgpack
from PIL import Image
import pytest
import websockets

from scripts.test_ws_client import (
    RECORDING_MAGIC,
    SCENARIO_CHOICES,
    build_scenario_plan,
    iter_recording_entries,
    open_recording_writer,
    run_probe,
    write_ply,
    write_recording_entry,
)
from server.recon_3d import ReconConfig, StreamingRecon3D
from server.world_engine import EngineConfig, WorldEngine
from server.ws_server import RealtimeStreamingServer


def test_build_scenario_plan_all_modes() -> None:
    for sc in SCENARIO_CHOICES:
        plan_short = build_scenario_plan(sc, target_frames=64, test_reset=(sc == "default"))
        eids = [item["msg"]["event_id"] for item in plan_short]
        assert eids == list(range(1, len(plan_short) + 1))

    assert build_scenario_plan("idle", target_frames=64) == []

    default_no_reset = build_scenario_plan("default", target_frames=64, test_reset=False)
    assert len(default_no_reset) == 1
    assert default_no_reset[0]["at_frame"] == 16

    default_reset = build_scenario_plan("default", target_frames=64, test_reset=True)
    assert [x["msg"]["type"] for x in default_reset] == ["event", "reset"]

    full_canon = build_scenario_plan("full_suite", target_frames=192, test_reset=False)
    assert [x["at_frame"] for x in full_canon] == [16, 32, 56, 88, 112, 136, 152]
    assert [x["phase"] for x in full_canon] == [
        "post_intro_idle",
        "pitch_down_floor",
        "walk_forward_wall",
        "pitch_up_sky",
        "fast_spin_yaw",
        "dynamic_prompt",
        "hot_reset",
    ]
    assert full_canon[5]["msg"]["kind"] == "composite_input"
    assert full_canon[6]["msg"]["type"] == "reset"


def test_write_ply_and_recording_roundtrip(tmp_path: Path) -> None:
    ply_path = tmp_path / "cloud.ply"
    count = write_ply(
        ply_path,
        [[0.0, 1.5, -2.0], [3.25, -0.5, 4.0]],
        [[255, 10, 0], [0, 128, 300]],
    )
    assert count == 2
    lines = ply_path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "ply"
    assert "element vertex 2" in lines
    assert lines[-2].startswith("0.000000 1.500000 -2.000000 255 10 0")
    assert lines[-1].startswith("3.250000 -0.500000 4.000000 0 128 255")

    rec_path = tmp_path / "rec.msgpack"
    p1 = msgspec.msgpack.encode({"type": "ready", "width": 256, "height": 144})
    p2 = msgspec.msgpack.encode({"type": "frame", "frame_id": 1})
    with open_recording_writer(rec_path) as fp:
        write_recording_entry(fp, 0.01, p1)
        write_recording_entry(fp, 0.07, p2)

    assert rec_path.read_bytes().startswith(RECORDING_MAGIC)
    entries = list(iter_recording_entries(rec_path))
    assert len(entries) == 2
    assert pytest.approx(entries[0][0], abs=1e-6) == 0.01
    assert msgspec.msgpack.decode(entries[0][1])["type"] == "ready"
    assert msgspec.msgpack.decode(entries[1][1])["frame_id"] == 1

    bad_path = tmp_path / "bad.msgpack"
    bad_path.write_bytes(b"NOTVALID" + p1)
    with pytest.raises(ValueError, match="Invalid recording header"):
        list(iter_recording_entries(bad_path))


def test_run_probe_full_suite_exports_all_artifacts(tmp_path: Path) -> None:
    asyncio.run(_run_probe_exports_e2e(tmp_path))


async def _run_probe_exports_e2e(tmp_path: Path) -> None:
    seed_img = tmp_path / "seed_16_9.jpg"
    Image.new("RGB", (256, 144), (35, 90, 160)).save(seed_img, format="JPEG")
    export_dir = tmp_path / "exports"

    cfg = EngineConfig(
        backend="dry",
        width=256,
        height=144,
        chunk_size=2,
        frame_num=129,
        dry_chunk_seconds=0.06,
        pause_when_idle=True,
    )
    recon_cfg = ReconConfig(
        backend="dry",
        emit_min_interval_s=0.0,
        min_voxel_hits=1,
    )
    engine = WorldEngine(cfg)
    recon = StreamingRecon3D(recon_cfg)
    recon.start()
    engine.build_and_start()
    srv = RealtimeStreamingServer(engine, recon=recon, max_send_queue=16)
    srv.attach_loop(asyncio.get_running_loop())

    try:
        async with websockets.serve(
            srv.handle_client,
            "127.0.0.1",
            0,
            process_request=srv.process_request,
            max_size=2**23,
        ) as ws_srv:
            port = ws_srv.sockets[0].getsockname()[1]
            url = f"ws://127.0.0.1:{port}/v1/realtime_video/generate"
            report = await run_probe(
                url,
                target_frames=32,
                test_reset=True,
                out_path=None,
                first_frame_timeout=10.0,
                fmt="webp",
                quality=85,
                first_frame_path=seed_img,
                scenario="full_suite",
                export_dir=export_dir,
            )
    finally:
        recon.close(timeout=3.0)
        engine.close(timeout=3.0)

    assert report["frames_received"] == 32
    assert report["scenario"] == "full_suite"
    assert report["map_updates_received"] >= 1
    assert report["ack_latency_p50_ms"] is not None
    assert report["ply_points_written"] > 0

    for fname in ("summary.json", "frames.csv", "map_updates.csv", "pointcloud_final.ply", "video.mp4", "recording.msgpack"):
        fpath = export_dir / fname
        assert fpath.exists() and fpath.stat().st_size > 0, f"Missing or empty artifact: {fpath}"

    with open(export_dir / "frames.csv", newline="", encoding="utf-8") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 32
    phases = {r["phase"] for r in rows}
    assert "intro_sweep" in phases and "hot_reset" in phases

    with open(export_dir / "map_updates.csv", newline="", encoding="utf-8") as fp:
        map_rows = list(csv.DictReader(fp))
    assert len(map_rows) >= 1

    rec_types = [msgspec.msgpack.decode(raw)["type"] for _ts, raw in iter_recording_entries(export_dir / "recording.msgpack")]
    assert rec_types[0] == "ready"
    assert "frame" in rec_types and "map_update" in rec_types
