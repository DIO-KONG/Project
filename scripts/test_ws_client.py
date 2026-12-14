"""End-to-end WebSocket + MessagePack benchmark & smoke-test client (docs/protocol.md v0.2).

Works identically against:
  - `scripts/mock_server.py`
  - `server/ws_server.py --backend dry`
  - Real Colab G4 `server/ws_server.py --backend lingbot` over Cloudflare Named Tunnel (`wss://colab.diokong.com/v1/realtime_video/generate`)

Usage:
    ./.venv/bin/python scripts/test_ws_client.py --frames 64 --test-reset
    ./.venv/bin/python scripts/test_ws_client.py --frames 160 --out benchmarks/g4_ws_e2e.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import msgspec.msgpack
import websockets


async def run_probe(
    url: str,
    target_frames: int,
    test_reset: bool,
    out_path: str | None,
    first_frame_timeout: float = 360.0,
    fmt: str = "webp",
    quality: int = 88,
) -> dict:
    t_connect = time.monotonic()
    ttff_ms: float | None = None
    frame_intervals_ms: list[float] = []
    chunk_gen_ms_samples: list[float] = []
    encode_ms_samples: list[float] = []
    frame_sizes_kb: list[float] = []
    vram_samples: list[float] = []
    map_updates = 0
    map_recon_ms: list[float] = []
    last_map_summary: dict | None = None
    last_ack_event_id: int | None = None
    last_frame_ts: float | None = None
    reset_sent_ts: float | None = None
    reset_sent_chunk_id: int | None = None
    reset_latency_ms: float | None = None
    engine_name = "unknown"
    width = height = 0

    async with websockets.connect(url, max_size=2**23, ping_interval=30, ping_timeout=60) as ws:
        await ws.send(
            msgspec.msgpack.encode(
                {
                    "type": "init",
                    "session_id": "probe_session",
                    "prompt": "Ancient stone ruins under a clear twilight sky, crisp directional light.",
                    "size": "832x464",
                    "fps": 16,
                    "num_frames": 16,
                    "realtime_output_format": fmt,
                    "output_compression": quality,
                }
            )
        )

        # Wait for ready
        raw_ready = await asyncio.wait_for(ws.recv(), timeout=30.0)
        ready = msgspec.msgpack.decode(raw_ready)
        assert ready.get("type") == "ready", f"Expected ready, got {ready}"
        engine_name = str(ready.get("engine", "unknown"))
        width = int(ready.get("width", 0))
        height = int(ready.get("height", 0))
        print(
            f"[client] Connected to engine={engine_name} recon={ready.get('recon_backend', 'none')} "
            f"({width}x{height} @ {ready.get('fps')} FPS, warm={ready.get('warm')})"
        )
        if not ready.get("warm", True):
            print(
                f"[client] Engine is still warming/compiling; waiting up to {first_frame_timeout:.0f}s for first frame..."
            )

        # Send a movement action halfway through, and optionally test hot reset
        received = 0
        while received < target_frames:
            recv_timeout = first_frame_timeout if received == 0 else 60.0
            raw = await asyncio.wait_for(ws.recv(), timeout=recv_timeout)
            msg = msgspec.msgpack.decode(raw)
            mtype = msg.get("type")
            if mtype == "map_update":
                map_updates += 1
                if msg.get("recon_ms"):
                    map_recon_ms.append(float(msg["recon_ms"]))
                last_map_summary = {
                    "chunk_id": msg.get("chunk_id"),
                    "points_count": len(msg.get("points_xyz") or []),
                    "consensus_points": msg.get("consensus_points"),
                    "explored_ratio": msg.get("explored_ratio"),
                    "nearest_obstacle_dist": msg.get("nearest_obstacle_dist"),
                    "collision_risk": msg.get("collision_risk"),
                    "d_ref": msg.get("d_ref"),
                }
                continue
            if mtype != "frame":
                continue

            now = time.monotonic()
            if ttff_ms is None:
                ttff_ms = (now - t_connect) * 1000.0
            if last_frame_ts is not None:
                frame_intervals_ms.append((now - last_frame_ts) * 1000.0)
            last_frame_ts = now

            if reset_sent_ts is not None and reset_latency_ms is None and msg.get("frame_idx_in_chunk") == 0:
                if reset_sent_chunk_id is None or int(msg.get("chunk_id", -1)) > reset_sent_chunk_id:
                    reset_latency_ms = (now - reset_sent_ts) * 1000.0
            if msg.get("ack_event_id") is not None:
                last_ack_event_id = int(msg["ack_event_id"])

            tel = msg.get("telemetry") or {}
            if tel.get("chunk_gen_ms", 0) > 0:
                chunk_gen_ms_samples.append(float(tel["chunk_gen_ms"]))
            if "encode_ms" in tel:
                encode_ms_samples.append(float(tel["encode_ms"]))
            if tel.get("vram_used_gb", 0) > 0:
                vram_samples.append(float(tel["vram_used_gb"]))
            frame_sizes_kb.append(len(msg.get("image_bytes") or b"") / 1024.0)

            received += 1
            if received == max(4, target_frames // 4):
                await ws.send(
                    msgspec.msgpack.encode(
                        {
                            "type": "event",
                            "kind": "camera_actions",
                            "event_id": 1,
                            "payload": {
                                "mode": "state",
                                "transitions": [{"actions": ["W", "RIGHT"], "client_ts_ms": int(time.time() * 1000)}],
                            },
                        }
                    )
                )
            elif test_reset and received == max(8, target_frames // 2):
                reset_sent_ts = time.monotonic()
                reset_sent_chunk_id = int(msg.get("chunk_id", -1))
                await ws.send(msgspec.msgpack.encode({"type": "reset", "event_id": 2, "reason": "probe_reset"}))

    total_s = max(1e-6, (last_frame_ts or time.monotonic()) - t_connect)
    steady_s = sum(frame_intervals_ms) / 1000.0 if frame_intervals_ms else total_s
    eff_fps = (received - 1) / max(1e-6, steady_s) if received > 1 else 0.0

    def _p95(vals: list[float]) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(0.95 * len(s)))], 2)

    report = {
        "engine": engine_name,
        "url": url,
        "resolution": f"{width}x{height}",
        "frames_received": received,
        "ttff_ms": round(ttff_ms, 2) if ttff_ms is not None else None,
        "effective_fps": round(eff_fps, 2),
        "frame_interval_p50_ms": round(statistics.median(frame_intervals_ms), 2) if frame_intervals_ms else None,
        "frame_interval_p95_ms": _p95(frame_intervals_ms),
        "chunk_gen_p50_ms": round(statistics.median(chunk_gen_ms_samples), 2) if chunk_gen_ms_samples else None,
        "encode_p50_ms": round(statistics.median(encode_ms_samples), 2) if encode_ms_samples else None,
        "frame_size_avg_kb": round(statistics.mean(frame_sizes_kb), 2) if frame_sizes_kb else None,
        "bandwidth_mbps": round(statistics.mean(frame_sizes_kb) * eff_fps * 8 / 1024.0, 2) if frame_sizes_kb else None,
        "vram_max_gb": round(max(vram_samples), 2) if vram_samples else None,
        "reset_latency_ms": round(reset_latency_ms, 2) if reset_latency_ms is not None else None,
        "last_ack_event_id": last_ack_event_id,
        "map_updates_received": map_updates,
        "map_recon_p50_ms": round(statistics.median(map_recon_ms), 2) if map_recon_ms else None,
        "last_map_summary": last_map_summary,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(json.dumps(report, indent=2))
    if out_path:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[client] Saved benchmark report -> {out_path}")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="CSC4140 WebSocket E2E probe & benchmark client")
    p.add_argument("--url", default="ws://127.0.0.1:30000/v1/realtime_video/generate")
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--test-reset", action="store_true")
    p.add_argument("--first-frame-timeout", type=float, default=360.0)
    p.add_argument("--format", choices=["webp", "jpeg"], default="webp")
    p.add_argument("--quality", type=int, default=88)
    p.add_argument("--out", default=None)
    args = p.parse_args()
    asyncio.run(
        run_probe(
            args.url,
            args.frames,
            args.test_reset,
            args.out,
            args.first_frame_timeout,
            args.format,
            args.quality,
        )
    )


if __name__ == "__main__":
    main()
