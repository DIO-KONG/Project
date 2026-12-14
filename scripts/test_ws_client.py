"""End-to-end WebSocket + MessagePack benchmark, scenario probe, & diagnostic client (docs/protocol.md v0.2).

Works identically against:
  - `scripts/mock_server.py`
  - `server/ws_server.py --backend dry`
  - Real Colab G4 `server/ws_server.py --backend lingbot` over Cloudflare Named Tunnel (`wss://colab.diokong.com/v1/realtime_video/generate`)

Usage:
    ./.venv/bin/python scripts/test_ws_client.py --frames 64 --test-reset
    ./.venv/bin/python scripts/test_ws_client.py --frames 160 --out benchmarks/g4_ws_e2e.json
    ./.venv/bin/python scripts/test_ws_client.py --url wss://colab.diokong.com/v1/realtime_video/generate --scenario full_suite --frames 192 --export-dir benchmarks/runs/full_suite
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import io
import json
import shutil
import statistics
import struct
import subprocess
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, BinaryIO

import msgspec.msgpack
from PIL import Image
import websockets

RECORDING_MAGIC = b"C414REC1"
_REC_HEADER_STRUCT = struct.Struct("<dI")

SCENARIO_CHOICES = (
    "default",
    "idle",
    "full_suite",
    "walk_wall",
    "pitch_floor",
    "sky_recovery",
    "fast_spin",
)

DEFAULT_PROMPT = "Ancient stone ruins under a clear twilight sky, crisp directional light."
DYNAMIC_PROMPT = "Stormy twilight ruins illuminated by amber lightning flashes, crisp directional lighting."

FRAMES_CSV_HEADER = [
    "frame_seq",
    "rel_ts_s",
    "phase",
    "chunk_id",
    "frame_idx_in_chunk",
    "frame_id",
    "ack_event_id",
    "interval_ms",
    "chunk_gen_ms",
    "encode_ms",
    "size_kb",
    "vram_used_gb",
    "pose_tx",
    "pose_ty",
    "pose_tz",
]

MAP_CSV_HEADER = [
    "map_seq",
    "rel_ts_s",
    "phase",
    "chunk_id",
    "points_count",
    "consensus_points",
    "total_voxels",
    "explored_ratio",
    "nearest_obstacle_dist",
    "collision_risk",
    "d_ref",
    "recon_ms",
    "map_tx",
    "map_ty",
    "map_tz",
]


def open_recording_writer(path: Path) -> BinaryIO:
    """Open a binary recording stream prefixed by `RECORDING_MAGIC`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fp = open(path, "wb")
    fp.write(RECORDING_MAGIC)
    return fp


def write_recording_entry(fp: BinaryIO, rel_ts_s: float, raw: bytes) -> None:
    """Append a `(rel_ts_s, raw)` MessagePack wire frame to a recording stream."""
    fp.write(_REC_HEADER_STRUCT.pack(float(rel_ts_s), len(raw)))
    fp.write(raw)


def iter_recording_entries(path: Path) -> Iterator[tuple[float, bytes]]:
    """Yield `(rel_ts_s, raw_msgpack_bytes)` entries from a recorded session file."""
    with open(path, "rb") as fp:
        magic = fp.read(len(RECORDING_MAGIC))
        if magic != RECORDING_MAGIC:
            raise ValueError(f"Invalid recording header in {path}: expected {RECORDING_MAGIC!r}, got {magic!r}")
        while True:
            hdr = fp.read(_REC_HEADER_STRUCT.size)
            if not hdr:
                break
            if len(hdr) != _REC_HEADER_STRUCT.size:
                raise ValueError(f"Truncated recording entry header in {path}")
            rel_ts_s, length = _REC_HEADER_STRUCT.unpack(hdr)
            raw = fp.read(length)
            if len(raw) != length:
                raise ValueError(f"Truncated recording payload in {path} (expected {length} bytes, got {len(raw)})")
            yield rel_ts_s, raw


def write_ply(
    path: Path,
    points_xyz: Sequence[Sequence[float]],
    points_rgb: Sequence[Sequence[int]] | None = None,
) -> int:
    """Write colored 3D points to an ASCII `.ply` file and return the vertex count."""
    n = len(points_xyz)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        fp.write("ply\n")
        fp.write("format ascii 1.0\n")
        fp.write(f"element vertex {n}\n")
        fp.write("property float x\n")
        fp.write("property float y\n")
        fp.write("property float z\n")
        fp.write("property uchar red\n")
        fp.write("property uchar green\n")
        fp.write("property uchar blue\n")
        fp.write("end_header\n")
        for idx, pt in enumerate(points_xyz):
            x, y, z = float(pt[0]), float(pt[1]), float(pt[2])
            if points_rgb is not None and idx < len(points_rgb):
                rgb = points_rgb[idx]
                r = max(0, min(255, int(rgb[0])))
                g = max(0, min(255, int(rgb[1])))
                b = max(0, min(255, int(rgb[2])))
            else:
                r = g = b = 220
            fp.write(f"{x:.6f} {y:.6f} {z:.6f} {r} {g} {b}\n")
    return n


def _cam_action_event(
    actions: Sequence[str],
    *,
    mouse_dx: float = 0.0,
    mouse_dy: float = 0.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "mode": "state",
        "transitions": [{"actions": list(actions), "client_ts_ms": int(time.time() * 1000)}],
    }
    if mouse_dx:
        payload["mouse_dx"] = float(mouse_dx)
    if mouse_dy:
        payload["mouse_dy"] = float(mouse_dy)
    return {
        "type": "event",
        "kind": "camera_actions",
        "payload": payload,
    }


def build_scenario_plan(scenario: str, target_frames: int, test_reset: bool = False) -> list[dict[str, Any]]:
    """Build deterministic frame-indexed protocol event triggers for a named test scenario."""
    if scenario not in SCENARIO_CHOICES:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIO_CHOICES}")

    plan: list[dict[str, Any]] = []
    if scenario == "default":
        plan.append(
            {
                "at_frame": max(4, target_frames // 4),
                "phase": "walk_right",
                "msg": _cam_action_event(["W", "RIGHT"]),
            }
        )
        if test_reset:
            plan.append(
                {
                    "at_frame": max(8, target_frames // 2),
                    "phase": "hot_reset",
                    "msg": {"type": "reset", "reason": "probe_reset"},
                }
            )
    elif scenario == "idle":
        pass
    elif scenario == "walk_wall":
        plan.append(
            {
                "at_frame": 16,
                "phase": "walk_wall",
                "msg": _cam_action_event(["W"]),
            }
        )
    elif scenario == "pitch_floor":
        plan.append(
            {
                "at_frame": 16,
                "phase": "pitch_floor",
                "msg": _cam_action_event(["W"], mouse_dy=260.0),
            }
        )
    elif scenario == "sky_recovery":
        plan.append(
            {
                "at_frame": 16,
                "phase": "walk_approach",
                "msg": _cam_action_event(["W"], mouse_dy=120.0),
            }
        )
        plan.append(
            {
                "at_frame": max(24, target_frames // 2),
                "phase": "sky_recovery",
                "msg": _cam_action_event([], mouse_dy=-420.0),
            }
        )
    elif scenario == "fast_spin":
        for frame_idx in range(16, max(17, target_frames), 8):
            plan.append(
                {
                    "at_frame": frame_idx,
                    "phase": "fast_spin",
                    "msg": _cam_action_event(["D", "RIGHT"], mouse_dx=300.0),
                }
            )
    elif scenario == "full_suite":
        if target_frames >= 160:
            t1, t2, t3, t4, t5, t6, t7 = 16, 32, 56, 88, 112, 136, 152
        else:
            t1 = max(4, int(target_frames * 0.10))
            t2 = max(t1 + 2, int(target_frames * 0.20))
            t3 = max(t2 + 2, int(target_frames * 0.35))
            t4 = max(t3 + 2, int(target_frames * 0.55))
            t5 = max(t4 + 2, int(target_frames * 0.70))
            t6 = max(t5 + 2, int(target_frames * 0.85))
            t7 = max(t6 + 2, int(target_frames * 0.92))

        plan.extend(
            [
                {"at_frame": t1, "phase": "post_intro_idle", "msg": _cam_action_event([])},
                {"at_frame": t2, "phase": "pitch_down_floor", "msg": _cam_action_event(["W"], mouse_dy=220.0)},
                {
                    "at_frame": t3,
                    "phase": "walk_forward_wall",
                    "msg": _cam_action_event(["W", "SHIFT"], mouse_dy=-220.0),
                },
                {"at_frame": t4, "phase": "pitch_up_sky", "msg": _cam_action_event([], mouse_dy=-380.0)},
                {
                    "at_frame": t5,
                    "phase": "fast_spin_yaw",
                    "msg": _cam_action_event(["D", "RIGHT"], mouse_dx=280.0, mouse_dy=380.0),
                },
                {
                    "at_frame": t6,
                    "phase": "dynamic_prompt",
                    "msg": {
                        "type": "event",
                        "kind": "composite_input",
                        "payload": {
                            "input_types": ["prompt", "camera_actions"],
                            "prompt": DYNAMIC_PROMPT,
                            "camera_actions": [["W"], ["W"], ["W"], ["W"]],
                        },
                    },
                },
            ]
        )
        if test_reset or target_frames >= 160:
            plan.append(
                {
                    "at_frame": t7,
                    "phase": "hot_reset",
                    "msg": {"type": "reset", "reason": "full_suite_reset"},
                }
            )

    for eid, item in enumerate(plan, start=1):
        item["msg"]["event_id"] = eid
    return plan


class _VideoSink:
    """Streams decoded RGB frames into an MP4 file via `ffmpeg` (with OpenCV fallback)."""

    def __init__(self, path: Path, width: int, height: int, fps: int) -> None:
        self.path = path
        self.width = max(2, int(width) & ~1 if int(width) > 1 else 2)
        self.height = max(2, int(height) & ~1 if int(height) > 1 else 2)
        self.fps = max(1, int(fps))
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: Any = None
        self._backend = "none"

        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                str(self.fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.path),
            ]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            self._backend = "ffmpeg"
        else:
            import cv2

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(str(self.path), fourcc, float(self.fps), (self.width, self.height))
            if not self._cv_writer.isOpened():
                raise RuntimeError(f"Failed to open OpenCV VideoWriter for {self.path}")
            self._backend = "opencv"

    def write_encoded(self, image_bytes: bytes) -> None:
        if not image_bytes:
            return
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb_img = img.convert("RGB")
            if rgb_img.size != (self.width, self.height):
                rgb_img = rgb_img.resize((self.width, self.height), Image.Resampling.BILINEAR)
            if self._proc is not None:
                assert self._proc.stdin is not None
                self._proc.stdin.write(rgb_img.tobytes())
            elif self._cv_writer is not None:
                import cv2
                import numpy as np

                bgr = cv2.cvtColor(np.asarray(rgb_img, dtype=np.uint8), cv2.COLOR_RGB2BGR)
                self._cv_writer.write(bgr)

    def close(self) -> None:
        if self._proc is not None:
            err_bytes = b""
            try:
                if self._proc.stdin is not None and not self._proc.stdin.closed:
                    self._proc.stdin.close()
                if self._proc.stderr is not None:
                    err_bytes = self._proc.stderr.read()
                rc = self._proc.wait(timeout=30)
                if rc != 0:
                    raise RuntimeError(f"ffmpeg failed (rc={rc}): {err_bytes.decode('utf-8', errors='replace')}")
            finally:
                self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def _resolve_output_paths(
    *,
    export_dir: str | Path | None,
    out_path: str | Path | None,
    save_video: str | Path | None,
    save_ply: str | Path | None,
    save_frames_csv: str | Path | None,
    save_map_csv: str | Path | None,
    record_msgpack: str | Path | None,
) -> dict[str, Path | None]:
    base = Path(export_dir) if export_dir else None
    if base is not None:
        base.mkdir(parents=True, exist_ok=True)
    return {
        "out": Path(out_path) if out_path else (base / "summary.json" if base else None),
        "video": Path(save_video) if save_video else (base / "video.mp4" if base else None),
        "ply": Path(save_ply) if save_ply else (base / "pointcloud_final.ply" if base else None),
        "frames_csv": Path(save_frames_csv) if save_frames_csv else (base / "frames.csv" if base else None),
        "map_csv": Path(save_map_csv) if save_map_csv else (base / "map_updates.csv" if base else None),
        "record_msgpack": Path(record_msgpack) if record_msgpack else (base / "recording.msgpack" if base else None),
    }


def _pose_translation(pose: Any) -> tuple[float | str, float | str, float | str]:
    if isinstance(pose, (list, tuple)) and len(pose) >= 3:
        try:
            return round(float(pose[0][3]), 6), round(float(pose[1][3]), 6), round(float(pose[2][3]), 6)
        except (IndexError, TypeError, ValueError):
            pass
    return "", "", ""


async def run_probe(
    url: str,
    target_frames: int,
    test_reset: bool,
    out_path: str | Path | None,
    first_frame_timeout: float = 360.0,
    fmt: str = "webp",
    quality: int = 88,
    *,
    prompt: str = DEFAULT_PROMPT,
    first_frame_path: str | Path | None = None,
    first_depth_path: str | Path | None = None,
    scenario: str = "default",
    save_video: str | Path | None = None,
    save_ply: str | Path | None = None,
    save_frames_csv: str | Path | None = None,
    save_map_csv: str | Path | None = None,
    record_msgpack: str | Path | None = None,
    export_dir: str | Path | None = None,
) -> dict:
    paths = _resolve_output_paths(
        export_dir=export_dir,
        out_path=out_path,
        save_video=save_video,
        save_ply=save_ply,
        save_frames_csv=save_frames_csv,
        save_map_csv=save_map_csv,
        record_msgpack=record_msgpack,
    )
    triggers = build_scenario_plan(scenario, target_frames, test_reset=test_reset)
    trigger_idx = 0

    init_msg: dict[str, Any] = {
        "type": "init",
        "session_id": f"probe_{scenario}",
        "prompt": prompt,
        "size": "832x464",
        "fps": 16,
        "num_frames": 16,
        "realtime_output_format": fmt,
        "output_compression": quality,
    }
    if first_frame_path is not None:
        init_msg["first_frame"] = Path(first_frame_path).read_bytes()
    if first_depth_path is not None:
        init_msg["first_depth_m"] = Path(first_depth_path).read_bytes()

    t_connect = time.monotonic()
    ttff_ms: float | None = None
    frame_intervals_ms: list[float] = []
    chunk_gen_ms_samples: list[float] = []
    encode_ms_samples: list[float] = []
    frame_sizes_kb: list[float] = []
    vram_samples: list[float] = []
    ack_latencies_ms: list[float] = []
    sent_event_ts: dict[int, float] = {}

    map_updates = 0
    map_recon_ms: list[float] = []
    last_map_summary: dict | None = None
    latest_points_xyz: list[list[float]] = []
    latest_points_rgb: list[list[int]] = []
    last_ack_event_id: int | None = None
    last_frame_ts: float | None = None
    reset_sent_ts: float | None = None
    reset_sent_chunk_id: int | None = None
    reset_latency_ms: float | None = None
    engine_name = "unknown"
    width = height = 0
    fps = 16
    current_phase = "intro_sweep" if scenario == "full_suite" else ("idle" if scenario == "idle" else "init")

    rec_fp = open_recording_writer(paths["record_msgpack"]) if paths["record_msgpack"] else None
    frames_csv_fp = None
    frames_writer = None
    if paths["frames_csv"] is not None:
        paths["frames_csv"].parent.mkdir(parents=True, exist_ok=True)
        frames_csv_fp = open(paths["frames_csv"], "w", newline="", encoding="utf-8")
        frames_writer = csv.writer(frames_csv_fp)
        frames_writer.writerow(FRAMES_CSV_HEADER)

    map_csv_fp = None
    map_writer = None
    if paths["map_csv"] is not None:
        paths["map_csv"].parent.mkdir(parents=True, exist_ok=True)
        map_csv_fp = open(paths["map_csv"], "w", newline="", encoding="utf-8")
        map_writer = csv.writer(map_csv_fp)
        map_writer.writerow(MAP_CSV_HEADER)

    video_sink: _VideoSink | None = None
    received = 0
    try:
        async with websockets.connect(url, max_size=2**23, ping_interval=30, ping_timeout=60) as ws:
            await ws.send(msgspec.msgpack.encode(init_msg))

            raw_ready = await asyncio.wait_for(ws.recv(), timeout=30.0)
            ready = msgspec.msgpack.decode(raw_ready)
            if ready.get("type") == "error":
                raise RuntimeError(f"Server rejected init request: {ready}")
            assert ready.get("type") == "ready", f"Expected ready, got {ready}"
            if rec_fp is not None:
                write_recording_entry(rec_fp, time.monotonic() - t_connect, raw_ready)

            engine_name = str(ready.get("engine", "unknown"))
            width = int(ready.get("width", 0))
            height = int(ready.get("height", 0))
            fps = int(ready.get("fps", 16))
            print(
                f"[client] Connected to engine={engine_name} recon={ready.get('recon_backend', 'none')} "
                f"({width}x{height} @ {fps} FPS, warm={ready.get('warm')}, scenario={scenario})"
            )
            if not ready.get("warm", True):
                print(
                    f"[client] Engine is still warming/compiling; waiting up to {first_frame_timeout:.0f}s for first frame..."
                )

            if paths["video"] is not None and width > 0 and height > 0:
                video_sink = _VideoSink(paths["video"], width, height, fps)

            while received < target_frames:
                recv_timeout = first_frame_timeout if received == 0 else 60.0
                raw = await asyncio.wait_for(ws.recv(), timeout=recv_timeout)
                now = time.monotonic()
                rel_ts_s = now - t_connect
                msg = msgspec.msgpack.decode(raw)
                mtype = msg.get("type")
                if mtype == "error":
                    raise RuntimeError(f"Server error packet: {msg}")
                if mtype in ("frame", "map_update") and rec_fp is not None:
                    write_recording_entry(rec_fp, rel_ts_s, raw)

                if mtype == "map_update":
                    map_updates += 1
                    recon_ms_val = msg.get("recon_ms")
                    if recon_ms_val:
                        map_recon_ms.append(float(recon_ms_val))
                    pts_xyz = msg.get("points_xyz") or []
                    pts_rgb = msg.get("points_rgb") or []
                    if pts_xyz:
                        latest_points_xyz = pts_xyz
                        latest_points_rgb = pts_rgb
                    last_map_summary = {
                        "chunk_id": msg.get("chunk_id"),
                        "points_count": len(pts_xyz),
                        "consensus_points": msg.get("consensus_points"),
                        "total_voxels": msg.get("total_voxels"),
                        "explored_ratio": msg.get("explored_ratio"),
                        "nearest_obstacle_dist": msg.get("nearest_obstacle_dist"),
                        "collision_risk": msg.get("collision_risk"),
                        "d_ref": msg.get("d_ref"),
                    }
                    if map_writer is not None:
                        mtx, mty, mtz = _pose_translation(msg.get("pose_map_c2w"))
                        map_writer.writerow(
                            [
                                map_updates,
                                f"{rel_ts_s:.4f}",
                                current_phase,
                                msg.get("chunk_id"),
                                len(pts_xyz),
                                msg.get("consensus_points"),
                                msg.get("total_voxels"),
                                msg.get("explored_ratio"),
                                msg.get("nearest_obstacle_dist"),
                                msg.get("collision_risk"),
                                msg.get("d_ref"),
                                recon_ms_val,
                                mtx,
                                mty,
                                mtz,
                            ]
                        )
                    continue

                if mtype != "frame":
                    continue

                if ttff_ms is None:
                    ttff_ms = rel_ts_s * 1000.0
                interval_ms: float | str = ""
                if last_frame_ts is not None:
                    interval_val = (now - last_frame_ts) * 1000.0
                    frame_intervals_ms.append(interval_val)
                    interval_ms = f"{interval_val:.3f}"
                last_frame_ts = now

                if reset_sent_ts is not None and reset_latency_ms is None and msg.get("frame_idx_in_chunk") == 0:
                    if reset_sent_chunk_id is None or int(msg.get("chunk_id", -1)) > reset_sent_chunk_id:
                        reset_latency_ms = (now - reset_sent_ts) * 1000.0

                ack_eid = msg.get("ack_event_id")
                if ack_eid is not None:
                    last_ack_event_id = int(ack_eid)
                    for pending_eid in sorted(sent_event_ts):
                        if last_ack_event_id >= pending_eid:
                            ack_latencies_ms.append((now - sent_event_ts.pop(pending_eid)) * 1000.0)

                tel = msg.get("telemetry") or {}
                chunk_gen_ms = float(tel.get("chunk_gen_ms", 0.0) or 0.0)
                encode_ms = float(tel.get("encode_ms", 0.0) or 0.0)
                vram_used_gb = float(tel.get("vram_used_gb", 0.0) or 0.0)
                if chunk_gen_ms > 0:
                    chunk_gen_ms_samples.append(chunk_gen_ms)
                if "encode_ms" in tel:
                    encode_ms_samples.append(encode_ms)
                if vram_used_gb > 0:
                    vram_samples.append(vram_used_gb)
                img_bytes = msg.get("image_bytes") or b""
                size_kb = len(img_bytes) / 1024.0
                frame_sizes_kb.append(size_kb)
                if video_sink is not None:
                    video_sink.write_encoded(img_bytes)

                received += 1
                if frames_writer is not None:
                    ptx, pty, ptz = _pose_translation(msg.get("pose_c2w"))
                    frames_writer.writerow(
                        [
                            received,
                            f"{rel_ts_s:.4f}",
                            current_phase,
                            msg.get("chunk_id"),
                            msg.get("frame_idx_in_chunk"),
                            msg.get("frame_id"),
                            last_ack_event_id if last_ack_event_id is not None else "",
                            interval_ms,
                            round(chunk_gen_ms, 3),
                            round(encode_ms, 3),
                            round(size_kb, 3),
                            round(vram_used_gb, 3),
                            ptx,
                            pty,
                            ptz,
                        ]
                    )

                while trigger_idx < len(triggers) and received >= triggers[trigger_idx]["at_frame"]:
                    trig = triggers[trigger_idx]
                    trigger_idx += 1
                    current_phase = trig["phase"]
                    out_msg = trig["msg"]
                    eid = out_msg.get("event_id")
                    if isinstance(eid, int):
                        sent_event_ts[eid] = time.monotonic()
                    if out_msg.get("type") == "reset":
                        reset_sent_ts = time.monotonic()
                        reset_sent_chunk_id = int(msg.get("chunk_id", -1))
                    await ws.send(msgspec.msgpack.encode(out_msg))
    finally:
        if video_sink is not None:
            video_sink.close()
        if rec_fp is not None:
            rec_fp.close()
        if frames_csv_fp is not None:
            frames_csv_fp.close()
        if map_csv_fp is not None:
            map_csv_fp.close()

    ply_points_written = 0
    if paths["ply"] is not None and latest_points_xyz:
        ply_points_written = write_ply(paths["ply"], latest_points_xyz, latest_points_rgb)

    total_s = max(1e-6, (last_frame_ts or time.monotonic()) - t_connect)
    steady_s = sum(frame_intervals_ms) / 1000.0 if frame_intervals_ms else total_s
    eff_fps = (received - 1) / max(1e-6, steady_s) if received > 1 else 0.0

    def _p95(vals: list[float]) -> float | None:
        if not vals:
            return None
        s = sorted(vals)
        return round(s[min(len(s) - 1, int(0.95 * len(s)))], 2)

    exported = {k: str(v) for k, v in paths.items() if v is not None and v.exists()}
    report = {
        "engine": engine_name,
        "scenario": scenario,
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
        "ack_latency_p50_ms": round(statistics.median(ack_latencies_ms), 2) if ack_latencies_ms else None,
        "reset_latency_ms": round(reset_latency_ms, 2) if reset_latency_ms is not None else None,
        "last_ack_event_id": last_ack_event_id,
        "map_updates_received": map_updates,
        "map_recon_p50_ms": round(statistics.median(map_recon_ms), 2) if map_recon_ms else None,
        "last_map_summary": last_map_summary,
        "ply_points_written": ply_points_written,
        "exported_artifacts": exported,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(json.dumps(report, indent=2))
    if paths["out"] is not None:
        paths["out"].parent.mkdir(parents=True, exist_ok=True)
        paths["out"].write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[client] Saved benchmark report -> {paths['out']}")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="CSC4140 WebSocket E2E probe, scenario rig & diagnostic exporter")
    p.add_argument("--url", default="ws://127.0.0.1:30000/v1/realtime_video/generate")
    p.add_argument("--frames", type=int, default=64)
    p.add_argument("--test-reset", action="store_true")
    p.add_argument("--first-frame-timeout", type=float, default=360.0)
    p.add_argument("--format", choices=["webp", "jpeg"], default="webp")
    p.add_argument("--quality", type=int, default=88)
    p.add_argument("--out", default=None)
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--first-frame", default=None, help="Optional 16:9 image path for init.first_frame")
    p.add_argument("--first-depth", default=None, help="Optional .npy or LE float32 depth path for init.first_depth_m")
    p.add_argument("--scenario", choices=SCENARIO_CHOICES, default="default")
    p.add_argument("--save-video", default=None, help="Save streamed frames as an .mp4 video")
    p.add_argument("--save-ply", default=None, help="Save latest non-empty map_update point cloud as .ply")
    p.add_argument("--save-frames-csv", default=None, help="Save per-frame telemetry CSV")
    p.add_argument("--save-map-csv", default=None, help="Save per-map_update telemetry CSV")
    p.add_argument("--record-msgpack", default=None, help="Record raw MessagePack packets for mock_server --replay")
    p.add_argument("--export-dir", default=None, help="Directory to auto-populate summary, video, PLY, CSVs, and recording")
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
            prompt=args.prompt,
            first_frame_path=args.first_frame,
            first_depth_path=args.first_depth,
            scenario=args.scenario,
            save_video=args.save_video,
            save_ply=args.save_ply,
            save_frames_csv=args.save_frames_csv,
            save_map_csv=args.save_map_csv,
            record_msgpack=args.record_msgpack,
            export_dir=args.export_dir,
        )
    )


if __name__ == "__main__":
    main()
