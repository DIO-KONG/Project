"""Offline Mock Streaming Server implementing docs/protocol.md (v0.2).

Allows teammates to build and test the 60 FPS CG frontend, SE(3) camera kinematics,
ring buffer, GLSL shaders, and 3D radar HUD with ZERO Colab compute-unit cost.
Schema matches live `server/ws_server.py` (`ready`, `frame`, `map_update`, `game_state`).

Usage:
    ./.venv/bin/python scripts/mock_server.py --host 127.0.0.1 --port 30000 --fps 16
    ./.venv/bin/python scripts/mock_server.py --replay benchmarks/runs/full_suite/recording.msgpack --fps 16
"""
from __future__ import annotations

import argparse
import asyncio
from http import HTTPStatus
import io
import json
import math
from pathlib import Path
import struct
import time
from dataclasses import dataclass, field
from typing import Any

import msgspec.msgpack
import numpy as np
from PIL import Image, ImageDraw
import websockets
from websockets.datastructures import Headers
from websockets.http11 import Response

RECORDING_MAGIC = b"C414REC1"
_REC_HEADER_STRUCT = struct.Struct("<dI")


@dataclass
class ReplayRecording:
    """Loaded `C414REC1` binary recording of real `ready` / `frame` / `map_update` packets."""

    path: str
    width: int
    height: int
    fps: int
    chunk_frames: int
    source_engine: str
    recon_backend: str
    entries: list[tuple[float, dict[str, Any]]]
    frame_count: int
    map_count: int
    max_chunk_id: int


def load_replay_recording(path: str | Path) -> ReplayRecording:
    """Load a `C414REC1` recording produced by `scripts/test_ws_client.py --record-msgpack`."""
    p = Path(path)
    width = 832
    height = 464
    fps = 16
    chunk_frames = 16
    source_engine = "unknown"
    recon_backend = "none"
    entries: list[tuple[float, dict[str, Any]]] = []
    frame_count = 0
    map_count = 0
    max_chunk_id = 0
    saw_ready = False

    with open(p, "rb") as fp:
        magic = fp.read(len(RECORDING_MAGIC))
        if magic != RECORDING_MAGIC:
            raise ValueError(f"Invalid recording header in {p}: expected {RECORDING_MAGIC!r}, got {magic!r}")
        while True:
            hdr = fp.read(_REC_HEADER_STRUCT.size)
            if not hdr:
                break
            if len(hdr) != _REC_HEADER_STRUCT.size:
                raise ValueError(f"Truncated recording entry header in {p}")
            rel_ts_s, length = _REC_HEADER_STRUCT.unpack(hdr)
            raw = fp.read(length)
            if len(raw) != length:
                raise ValueError(f"Truncated recording payload in {p} (expected {length} bytes, got {len(raw)})")
            msg = msgspec.msgpack.decode(raw)
            if not isinstance(msg, dict):
                continue
            mtype = msg.get("type")
            if mtype == "ready" and not saw_ready:
                saw_ready = True
                width = int(msg.get("width", width) or width)
                height = int(msg.get("height", height) or height)
                fps = int(msg.get("fps", fps) or fps)
                chunk_frames = int(msg.get("chunk_frames", chunk_frames) or chunk_frames)
                source_engine = str(msg.get("engine", source_engine) or source_engine)
                recon_backend = str(msg.get("recon_backend", recon_backend) or recon_backend)
            elif mtype in ("frame", "map_update"):
                entries.append((float(rel_ts_s), msg))
                cid = int(msg.get("chunk_id", 0) or 0)
                if cid > max_chunk_id:
                    max_chunk_id = cid
                if mtype == "frame":
                    frame_count += 1
                else:
                    map_count += 1

    if frame_count == 0:
        raise ValueError(f"Recording {p} contains no frame packets")
    if map_count > 0 and recon_backend == "none":
        recon_backend = "recorded"

    return ReplayRecording(
        path=str(p),
        width=width,
        height=height,
        fps=fps,
        chunk_frames=chunk_frames,
        source_engine=source_engine,
        recon_backend=recon_backend,
        entries=entries,
        frame_count=frame_count,
        map_count=map_count,
        max_chunk_id=max_chunk_id,
    )


@dataclass
class MockWorldState:
    width: int = 832
    height: int = 464
    fps: int = 16
    chunk_frames: int = 16
    output_format: str = "webp"
    output_quality: int = 88
    enable_3d_map: bool = True
    prompt: str = "Mock alien ruins under starlight"
    last_event_id: int = 0
    # Simple synthetic 2D/3D camera state (x, z, yaw_rad, pitch_rad)
    x: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    active_keys: set[str] = field(default_factory=set)
    hp: int = 100
    score: int = 0
    artifacts_found: int = 0
    artifacts_total: int = 3
    active_event: str = "Mock stream online"
    start_ts: float = field(default_factory=time.monotonic)


def compute_lingbot_output_size(
    img_w: int,
    img_h: int,
    max_area: int = 480 * 832,
    vae_stride: int = 8,
    patch: int = 2,
) -> tuple[int, int]:
    """Mirror `server.world_engine.compute_lingbot_output_size` latent alignment logic."""
    ar = img_h / img_w
    lat_h = round(math.sqrt(max_area * ar) // vae_stride // patch * patch)
    lat_w = round(math.sqrt(max_area / ar) // vae_stride // patch * patch)
    return lat_w * vae_stride, lat_h * vae_stride


def validate_first_frame_bytes(
    image_bytes: bytes,
    *,
    max_area: int = 480 * 832,
    expected_size: tuple[int, int] = (832, 464),
) -> tuple[int, int]:
    """Verify uploaded first_frame bytes resolve cleanly to strict 16:9 / 832x464."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            w, h = img.size
    except Exception as exc:
        raise ValueError(f"Invalid first_frame image bytes: {exc}") from exc
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid first_frame dimensions: {w}x{h}")
    out_w, out_h = compute_lingbot_output_size(w, h, max_area=max_area)
    ratio = w / h
    if (out_w, out_h) != expected_size or abs(ratio - (16.0 / 9.0)) > 0.03:
        raise ValueError(
            f"first_frame must have a 16:9 aspect ratio resolving to "
            f"{expected_size[0]}x{expected_size[1]}, got {w}x{h} "
            f"(ratio={ratio:.4f}, would resolve to {out_w}x{out_h})"
        )
    return w, h


def build_pose_c2w(state: MockWorldState) -> list[list[float]]:
    """Build 4x4 camera-to-world SE(3) matrix in OpenCV convention (+X right, +Y down, +Z forward)."""
    cy, sy = math.cos(state.yaw), math.sin(state.yaw)
    cp, sp = math.cos(state.pitch), math.sin(state.pitch)
    # R = R_y(yaw) @ R_x(pitch)
    return [
        [cy, sy * sp, sy * cp, state.x],
        [0.0, cp, -sp, 0.0],
        [-sy, cy * sp, cy * cp, state.z],
        [0.0, 0.0, 0.0, 1.0],
    ]


def step_camera(state: MockWorldState, dt: float) -> None:
    speed = 2.8 if "SHIFT" in state.active_keys else 1.4
    turn_rate = math.radians(45.0)
    if "LEFT" in state.active_keys or "J" in state.active_keys:
        state.yaw -= turn_rate * dt
    if "RIGHT" in state.active_keys or "L" in state.active_keys:
        state.yaw += turn_rate * dt
    if "UP" in state.active_keys or "I" in state.active_keys:
        state.pitch = min(0.6, state.pitch + turn_rate * dt)
    if "DOWN" in state.active_keys or "K" in state.active_keys:
        state.pitch = max(-0.6, state.pitch - turn_rate * dt)

    fwd_x, fwd_z = math.sin(state.yaw), math.cos(state.yaw)
    right_x, right_z = math.cos(state.yaw), -math.sin(state.yaw)
    if "W" in state.active_keys:
        state.x += fwd_x * speed * dt
        state.z += fwd_z * speed * dt
    if "S" in state.active_keys:
        state.x -= fwd_x * speed * dt
        state.z -= fwd_z * speed * dt
    if "D" in state.active_keys:
        state.x += right_x * speed * dt
        state.z += right_z * speed * dt
    if "A" in state.active_keys:
        state.x -= right_x * speed * dt
        state.z -= right_z * speed * dt


def render_mock_frame(state: MockWorldState, frame_id: int) -> tuple[bytes, float]:
    """Render a lightweight synthetic 832x464 perspective grid responding to yaw/pitch/position."""
    t0 = time.perf_counter()
    w, h = state.width, state.height
    horizon = int(h * (0.48 + 0.35 * state.pitch))

    img = Image.new("RGB", (w, h), (16, 22, 38))
    draw = ImageDraw.Draw(img)

    # Sky & ground bands
    draw.rectangle([0, 0, w, max(0, horizon)], fill=(20, 32, 58))
    draw.rectangle([0, max(0, horizon), w, h], fill=(32, 28, 42))

    # Perspective ground grid lines shifted by camera yaw & position
    yaw_px = int((state.yaw / math.pi) * w) % 80
    phase_z = (state.z * 0.5) % 1.0
    for i in range(-10, 12):
        x_bot = w // 2 + i * 80 - yaw_px
        x_top = w // 2 + int((x_bot - w // 2) * 0.12)
        draw.line([(x_top, horizon), (x_bot, h)], fill=(70, 140, 190), width=1)
    for j in range(1, 9):
        t = (j - phase_z) / 8.0
        y = int(horizon + (h - horizon) * (t * t))
        draw.line([(0, y), (w, y)], fill=(60, 110, 155), width=1)

    # Moving synthetic landmark pillar in the distance
    landmark_x = int((w // 2) - (state.yaw * 220) + math.sin(frame_id * 0.04) * 35) % w
    draw.rectangle(
        [landmark_x - 16, max(10, horizon - 90), landmark_x + 16, horizon + 12],
        fill=(220, 160, 75),
        outline=(255, 225, 140),
    )

    draw.text(
        (16, 14),
        f"MOCK ENGINE | frame={frame_id} pos=({state.x:.2f},{state.z:.2f}) yaw={math.degrees(state.yaw):.1f}deg",
        fill=(230, 245, 255),
    )
    draw.text((16, 34), f"prompt: {state.prompt[:80]}", fill=(180, 210, 235))

    buf = io.BytesIO()
    fmt = "WEBP" if state.output_format.lower() == "webp" else "JPEG"
    img.save(buf, format=fmt, quality=state.output_quality)
    encode_ms = (time.perf_counter() - t0) * 1000.0
    return buf.getvalue(), encode_ms


def build_mock_map_update(state: MockWorldState, chunk_id: int) -> dict[str, Any]:
    """Generate a v0.2 protocol-aligned synthetic 3D point cloud + obstacle risk packet."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed=chunk_id + 1337)
    n_pts = 512
    d_ref = 1.0
    angles = rng.uniform(0.0, 2.0 * math.pi, size=n_pts)
    radii = rng.uniform(0.18, 2.4, size=n_pts)
    xs = state.x + radii * np.cos(angles)
    ys = rng.uniform(-0.35, 0.45, size=n_pts)
    zs = state.z + radii * np.sin(angles)
    pts = np.stack([xs, ys, zs], axis=-1)

    colors = np.zeros((n_pts, 3), dtype=np.int32)
    colors[:, 0] = np.clip((1.0 - radii / 2.4) * 255, 40, 255).astype(np.int32)
    colors[:, 1] = 190
    colors[:, 2] = np.clip((radii / 2.4) * 255, 60, 255).astype(np.int32)

    nearest_norm = float(np.percentile(radii, 5))
    collision_risk = float(np.clip((0.32 - nearest_norm) / 0.18, 0.0, 1.0))
    explored = min(1.0, 0.08 + chunk_id * 0.015)
    recon_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "type": "map_update",
        "chunk_id": chunk_id,
        "points_xyz": np.round(pts, 3).tolist(),
        "points_rgb": colors.tolist(),
        "pose_map_c2w": build_pose_c2w(state),
        "explored_ratio": round(explored, 4),
        "nearest_obstacle_dist": round(nearest_norm, 3),
        "collision_risk": round(collision_risk, 3),
        "d_ref": d_ref,
        "total_voxels": n_pts * 2,
        "consensus_points": n_pts,
        "recon_ms": round(recon_ms, 2),
        "server_ts_ms": int(time.time() * 1000),
    }


def build_mock_game_state(state: MockWorldState) -> dict[str, Any]:
    elapsed = time.monotonic() - state.start_ts
    remaining = max(0.0, 180.0 - elapsed)
    status = "playing"
    if state.hp <= 0 or remaining <= 0.0:
        status = "lost"
    elif state.artifacts_found >= state.artifacts_total:
        status = "won"
    return {
        "type": "game_state",
        "status": status,
        "hp": state.hp,
        "score": state.score,
        "artifacts_found": state.artifacts_found,
        "artifacts_total": state.artifacts_total,
        "time_remaining_s": round(remaining, 1),
        "active_event": state.active_event,
        "vlm_label": "synthetic_pillar",
        "vlm_confidence": 0.91,
    }


async def handle_client(
    ws: websockets.ServerConnection,
    default_fps: int,
    *,
    replay: ReplayRecording | None = None,
    replay_pacing: str = "fps",
    replay_loop: bool = True,
) -> None:
    state = MockWorldState(
        width=replay.width if replay is not None else 832,
        height=replay.height if replay is not None else 464,
        fps=default_fps,
        chunk_frames=replay.chunk_frames if replay is not None else 16,
    )
    initialized = asyncio.Event()
    stop_event = asyncio.Event()
    replay_reset_event = asyncio.Event()

    async def recv_loop() -> None:
        try:
            async for raw in ws:
                if not isinstance(raw, (bytes, bytearray)):
                    continue
                msg = msgspec.msgpack.decode(raw)
                mtype = msg.get("type")
                if mtype == "init":
                    first_frame = msg.get("first_frame")
                    if isinstance(first_frame, (bytes, bytearray)) and len(first_frame) > 0:
                        try:
                            validate_first_frame_bytes(bytes(first_frame))
                        except ValueError as exc:
                            await ws.send(
                                msgspec.msgpack.encode(
                                    {
                                        "type": "error",
                                        "code": "invalid_first_frame",
                                        "message": str(exc),
                                        "server_ts_ms": int(time.time() * 1000),
                                    }
                                )
                            )
                            continue
                    if replay is not None:
                        state.width = replay.width
                        state.height = replay.height
                        state.chunk_frames = replay.chunk_frames
                        state.fps = int(msg.get("fps") or default_fps or replay.fps)
                        state.prompt = str(msg.get("prompt", state.prompt))
                        state.enable_3d_map = bool(msg.get("enable_3d_map", True))
                        state.start_ts = time.monotonic()
                        ready_payload = {
                            "type": "ready",
                            "engine": "replay",
                            "source_engine": replay.source_engine,
                            "recon_backend": (
                                replay.recon_backend if (state.enable_3d_map and replay.map_count > 0) else "none"
                            ),
                            "width": state.width,
                            "height": state.height,
                            "fps": state.fps,
                            "chunk_frames": state.chunk_frames,
                            "warm": True,
                            "server_ts_ms": int(time.time() * 1000),
                        }
                    else:
                        size = str(msg.get("size", "832x464")).split("x")
                        if len(size) == 2:
                            state.width, state.height = int(size[0]), int(size[1])
                        state.fps = int(msg.get("fps", default_fps))
                        state.chunk_frames = int(msg.get("num_frames", 16))
                        state.prompt = str(msg.get("prompt", state.prompt))
                        state.output_format = str(msg.get("realtime_output_format", "webp"))
                        state.output_quality = int(msg.get("output_compression", 88))
                        state.enable_3d_map = bool(msg.get("enable_3d_map", True))
                        state.start_ts = time.monotonic()
                        ready_payload = {
                            "type": "ready",
                            "engine": "mock",
                            "recon_backend": "mock" if state.enable_3d_map else "none",
                            "width": state.width,
                            "height": state.height,
                            "fps": state.fps,
                            "chunk_frames": state.chunk_frames,
                            "warm": True,
                            "server_ts_ms": int(time.time() * 1000),
                        }
                    await ws.send(msgspec.msgpack.encode(ready_payload))
                    initialized.set()
                elif mtype == "event":
                    try:
                        if "event_id" in msg and msg["event_id"] is not None:
                            state.last_event_id = int(msg["event_id"])
                        kind = msg.get("kind")
                        payload = msg.get("payload", {})
                        if kind == "camera_actions":
                            transitions = payload.get("transitions", [])
                            if transitions:
                                state.active_keys = {str(k).upper() for k in transitions[-1].get("actions", [])}
                        elif kind == "composite_input":
                            if "prompt" in payload and payload["prompt"]:
                                state.prompt = str(payload["prompt"])
                                state.active_event = f"Prompt updated: {state.prompt[:48]}"
                            if "ability" in payload and payload["ability"] == "radar_pulse":
                                state.score += 100
                                state.active_event = "Radar pulse emitted (+100)"
                            cam = payload.get("camera_actions")
                            if cam and isinstance(cam, list) and cam[-1]:
                                state.active_keys = {str(k).upper() for k in cam[-1]}
                        elif kind == "se3_pose":
                            poses = payload.get("poses_c2w")
                            if poses and len(poses) > 0:
                                last = poses[-1]
                                state.x = float(last[0][3])
                                state.z = float(last[2][3])
                    except (ValueError, TypeError, IndexError, KeyError):
                        pass
                elif mtype == "reset":
                    if "event_id" in msg and msg["event_id"] is not None:
                        state.last_event_id = int(msg["event_id"])
                    state.x = state.z = state.yaw = state.pitch = 0.0
                    state.hp = 100
                    state.score = 0
                    state.artifacts_found = 0
                    state.start_ts = time.monotonic()
                    state.active_event = "World reset"
                    if replay is not None:
                        replay_reset_event.set()
        except websockets.ConnectionClosed:
            pass
        finally:
            stop_event.set()
            initialized.set()
            replay_reset_event.set()

    async def stream_loop() -> None:
        await initialized.wait()
        if replay is not None:
            idx = 0
            out_frame_id = 0
            chunk_offset = 0
            prev_rec_ts: float | None = None
            n_entries = len(replay.entries)
            while not stop_event.is_set() and idx < n_entries:
                if replay_reset_event.is_set():
                    replay_reset_event.clear()
                    idx = 0
                    prev_rec_ts = None
                    chunk_offset += replay.max_chunk_id + 1

                rec_ts, orig_msg = replay.entries[idx]
                mtype = orig_msg.get("type")
                t_loop = time.perf_counter()

                if mtype == "map_update":
                    if state.enable_3d_map:
                        out_map = dict(orig_msg)
                        out_map["chunk_id"] = int(orig_msg.get("chunk_id", 0) or 0) + chunk_offset
                        out_map["server_ts_ms"] = int(time.time() * 1000)
                        try:
                            await ws.send(msgspec.msgpack.encode(out_map))
                        except websockets.ConnectionClosed:
                            break
                elif mtype == "frame":
                    out_frame = dict(orig_msg)
                    out_frame["frame_id"] = out_frame_id
                    out_frame["chunk_id"] = int(orig_msg.get("chunk_id", 0) or 0) + chunk_offset
                    out_frame["ack_event_id"] = state.last_event_id
                    tel = dict(orig_msg.get("telemetry") or {})
                    tel["server_ts_ms"] = int(time.time() * 1000)
                    out_frame["telemetry"] = tel
                    try:
                        await ws.send(msgspec.msgpack.encode(out_frame))
                    except websockets.ConnectionClosed:
                        break
                    out_frame_id += 1

                    if replay_pacing == "recorded" and prev_rec_ts is not None:
                        target_dt = max(0.0, min(1.0, rec_ts - prev_rec_ts))
                    else:
                        target_dt = 1.0 / max(1, state.fps)
                    prev_rec_ts = rec_ts
                    sleep_s = target_dt - (time.perf_counter() - t_loop)
                    if sleep_s > 0:
                        try:
                            await asyncio.wait_for(replay_reset_event.wait(), timeout=sleep_s)
                        except asyncio.TimeoutError:
                            pass

                idx += 1
                if idx >= n_entries:
                    if not replay_loop:
                        break
                    idx = 0
                    prev_rec_ts = None
                    chunk_offset += replay.max_chunk_id + 1
            return

        frame_id = 0
        while not stop_event.is_set():
            dt = 1.0 / max(1, state.fps)
            t_loop = time.perf_counter()
            step_camera(state, dt)

            chunk_id = frame_id // state.chunk_frames
            idx_in_chunk = frame_id % state.chunk_frames
            img_bytes, encode_ms = render_mock_frame(state, frame_id)

            frame_msg = {
                "type": "frame",
                "chunk_id": chunk_id,
                "frame_idx_in_chunk": idx_in_chunk,
                "frame_id": frame_id,
                "format": state.output_format,
                "image_bytes": img_bytes,
                "pose_c2w": build_pose_c2w(state),
                "ack_event_id": state.last_event_id,
                "telemetry": {
                    "chunk_gen_ms": 960.0,
                    "encode_ms": round(encode_ms, 2),
                    "server_ts_ms": int(time.time() * 1000),
                    "vram_used_gb": 0.0,
                },
            }
            try:
                await ws.send(msgspec.msgpack.encode(frame_msg))
                if idx_in_chunk == 0:
                    if state.enable_3d_map:
                        await ws.send(msgspec.msgpack.encode(build_mock_map_update(state, chunk_id)))
                    await ws.send(msgspec.msgpack.encode(build_mock_game_state(state)))
            except websockets.ConnectionClosed:
                break

            frame_id += 1
            sleep_s = dt - (time.perf_counter() - t_loop)
            if sleep_s > 0:
                await asyncio.sleep(sleep_s)

    await asyncio.gather(recv_loop(), stream_loop())


def make_health_handler(fps: int, replay: ReplayRecording | None = None):
    """Build an HTTP `/health` and `/healthz` handler matching `server/ws_server.py`."""
    started_at = time.monotonic()

    def _process_request(connection: Any, request: Any) -> Response | None:
        del connection
        raw_path = getattr(request, "path", "") or ""
        path = raw_path.split("?", 1)[0].rstrip("/") or "/"
        if path not in ("/health", "/healthz"):
            return None
        payload = {
            "status": "ok",
            "error": None,
            "engine": "replay" if replay is not None else "mock",
            "source_engine": replay.source_engine if replay is not None else None,
            "recon_backend": replay.recon_backend if replay is not None else "mock",
            "width": replay.width if replay is not None else 832,
            "height": replay.height if replay is not None else 464,
            "fps": fps,
            "warm": True,
            "replay_frames": replay.frame_count if replay is not None else 0,
            "replay_map_updates": replay.map_count if replay is not None else 0,
            "uptime_s": round(time.monotonic() - started_at, 2),
            "server_ts_ms": int(time.time() * 1000),
        }
        body = (json.dumps(payload) + "\n").encode("utf-8")
        headers = Headers(
            [
                ("Content-Type", "application/json; charset=utf-8"),
                ("Content-Length", str(len(body))),
                ("Cache-Control", "no-store"),
                ("Access-Control-Allow-Origin", "*"),
            ]
        )
        resp_body = b"" if getattr(request, "method", "GET") == "HEAD" else body
        return Response(int(HTTPStatus.OK), HTTPStatus.OK.phrase, headers, resp_body)

    return _process_request


async def run_server(
    host: str,
    port: int,
    fps: int,
    *,
    replay: ReplayRecording | None = None,
    replay_pacing: str = "fps",
    replay_loop: bool = True,
) -> None:
    if replay is not None:
        print(
            f"[mock_server] Replaying {replay.path} ({replay.frame_count} frames, "
            f"{replay.map_count} map_updates, {replay.width}x{replay.height}, source={replay.source_engine}) "
            f"on ws://{host}:{port}/v1/realtime_video/generate (pacing={replay_pacing}, loop={replay_loop})"
        )
    else:
        print(f"[mock_server] Listening on ws://{host}:{port}/v1/realtime_video/generate ({fps} FPS)")
    async with websockets.serve(
        lambda ws: handle_client(
            ws,
            fps,
            replay=replay,
            replay_pacing=replay_pacing,
            replay_loop=replay_loop,
        ),
        host,
        port,
        process_request=make_health_handler(fps, replay),
        max_size=2**23,
    ):
        await asyncio.Future()


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Mock Server for CSC4140 protocol v0.2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument(
        "--replay",
        default=None,
        help="Optional C414REC1 .msgpack recording from test_ws_client.py --record-msgpack",
    )
    parser.add_argument(
        "--replay-pacing",
        choices=["fps", "recorded"],
        default="fps",
        help="Replay pacing mode: constant --fps or original recorded timestamps",
    )
    parser.add_argument(
        "--no-loop",
        action="store_true",
        help="Stop after replaying the recording once instead of looping",
    )
    args = parser.parse_args()
    replay = load_replay_recording(args.replay) if args.replay else None
    asyncio.run(
        run_server(
            args.host,
            args.port,
            args.fps,
            replay=replay,
            replay_pacing=args.replay_pacing,
            replay_loop=not args.no_loop,
        )
    )


if __name__ == "__main__":
    main()
