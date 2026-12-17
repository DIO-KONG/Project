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


@dataclass(frozen=True)
class _MockBoxLandmark:
    """Axis-aligned 3D landmark box in OpenCV world coordinates (+X right, +Y down, +Z forward)."""

    name: str
    center: tuple[float, float, float]
    half_extents: tuple[float, float, float]
    rgb: tuple[int, int, int]


_MOCK_PILLARS: tuple[_MockBoxLandmark, ...] = (
    _MockBoxLandmark("amber_pillar", (1.6, 0.0, 3.0), (0.28, 0.65, 0.28), (235, 165, 65)),
    _MockBoxLandmark("cyan_monolith", (-1.9, -0.1, 2.7), (0.30, 0.75, 0.30), (70, 195, 235)),
    _MockBoxLandmark("emerald_pier_l", (-0.95, -0.15, 5.2), (0.26, 0.80, 0.26), (80, 215, 140)),
    _MockBoxLandmark("emerald_pier_r", (0.95, -0.15, 5.2), (0.26, 0.80, 0.26), (80, 215, 140)),
    _MockBoxLandmark("emerald_lintel", (0.0, -0.92, 5.2), (1.25, 0.16, 0.28), (110, 235, 165)),
    _MockBoxLandmark("crimson_wall", (2.8, 0.05, 1.1), (0.22, 0.60, 0.75), (220, 85, 90)),
    _MockBoxLandmark("violet_obelisk", (-1.4, -0.1, -2.4), (0.25, 0.75, 0.25), (175, 110, 235)),
    _MockBoxLandmark("gold_marker", (0.9, 0.2, 1.9), (0.14, 0.45, 0.14), (245, 220, 110)),
)
_MOCK_GROUND_Y = 0.65


def _build_static_mock_world() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic OpenCV world point cloud (pillars + ground grid) once at import."""
    rng = np.random.default_rng(42)
    pts_list: list[np.ndarray] = []
    rgb_list: list[np.ndarray] = []
    obs_list: list[np.ndarray] = []

    for box in _MOCK_PILLARS:
        cx, cy, cz = box.center
        hx, hy, hz = box.half_extents
        base_rgb = np.array(box.rgb, dtype=np.int32)
        n_per_face = 32
        # Sample 4 vertical walls + top cap deterministically
        for axis, sign in ((0, -1.0), (0, 1.0), (2, -1.0), (2, 1.0), (1, -1.0)):
            u = rng.uniform(-1.0, 1.0, size=n_per_face)
            v = rng.uniform(-1.0, 1.0, size=n_per_face)
            face_pts = np.empty((n_per_face, 3), dtype=np.float32)
            if axis == 0:
                face_pts[:, 0] = cx + sign * hx
                face_pts[:, 1] = cy + u * hy
                face_pts[:, 2] = cz + v * hz
            elif axis == 2:
                face_pts[:, 0] = cx + u * hx
                face_pts[:, 1] = cy + v * hy
                face_pts[:, 2] = cz + sign * hz
            else:
                face_pts[:, 0] = cx + u * hx
                face_pts[:, 1] = cy + sign * hy
                face_pts[:, 2] = cz + v * hz
            shade = 0.92 if axis == 1 else (0.85 if sign > 0 else 0.72)
            face_rgb = np.clip(np.round(base_rgb * shade), 0, 255).astype(np.int32)
            pts_list.append(face_pts)
            rgb_list.append(np.repeat(face_rgb[None, :], n_per_face, axis=0))
            obs_list.append(np.ones(n_per_face, dtype=bool))

    # Deterministic ground plane samples (excluded from torso-band obstacle collision)
    gx = np.linspace(-5.5, 5.5, 36, dtype=np.float32)
    gz = np.linspace(-4.5, 7.5, 36, dtype=np.float32)
    gxx, gzz = np.meshgrid(gx, gz)
    ground_pts = np.stack(
        [gxx.ravel(), np.full(gxx.size, _MOCK_GROUND_Y, dtype=np.float32), gzz.ravel()],
        axis=-1,
    )
    checker = ((np.floor(ground_pts[:, 0] * 1.2) + np.floor(ground_pts[:, 2] * 1.2)) % 2) == 0
    ground_rgb = np.where(
        checker[:, None],
        np.array([[64, 92, 128]], dtype=np.int32),
        np.array([[44, 60, 88]], dtype=np.int32),
    )
    pts_list.append(ground_pts)
    rgb_list.append(ground_rgb)
    obs_list.append(np.zeros(ground_pts.shape[0], dtype=bool))

    return np.concatenate(pts_list, axis=0), np.concatenate(rgb_list, axis=0), np.concatenate(obs_list, axis=0)


_MOCK_WORLD_PTS, _MOCK_WORLD_RGB, _MOCK_WORLD_IS_OBSTACLE = _build_static_mock_world()


@dataclass
class MockWorldState:
    width: int = 832
    height: int = 464
    fps: int = 16
    chunk_frames: int = 16
    output_format: str = "webp"
    output_quality: int = 88
    enable_3d_map: bool = True
    enable_intro_sweep: bool = False
    prompt: str = "Mock alien ruins under starlight"
    last_event_id: int = 0
    # OpenCV camera pose (+X right, +Y down, +Z forward)
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    mouse_yaw_deg: float = 0.0
    mouse_pitch_deg: float = 0.0
    use_se3_control: bool = False
    intro_remaining_frames: int = 0
    visited_cells_2d: set[tuple[int, int]] = field(default_factory=set)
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


def _rotation_matrix_c2w(yaw: float, pitch: float) -> np.ndarray:
    """Return 3x3 OpenCV c2w rotation R = R_y(yaw) @ R_x(pitch) (+X right, +Y down, +Z forward)."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array(
        [
            [cy, sy * sp, sy * cp],
            [0.0, cp, -sp],
            [-sy, cy * sp, cy * cp],
        ],
        dtype=np.float64,
    )


def _project_to_so3(R: np.ndarray) -> np.ndarray:
    """Project an arbitrary 3x3 matrix onto SO(3) via SVD."""
    U, _, Vt = np.linalg.svd(R.astype(np.float64))
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0.0:
        U[:, -1] *= -1.0
        R_proj = U @ Vt
    return R_proj


def apply_se3_pose(state: MockWorldState, pose_c2w: Any) -> bool:
    """Parse an explicit OpenCV 4x4 SE(3) pose into MockWorldState (returns False on malformed input)."""
    try:
        arr = np.asarray(pose_c2w, dtype=np.float64)
    except (ValueError, TypeError):
        return False
    if arr.shape != (4, 4) or not np.isfinite(arr).all():
        return False
    R = _project_to_so3(arr[:3, :3])
    # Optical axis column f = R[:, 2] = [sin(yaw)*cos(pitch), -sin(pitch), cos(yaw)*cos(pitch)]
    fx, fy, fz = float(R[0, 2]), float(R[1, 2]), float(R[2, 2])
    state.pitch = float(math.asin(max(-1.0, min(1.0, -fy))))
    state.yaw = float(math.atan2(fx, fz))
    state.x = float(arr[0, 3])
    state.y = float(arr[1, 3])
    state.z = float(arr[2, 3])
    state.use_se3_control = True
    state.active_keys.clear()
    return True


def build_pose_c2w(state: MockWorldState) -> list[list[float]]:
    """Build 4x4 camera-to-world SE(3) matrix in OpenCV convention (+X right, +Y down, +Z forward)."""
    R = _rotation_matrix_c2w(state.yaw, state.pitch)
    return [
        [float(R[0, 0]), float(R[0, 1]), float(R[0, 2]), float(state.x)],
        [float(R[1, 0]), float(R[1, 1]), float(R[1, 2]), float(state.y)],
        [float(R[2, 0]), float(R[2, 1]), float(R[2, 2]), float(state.z)],
        [0.0, 0.0, 0.0, 1.0],
    ]


def step_camera(state: MockWorldState, dt: float) -> None:
    if state.intro_remaining_frames > 0:
        # Match server/control.py 1.0s deterministic lateral+forward intro sweep (+0.35, 0, +0.15 per 4-frame latent)
        step_x = 0.35 / 4.0
        step_z = 0.15 / 4.0
        fwd_x, fwd_z = math.sin(state.yaw), math.cos(state.yaw)
        right_x, right_z = math.cos(state.yaw), -math.sin(state.yaw)
        state.x += right_x * step_x + fwd_x * step_z
        state.z += right_z * step_x + fwd_z * step_z
        state.mouse_yaw_deg = 0.0
        state.mouse_pitch_deg = 0.0
        state.intro_remaining_frames -= 1
        return

    if state.use_se3_control:
        return

    speed = 2.8 if ("SHIFT" in state.active_keys or "SHIFTLEFT" in state.active_keys) else 1.4
    turn_rate = math.radians(45.0)
    max_step_deg = 45.0 * dt
    if "LEFT" in state.active_keys or "J" in state.active_keys or "ARROWLEFT" in state.active_keys:
        state.yaw -= turn_rate * dt
    if "RIGHT" in state.active_keys or "L" in state.active_keys or "ARROWRIGHT" in state.active_keys:
        state.yaw += turn_rate * dt
    if "UP" in state.active_keys or "I" in state.active_keys or "ARROWUP" in state.active_keys:
        state.pitch = min(0.8, state.pitch + turn_rate * dt)
    if "DOWN" in state.active_keys or "K" in state.active_keys or "ARROWDOWN" in state.active_keys:
        state.pitch = max(-0.8, state.pitch - turn_rate * dt)

    if abs(state.mouse_yaw_deg) > 1e-6:
        dyaw_deg = max(-max_step_deg, min(max_step_deg, state.mouse_yaw_deg))
        state.yaw += math.radians(dyaw_deg)
        state.mouse_yaw_deg -= dyaw_deg
    if abs(state.mouse_pitch_deg) > 1e-6:
        dpitch_deg = max(-max_step_deg, min(max_step_deg, state.mouse_pitch_deg))
        state.pitch = max(-0.8, min(0.8, state.pitch + math.radians(dpitch_deg)))
        state.mouse_pitch_deg -= dpitch_deg

    fwd_x, fwd_z = math.sin(state.yaw), math.cos(state.yaw)
    right_x, right_z = math.cos(state.yaw), -math.sin(state.yaw)
    if "W" in state.active_keys or "KEYW" in state.active_keys:
        state.x += fwd_x * speed * dt
        state.z += fwd_z * speed * dt
    if "S" in state.active_keys or "KEYS" in state.active_keys:
        state.x -= fwd_x * speed * dt
        state.z -= fwd_z * speed * dt
    if "D" in state.active_keys or "KEYD" in state.active_keys:
        state.x += right_x * speed * dt
        state.z += right_z * speed * dt
    if "A" in state.active_keys or "KEYA" in state.active_keys:
        state.x -= right_x * speed * dt
        state.z -= right_z * speed * dt
    if "E" in state.active_keys or "KEYE" in state.active_keys:
        state.y -= speed * dt
    if "Q" in state.active_keys or "KEYQ" in state.active_keys:
        state.y += speed * dt


def _clip_segment_near(
    p0: np.ndarray, p1: np.ndarray, z_near: float = 0.12
) -> tuple[np.ndarray, np.ndarray] | None:
    z0, z1 = float(p0[2]), float(p1[2])
    if z0 < z_near and z1 < z_near:
        return None
    if z0 >= z_near and z1 >= z_near:
        return p0, p1
    t = (z_near - z0) / (z1 - z0)
    pm = p0 + t * (p1 - p0)
    return (pm, p1) if z0 < z_near else (p0, pm)


def _clip_poly_near(pts: list[np.ndarray], z_near: float = 0.12) -> list[np.ndarray]:
    if not pts:
        return []
    out: list[np.ndarray] = []
    n = len(pts)
    for i in range(n):
        cur = pts[i]
        nxt = pts[(i + 1) % n]
        cur_in = float(cur[2]) >= z_near
        nxt_in = float(nxt[2]) >= z_near
        if cur_in:
            out.append(cur)
        if cur_in != nxt_in:
            t = (z_near - float(cur[2])) / (float(nxt[2]) - float(cur[2]))
            out.append(cur + t * (nxt - cur))
    return out


_BOX_FACES: tuple[tuple[tuple[int, int, int, int], tuple[float, float, float], float], ...] = (
    ((0, 1, 3, 2), (0.0, 0.0, -1.0), 0.78),  # -Z front
    ((4, 6, 7, 5), (0.0, 0.0, 1.0), 0.68),   # +Z back
    ((0, 2, 6, 4), (-1.0, 0.0, 0.0), 0.72),  # -X left
    ((1, 5, 7, 3), (1.0, 0.0, 0.0), 0.88),   # +X right
    ((0, 4, 5, 1), (0.0, -1.0, 0.0), 0.98),  # -Y top
    ((2, 3, 7, 6), (0.0, 1.0, 0.0), 0.55),   # +Y bottom
)


def render_mock_frame(state: MockWorldState, frame_id: int) -> tuple[bytes, float]:
    """Render an 832x464 OpenCV pinhole-projected 3D landmark scene matching hFOV=90deg."""
    t0 = time.perf_counter()
    w, h = state.width, state.height
    fx = w * 0.5
    fy = w * 0.5  # Square pixels matching hFOV=90 deg (vFOV ~ 58.7 deg at 832x464)
    cx, cy = w * 0.5, h * 0.5

    R = _rotation_matrix_c2w(state.yaw, state.pitch)
    cam_pos = np.array([state.x, state.y, state.z], dtype=np.float64)

    def _proj(p_cam: np.ndarray) -> tuple[float, float]:
        inv_z = 1.0 / float(p_cam[2])
        return cx + fx * float(p_cam[0]) * inv_z, cy + fy * float(p_cam[1]) * inv_z

    horizon_y = int(round(cy + fy * math.tan(state.pitch)))
    horizon_clamped = max(0, min(h, horizon_y))

    img = Image.new("RGB", (w, h), (16, 22, 38))
    draw = ImageDraw.Draw(img)

    # Sky & ground bands aligned with exact pinhole horizon
    if horizon_clamped > 0:
        draw.rectangle([0, 0, w, horizon_clamped], fill=(20, 32, 58))
    if horizon_clamped < h:
        draw.rectangle([0, horizon_clamped, w, h], fill=(32, 28, 42))
    if 0 <= horizon_y < h:
        draw.line([(0, horizon_y), (w, horizon_y)], fill=(70, 95, 130), width=1)

    # World-space ground grid at y = _MOCK_GROUND_Y (exact pinhole projection, no false backward slip)
    grid_vals = list(range(-6, 9))
    for gx in grid_vals:
        p0_c = R.T @ (np.array([float(gx), _MOCK_GROUND_Y, -5.0]) - cam_pos)
        p1_c = R.T @ (np.array([float(gx), _MOCK_GROUND_Y, 8.0]) - cam_pos)
        clipped = _clip_segment_near(p0_c, p1_c)
        if clipped is not None:
            draw.line([_proj(clipped[0]), _proj(clipped[1])], fill=(62, 118, 165), width=1)
    for gz in range(-5, 9):
        p0_c = R.T @ (np.array([-6.0, _MOCK_GROUND_Y, float(gz)]) - cam_pos)
        p1_c = R.T @ (np.array([8.0, _MOCK_GROUND_Y, float(gz)]) - cam_pos)
        clipped = _clip_segment_near(p0_c, p1_c)
        if clipped is not None:
            draw.line([_proj(clipped[0]), _proj(clipped[1])], fill=(54, 102, 145), width=1)

    # Painter's algorithm projection for static 3D landmarks (shared with build_mock_map_update)
    face_queue: list[tuple[float, list[tuple[float, float]], tuple[int, int, int], tuple[int, int, int]]] = []
    for box in _MOCK_PILLARS:
        bx, by, bz = box.center
        hx, hy, hz = box.half_extents
        corners_w = np.array(
            [
                [bx - hx, by - hy, bz - hz],
                [bx + hx, by - hy, bz - hz],
                [bx - hx, by + hy, bz - hz],
                [bx + hx, by + hy, bz - hz],
                [bx - hx, by - hy, bz + hz],
                [bx + hx, by - hy, bz + hz],
                [bx - hx, by + hy, bz + hz],
                [bx + hx, by + hy, bz + hz],
            ],
            dtype=np.float64,
        )
        corners_c = (corners_w - cam_pos) @ R
        for idxs, nrm_w, shade in _BOX_FACES:
            fc_w = corners_w[list(idxs)].mean(axis=0)
            if float(np.dot(cam_pos - fc_w, np.array(nrm_w))) <= 0.0:
                continue
            poly_c = _clip_poly_near([corners_c[i] for i in idxs])
            if len(poly_c) < 3:
                continue
            avg_z = sum(float(p[2]) for p in poly_c) / len(poly_c)
            pts_2d = [_proj(p) for p in poly_c]
            att = max(0.35, min(1.0, 1.0 - (avg_z - 1.5) * 0.055)) * shade
            fill_col = tuple(max(0, min(255, int(c * att))) for c in box.rgb)
            edge_col = tuple(min(255, int(c * 1.15)) for c in box.rgb)
            face_queue.append((avg_z, pts_2d, fill_col, edge_col))

    face_queue.sort(key=lambda item: item[0], reverse=True)
    for _, pts_2d, fill_col, edge_col in face_queue:
        draw.polygon(pts_2d, fill=fill_col, outline=edge_col)

    # Top compass bar synced with OpenCV yaw (0 deg = N along +Z)
    for label, az_deg in (("N", 0.0), ("NE", 45.0), ("E", 90.0), ("SE", 135.0), ("S", 180.0), ("SW", -135.0), ("W", -90.0), ("NW", -45.0)):
        rel = math.radians(az_deg) - state.yaw
        rel = math.atan2(math.sin(rel), math.cos(rel))
        if abs(rel) <= math.radians(52.0):
            px = int(round(cx + fx * math.tan(rel)))
            draw.line([(px, 6), (px, 14)], fill=(140, 220, 255), width=1)
            draw.text((px - 4, 16), label, fill=(180, 240, 255))

    mode_tag = "INTRO" if state.intro_remaining_frames > 0 else ("SE3" if state.use_se3_control else "KEYS")
    draw.text(
        (16, 14),
        (
            f"MOCK ENGINE [{mode_tag}] | frame={frame_id} "
            f"pos=({state.x:.2f},{state.y:.2f},{state.z:.2f}) "
            f"yaw={math.degrees(state.yaw):.1f}deg pitch={math.degrees(state.pitch):.1f}deg"
        ),
        fill=(230, 245, 255),
    )
    draw.text((16, 34), f"prompt: {state.prompt[:80]}", fill=(180, 210, 235))

    buf = io.BytesIO()
    if state.output_format.lower() == "webp":
        img.save(buf, format="WEBP", quality=state.output_quality, method=0)
    else:
        img.save(buf, format="JPEG", quality=state.output_quality, subsampling="4:2:0")
    encode_ms = (time.perf_counter() - t0) * 1000.0
    return buf.getvalue(), encode_ms


def build_mock_map_update(state: MockWorldState, chunk_id: int) -> dict[str, Any]:
    """Generate a v0.2 protocol-aligned deterministic 3D point cloud + torso-band obstacle risk."""
    t0 = time.perf_counter()
    n_pts = 512
    d_ref = 1.0

    R = _rotation_matrix_c2w(state.yaw, state.pitch)
    cam_pos = np.array([state.x, state.y, state.z], dtype=np.float64)
    rel_w = _MOCK_WORLD_PTS.astype(np.float64) - cam_pos
    pts_c = rel_w @ R
    dists = np.linalg.norm(pts_c, axis=1)

    # Option A ego-centric frustum (±60 deg hFOV, ±45 deg vFOV, dist <= 4.5) + 360-deg close bubble
    zc = pts_c[:, 2]
    az = np.abs(np.arctan2(pts_c[:, 0], np.maximum(zc, 1e-6)))
    el = np.abs(np.arctan2(pts_c[:, 1], np.maximum(zc, 1e-6)))
    in_frustum = (zc > 0.08) & (az <= math.radians(60.0)) & (el <= math.radians(45.0)) & (dists <= 4.5)
    in_bubble = dists <= 0.65
    active_idx = np.flatnonzero(in_frustum | in_bubble)

    if len(active_idx) >= n_pts:
        sel = active_idx[np.linspace(0, len(active_idx) - 1, n_pts, dtype=np.int64)]
    else:
        # Pad deterministically from nearest remaining points so snapshot count stays 512 without jitter
        mask_rest = np.ones(_MOCK_WORLD_PTS.shape[0], dtype=bool)
        mask_rest[active_idx] = False
        rest_idx = np.flatnonzero(mask_rest)
        need = n_pts - len(active_idx)
        rest_order = rest_idx[np.argsort(dists[rest_idx], kind="stable")[:need]]
        sel = np.concatenate([active_idx, rest_order])

    pts = _MOCK_WORLD_PTS[sel]
    colors = _MOCK_WORLD_RGB[sel]

    # World-vertical torso-band obstacle distance (excludes ground plane)
    torso_mask = _MOCK_WORLD_IS_OBSTACLE & (np.abs(_MOCK_WORLD_PTS[:, 1] - state.y) <= 0.25)
    if np.any(torso_mask):
        nearest_norm = float(np.min(dists[torso_mask]))
    else:
        nearest_norm = 8.0
    nearest_norm = min(8.0, nearest_norm)
    collision_risk = float(np.clip((0.85 - nearest_norm) / 0.55, 0.0, 1.0))

    state.visited_cells_2d.add((int(math.floor(state.x * 2.0)), int(math.floor(state.z * 2.0))))
    explored = min(1.0, 0.06 + len(state.visited_cells_2d) * 0.025)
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
        "total_voxels": int(_MOCK_WORLD_PTS.shape[0]),
        "consensus_points": int(pts.shape[0]),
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
    enable_intro_sweep: bool = False,
) -> None:
    state = MockWorldState(
        width=replay.width if replay is not None else 832,
        height=replay.height if replay is not None else 464,
        fps=default_fps,
        chunk_frames=replay.chunk_frames if replay is not None else 16,
        enable_intro_sweep=enable_intro_sweep,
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
                        state.x = state.y = state.z = state.yaw = state.pitch = 0.0
                        state.mouse_yaw_deg = state.mouse_pitch_deg = 0.0
                        state.use_se3_control = False
                        state.active_keys.clear()
                        state.visited_cells_2d.clear()
                        state.intro_remaining_frames = 16 if state.enable_intro_sweep else 0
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
                        if state.intro_remaining_frames > 0:
                            # Mirror server/control.py: ignore player input during 1.0s intro sweep
                            continue
                        kind = msg.get("kind")
                        payload = msg.get("payload", {})
                        if kind == "camera_actions":
                            state.use_se3_control = False
                            transitions = payload.get("transitions", [])
                            if transitions:
                                state.active_keys = {str(k).upper() for k in transitions[-1].get("actions", [])}
                            if "mouse_dx" in payload or "mouse_dy" in payload:
                                dx = float(payload.get("mouse_dx", 0.0) or 0.0)
                                dy = float(payload.get("mouse_dy", 0.0) or 0.0)
                                if math.isfinite(dx) and math.isfinite(dy):
                                    state.mouse_yaw_deg += dx * 0.04
                                    state.mouse_pitch_deg -= dy * 0.04
                        elif kind == "composite_input":
                            if "prompt" in payload and payload["prompt"]:
                                state.prompt = str(payload["prompt"])
                                state.active_event = f"Prompt updated: {state.prompt[:48]}"
                            if "ability" in payload and payload["ability"] == "radar_pulse":
                                state.score += 100
                                state.active_event = "Radar pulse emitted (+100)"
                            cam = payload.get("camera_actions")
                            if cam and isinstance(cam, list) and cam[-1]:
                                state.use_se3_control = False
                                state.active_keys = {str(k).upper() for k in cam[-1]}
                        elif kind == "se3_pose":
                            poses = payload.get("poses_c2w")
                            if poses and len(poses) > 0:
                                # Apply poses[0] (immediate next latent) so extrapolated 4-latent lists don't jump 1.0s ahead
                                apply_se3_pose(state, poses[0])
                    except (ValueError, TypeError, IndexError, KeyError):
                        pass
                elif mtype == "reset":
                    if "event_id" in msg and msg["event_id"] is not None:
                        state.last_event_id = int(msg["event_id"])
                    state.x = state.y = state.z = state.yaw = state.pitch = 0.0
                    state.mouse_yaw_deg = state.mouse_pitch_deg = 0.0
                    state.use_se3_control = False
                    state.active_keys.clear()
                    state.visited_cells_2d.clear()
                    state.intro_remaining_frames = 16 if state.enable_intro_sweep else 0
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
            await asyncio.sleep(sleep_s if sleep_s > 0 else 0)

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
    enable_intro_sweep: bool = False,
) -> None:
    if replay is not None:
        print(
            f"[mock_server] Replaying {replay.path} ({replay.frame_count} frames, "
            f"{replay.map_count} map_updates, {replay.width}x{replay.height}, source={replay.source_engine}) "
            f"on ws://{host}:{port}/v1/realtime_video/generate (pacing={replay_pacing}, loop={replay_loop})"
        )
    else:
        print(
            f"[mock_server] Listening on ws://{host}:{port}/v1/realtime_video/generate "
            f"({fps} FPS, intro_sweep={enable_intro_sweep})"
        )
    async with websockets.serve(
        lambda ws: handle_client(
            ws,
            fps,
            replay=replay,
            replay_pacing=replay_pacing,
            replay_loop=replay_loop,
            enable_intro_sweep=enable_intro_sweep,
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
    parser.add_argument(
        "--enable-intro-sweep",
        action="store_true",
        help="Simulate server/control.py 1.0s deterministic intro calibration sweep after init/reset",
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
            enable_intro_sweep=args.enable_intro_sweep,
        )
    )


if __name__ == "__main__":
    main()
