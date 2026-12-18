"""Real-time WebSocket + MessagePack streaming server implementing docs/protocol.md (v0.2).

Runs on Colab G4 (wrapping `lingbot-world-v2-realtime`) or locally with `--backend dry`.
Live traffic uses Cloudflare Named Tunnel (`scripts/colab/start_tunnel.py` -> `wss://colab.diokong.com/v1/realtime_video/generate`);
local/SSH debug uses `ws://127.0.0.1:30000/v1/realtime_video/generate`.

Usage (Colab G4):
    python -m server.ws_server --backend lingbot --host 127.0.0.1 --port 30000
Usage (Local CPU smoke test):
    ./.venv/bin/python -m server.ws_server --backend dry --host 127.0.0.1 --port 30000
"""
from __future__ import annotations

import argparse
import asyncio
from http import HTTPStatus
import io
import json
import logging
import time
from pathlib import Path
from typing import Any

import msgspec.msgpack
import numpy as np
import websockets
from websockets.datastructures import Headers
from websockets.http11 import Response

from .recon_3d import MapUpdatePacket, ReconConfig, StreamingRecon3D
from .world_engine import EncodedFramePacket, EngineConfig, WorldEngine, _query_vram_gb

log = logging.getLogger("server.ws_server")


def _decode_first_depth_m(raw: bytes, expected_hw: tuple[int, int]) -> np.ndarray:
    """Decode optional `init.first_depth_m` (.npy float32 array or raw C-contiguous HxW float32)."""
    if not raw:
        raise ValueError("first_depth_m must not be empty")
    if raw.startswith(b"\x93NUMPY"):
        try:
            arr = np.load(io.BytesIO(raw), allow_pickle=False)
        except Exception as exc:
            raise ValueError(f"Invalid .npy first_depth_m payload: {exc}") from exc
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim != 2:
            raise ValueError(f"first_depth_m .npy must be 2D, got shape {arr.shape}")
        return arr

    h, w = expected_hw
    expected_bytes = h * w * 4
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Raw first_depth_m must have {expected_bytes} float32 bytes for {w}x{h}, got {len(raw)}"
        )
    return np.frombuffer(raw, dtype="<f4").reshape(h, w).copy()


class RealtimeStreamingServer:
    """Bridges the persistent `WorldEngine` + optional `StreamingRecon3D` to a WebSocket client."""

    def __init__(
        self,
        engine: WorldEngine,
        recon: StreamingRecon3D | None = None,
        max_send_queue: int = 8,
    ) -> None:
        self.engine = engine
        self.recon = recon
        self.max_send_queue = max_send_queue
        self._loop: asyncio.AbstractEventLoop | None = None
        self._active_frame_queue: asyncio.Queue[bytes] | None = None
        self._active_map_queue: asyncio.Queue[bytes] | None = None
        self._active_send_wake: asyncio.Event | None = None
        self._active_ws: Any = None
        self._dropped_ws_frames = 0
        self._started_at = time.monotonic()
        self.engine.register_frame_callback(self._on_engine_frame)
        if self.recon is not None and self.recon.cfg.backend != "none":
            self.engine.register_3d_callback(self.recon.on_keyframe)
            self.engine.register_reset_callback(self.recon.on_world_reset)
            self.recon.register_map_callback(self._on_map_update)

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def health_payload(self) -> dict[str, Any]:
        """Return lightweight JSON status for `/health` and `/healthz` HTTP probes."""
        alloc_gb, peak_gb = _query_vram_gb()
        err = self.engine.error
        return {
            "status": "ok" if err is None else "error",
            "error": str(err) if err is not None else None,
            "engine": "lingbot-world-v2-realtime" if self.engine.cfg.backend == "lingbot" else "dry",
            "recon_backend": self.recon.cfg.backend if self.recon is not None else "none",
            "width": self.engine.width,
            "height": self.engine.height,
            "fps": self.engine.cfg.fps,
            "warm": self.engine.is_warm,
            "recon_warm": self.recon.is_warm if self.recon is not None else True,
            "active_client": self._active_ws is not None,
            "vram_used_gb": alloc_gb,
            "peak_vram_gb": round(max(self.engine.peak_vram_gb, peak_gb), 2),
            "total_frames_emitted": self.engine.total_frames_emitted,
            "map_updates_emitted": self.recon.updates_emitted if self.recon is not None else 0,
            "dropped_ws_frames": self._dropped_ws_frames,
            "uptime_s": round(time.monotonic() - self._started_at, 2),
            "flags": {
                "enable_intro_sweep": self.engine.cfg.enable_intro_sweep,
                "use_raw_first_frame": self.engine.cfg.use_raw_first_frame,
                "pause_when_idle": self.engine.cfg.pause_when_idle,
                "enable_metric_depth_anchor": (
                    self.recon.cfg.enable_metric_depth_anchor if self.recon is not None else False
                ),
                "output_quality": self.engine.cfg.output_quality,
                **(
                    {
                        "recon_conf_threshold": self.recon.cfg.conf_threshold,
                        "recon_window_steps": self.recon.cfg.sliding_window_steps,
                        "recon_max_radius_dref": self.recon.cfg.frustum_max_dist_dref,
                    }
                    if self.recon is not None and self.recon.cfg.backend != "none"
                    else {}
                ),
            },
            "server_ts_ms": int(time.time() * 1000),
        }

    def process_request(self, connection: Any, request: Any) -> Response | None:
        """Serve HTTP `GET /health` and `/healthz` on the same port without blocking WS upgrades."""
        del connection
        raw_path = getattr(request, "path", "") or ""
        path = raw_path.split("?", 1)[0].rstrip("/") or "/"
        if path not in ("/health", "/healthz"):
            return None
        body = (json.dumps(self.health_payload()) + "\n").encode("utf-8")
        status = HTTPStatus.OK if self.engine.error is None else HTTPStatus.SERVICE_UNAVAILABLE
        headers = Headers(
            [
                ("Content-Type", "application/json; charset=utf-8"),
                ("Content-Length", str(len(body))),
                ("Cache-Control", "no-store"),
                ("Access-Control-Allow-Origin", "*"),
            ]
        )
        resp_body = b"" if getattr(request, "method", "GET") == "HEAD" else body
        return Response(int(status), status.phrase, headers, resp_body)

    def _on_engine_frame(self, pkt: EncodedFramePacket) -> None:
        """Called from WorldEngine's host thread; enqueues MessagePack bytes without blocking GPU."""
        loop = self._loop
        fq = self._active_frame_queue
        wake = self._active_send_wake
        if loop is None or fq is None or wake is None or loop.is_closed():
            return
        payload = msgspec.msgpack.encode(
            {
                "type": "frame",
                "chunk_id": pkt.chunk_id,
                "frame_idx_in_chunk": pkt.frame_idx_in_chunk,
                "frame_id": pkt.frame_id,
                "format": pkt.fmt,
                "image_bytes": pkt.image_bytes,
                "pose_c2w": pkt.pose_c2w,
                "ack_event_id": pkt.ack_event_id,
                "telemetry": {
                    "chunk_gen_ms": pkt.chunk_gen_ms,
                    "encode_ms": pkt.encode_ms,
                    "server_ts_ms": pkt.server_ts_ms,
                    "vram_used_gb": pkt.vram_used_gb,
                },
            }
        )
        loop.call_soon_threadsafe(self._enqueue_drop_oldest, fq, payload, wake, True)

    def _on_map_update(self, pkt: MapUpdatePacket) -> None:
        """Called from StreamingRecon3D worker thread; enqueues MessagePack `map_update`."""
        loop = self._loop
        mq = self._active_map_queue
        wake = self._active_send_wake
        if loop is None or mq is None or wake is None or loop.is_closed():
            return
        payload = msgspec.msgpack.encode(
            {
                "type": "map_update",
                "chunk_id": pkt.chunk_id,
                "points_xyz": pkt.points_xyz,
                "points_rgb": pkt.points_rgb,
                "pose_map_c2w": pkt.pose_map_c2w,
                "explored_ratio": pkt.explored_ratio,
                "nearest_obstacle_dist": pkt.nearest_obstacle_dist,
                "collision_risk": pkt.collision_risk,
                "d_ref": pkt.d_ref,
                "total_voxels": pkt.total_voxels,
                "consensus_points": pkt.consensus_points,
                "recon_ms": pkt.recon_ms,
                "server_ts_ms": pkt.server_ts_ms,
            }
        )
        loop.call_soon_threadsafe(self._enqueue_drop_oldest, mq, payload, wake, False)

    def _enqueue_drop_oldest(
        self,
        q: asyncio.Queue[bytes],
        payload: bytes,
        wake: asyncio.Event,
        count_drop: bool = True,
    ) -> None:
        if q.full():
            try:
                q.get_nowait()
                if count_drop:
                    self._dropped_ws_frames += 1
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(payload)
        except asyncio.QueueFull:
            if count_drop:
                self._dropped_ws_frames += 1
        wake.set()

    async def handle_client(self, ws: Any) -> None:
        # Single active player session: immediately detach any stale connection without blocking
        prev_ws = self._active_ws
        if prev_ws is not None and prev_ws is not ws:
            log.info("Replacing previous active WebSocket client")
            asyncio.create_task(self._close_quietly(prev_ws))

        frame_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=self.max_send_queue)
        map_q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=1)
        send_wake = asyncio.Event()
        self._active_ws = ws
        self._active_frame_queue = frame_q
        self._active_map_queue = map_q
        self._active_send_wake = send_wake
        initialized = asyncio.Event()
        stop_event = asyncio.Event()

        async def recv_loop() -> None:
            try:
                async for raw in ws:
                    if not isinstance(raw, (bytes, bytearray)):
                        continue
                    msg = msgspec.msgpack.decode(raw)
                    mtype = msg.get("type")
                    if mtype == "init":
                        first_frame = msg.get("first_frame")
                        if first_frame is not None and not isinstance(first_frame, (bytes, bytearray)):
                            first_frame = None
                        parsed_depth_m: np.ndarray | None = None
                        raw_depth = msg.get("first_depth_m")
                        if (
                            self.recon is not None
                            and self.recon.cfg.enable_metric_depth_anchor
                            and isinstance(raw_depth, (bytes, bytearray))
                            and len(raw_depth) > 0
                        ):
                            try:
                                parsed_depth_m = _decode_first_depth_m(
                                    bytes(raw_depth), (self.engine.height, self.engine.width)
                                )
                            except ValueError as exc:
                                log.warning("Rejected invalid init first_depth_m: %s", exc)
                                await ws.send(
                                    msgspec.msgpack.encode(
                                        {
                                            "type": "error",
                                            "code": "invalid_first_depth",
                                            "message": str(exc),
                                            "server_ts_ms": int(time.time() * 1000),
                                        }
                                    )
                                )
                                continue
                        try:
                            self.engine.configure_session(
                                prompt=msg.get("prompt"),
                                first_frame_bytes=bytes(first_frame) if first_frame else None,
                                output_format=msg.get("realtime_output_format"),
                                output_quality=msg.get("output_compression"),
                            )
                        except ValueError as exc:
                            log.warning("Rejected invalid init first_frame: %s", exc)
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
                        if self.recon is not None:
                            self.recon.set_first_depth_m(parsed_depth_m)
                        ready_msg = msgspec.msgpack.encode(
                            {
                                "type": "ready",
                                "engine": (
                                    "lingbot-world-v2-realtime"
                                    if self.engine.cfg.backend == "lingbot"
                                    else "dry"
                                ),
                                "recon_backend": self.recon.cfg.backend if self.recon is not None else "none",
                                "width": self.engine.width,
                                "height": self.engine.height,
                                "fps": self.engine.cfg.fps,
                                "chunk_frames": self.engine.frames_per_chunk,
                                "warm": self.engine.is_warm,
                                "server_ts_ms": int(time.time() * 1000),
                            }
                        )
                        await ws.send(ready_msg)
                        self.engine.set_client_active(True)
                        initialized.set()
                    elif mtype == "event":
                        try:
                            self._handle_event(msg)
                        except (ValueError, TypeError, np.linalg.LinAlgError) as exc:
                            log.warning("Ignored malformed client event: %s", exc)
                    elif mtype == "reset":
                        self.engine.reset_level()
            except websockets.ConnectionClosed:
                pass
            except Exception:
                log.exception("Error in WebSocket recv_loop")
            finally:
                stop_event.set()
                initialized.set()
                send_wake.set()

        async def send_loop() -> None:
            await initialized.wait()
            while not stop_event.is_set():
                send_wake.clear()
                data: bytes | None = None
                try:
                    data = map_q.get_nowait()
                except asyncio.QueueEmpty:
                    try:
                        data = frame_q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                if data is None:
                    try:
                        await asyncio.wait_for(send_wake.wait(), timeout=0.25)
                    except asyncio.TimeoutError:
                        pass
                    continue
                try:
                    await ws.send(data)
                except websockets.ConnectionClosed:
                    break

        try:
            await asyncio.gather(recv_loop(), send_loop())
        finally:
            if self._active_ws is ws:
                self._active_ws = None
                self._active_frame_queue = None
                self._active_map_queue = None
                self._active_send_wake = None
                self.engine.set_client_active(False)

    @staticmethod
    async def _close_quietly(ws: Any) -> None:
        try:
            await asyncio.wait_for(ws.close(code=1000, reason="superseded by new client"), timeout=2.0)
        except Exception:
            pass

    def _handle_event(self, msg: dict[str, Any]) -> None:
        kind = msg.get("kind")
        event_id = msg.get("event_id")
        payload = msg.get("payload") or {}
        if kind == "camera_actions":
            transitions = payload.get("transitions") or []
            if transitions:
                actions = transitions[-1].get("actions") or []
                self.engine.control.update_actions(actions, event_id=event_id)
            if "mouse_dx" in payload or "mouse_dy" in payload:
                self.engine.control.add_mouse_delta(
                    payload.get("mouse_dx", 0.0), payload.get("mouse_dy", 0.0)
                )
        elif kind == "se3_pose":
            poses = payload.get("poses_c2w") or []
            intrinsics = payload.get("intrinsics")
            if poses:
                self.engine.control.update_se3_poses(poses, intrinsics=intrinsics, event_id=event_id)
        elif kind == "composite_input":
            cam_actions = payload.get("camera_actions")
            if cam_actions:
                self.engine.control.update_per_slot_actions(cam_actions, event_id=event_id)
            prompt = payload.get("prompt")
            if prompt:
                self.engine.update_dynamic_prompt(str(prompt))


async def serve_forever(
    cfg: EngineConfig,
    host: str,
    port: int,
    recon_cfg: ReconConfig | None = None,
    metrics_out: str | None = None,
) -> None:
    engine = WorldEngine(cfg)
    engine.build_and_start()
    recon: StreamingRecon3D | None = None
    if recon_cfg is not None and recon_cfg.backend != "none":
        recon = StreamingRecon3D(recon_cfg)
        recon.start()
    srv = RealtimeStreamingServer(engine, recon=recon)
    srv.attach_loop(asyncio.get_running_loop())

    log.info(
        "WebSocket server listening on ws://%s:%d/v1/realtime_video/generate (health: http://%s:%d/health, recon=%s)",
        host,
        port,
        host,
        port,
        recon_cfg.backend if recon_cfg else "none",
    )
    try:
        async with websockets.serve(
            srv.handle_client,
            host,
            port,
            process_request=srv.process_request,
            max_size=2**23,
            ping_interval=30,
            ping_timeout=60,
        ):
            await asyncio.Future()
    finally:
        if recon is not None:
            recon.close()
        engine.close()
        if metrics_out:
            summary = {
                "backend": cfg.backend,
                "recon_backend": recon_cfg.backend if recon_cfg else "none",
                "width": engine.width,
                "height": engine.height,
                "total_frames_emitted": engine.total_frames_emitted,
                "map_updates_emitted": recon.updates_emitted if recon else 0,
                "peak_vram_gb": engine.peak_vram_gb,
                "dropped_ws_frames": srv._dropped_ws_frames,
                "timestamp_s": time.time(),
            }
            Path(metrics_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="CSC4140 LingBot-World 2.0 WebSocket Streaming Server")
    parser.add_argument("--backend", choices=["lingbot", "dry"], default="lingbot")
    parser.add_argument("--recon-backend", choices=["none", "dry", "lingbot_map2"], default="none")
    parser.add_argument("--map2-repo", default="/content/lingbot-map-v2")
    parser.add_argument("--map2-weights", default="/content/lingbot-map-v2-weights")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--lingbot-repo", default="/content/lingbot-world-v2-realtime")
    parser.add_argument("--ckpt-dir", default="")
    parser.add_argument("--assets-dir", default="")
    parser.add_argument("--action-path", default="")
    parser.add_argument("--default-image", default="")
    parser.add_argument("--preset", choices=["fast", "exact"], default="fast")
    parser.add_argument("--frame-num", type=int, default=1201)
    parser.add_argument("--quality", type=int, default=88)
    parser.add_argument("--dry-chunk-seconds", type=float, default=0.25)
    parser.add_argument("--disable-intro-sweep", action="store_true")
    parser.add_argument("--use-raw-first-frame", action="store_true")
    parser.add_argument("--enable-metric-depth-anchor", action="store_true")
    parser.add_argument("--recon-conf-threshold", type=float, default=1.15)
    parser.add_argument("--recon-window-steps", type=int, default=4)
    parser.add_argument("--recon-max-radius-dref", type=float, default=4.0)
    parser.add_argument("--recon-fov-margin-deg", type=float, default=15.0)
    parser.add_argument("--no-pause-when-idle", action="store_true")
    parser.add_argument("--metrics-out", default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s [%(name)s] %(message)s")
    cfg = EngineConfig(
        backend=args.backend,
        lingbot_repo=args.lingbot_repo,
        ckpt_dir=args.ckpt_dir,
        assets_dir=args.assets_dir,
        action_path=args.action_path,
        default_image=args.default_image,
        preset=args.preset,
        frame_num=args.frame_num,
        output_quality=args.quality,
        dry_chunk_seconds=args.dry_chunk_seconds,
        enable_intro_sweep=not args.disable_intro_sweep,
        use_raw_first_frame=args.use_raw_first_frame,
        pause_when_idle=not args.no_pause_when_idle,
    )
    fov_margin = max(0.0, float(args.recon_fov_margin_deg))
    win_steps = max(0, int(args.recon_window_steps))
    recon_cfg = ReconConfig(
        backend=args.recon_backend,
        map2_repo=args.map2_repo,
        weights_dir=args.map2_weights,
        enable_metric_depth_anchor=args.enable_metric_depth_anchor,
        conf_threshold=float(args.recon_conf_threshold),
        sliding_window_steps=win_steps,
        active_voxel_window_steps=win_steps,
        frustum_max_dist_dref=float(args.recon_max_radius_dref),
        frustum_half_hfov_deg=45.0 + fov_margin,
        frustum_half_vfov_deg=30.0 + fov_margin,
    )
    try:
        asyncio.run(serve_forever(cfg, args.host, args.port, recon_cfg=recon_cfg, metrics_out=args.metrics_out))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
