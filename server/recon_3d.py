"""Real-time streaming 3D point-cloud reconstruction & collision sensing (`LingBot-Map 2.0`).

Coordinate-Frame & Mathematical Derivations
-------------------------------------------
1. OpenCV Camera Frame (shared by BOTH `LingBot-World 2.0` and `LingBot-Map 2.0`):
   - +X: right, +Y: down, +Z: forward (optical axis).
   - Given predicted depth map D(v, u), confidence map C(v, u), intrinsics K, and visual
     camera-to-world pose T_map = [R | t] in SE(3) from `LingBot-Map 2.0`:
         P_c = [ (u - c_x) * d / f_x,  (v - c_y) * d / f_y,  d ]^T
         P_w = R @ P_c + t.

2. Why Visual Pose T_map Instead of Commanded Pose T_cmd?
   - In generative world models, Plucker rays act as soft conditioning, producing measurable
     Action-Geometry Slip (~12.6% Sim(3) ATE measured on Colab G4). Unprojecting depth using
     T_cmd causes double-wall ghosting; `LingBot-Map 2.0` jointly estimates globally consistent
     T_map and depth via causal Geometric Context Attention (GCA) + FlashInfer paged KV-cache.

3. Auto-Scale Calibration & Temporal Voxel Consensus:
   - `LingBot-Map 2.0` outputs arbitrary pseudo-metric scene scale. We auto-calibrate the
     reference scene depth d_ref = median(D_0) from the 8-frame initialization prefix:
         voxel_size = max(0.005, 0.015 * d_ref)
         d_min = 0.12 * d_ref,   d_max = 8.0 * d_ref
         forward safety cone: |X_c| < 0.25 * d_ref, |Y_c| < 0.20 * d_ref, Z_c > d_min.
   - Both emitted `points_xyz` and `pose_map_c2w[:3, 3]` are normalized by `1 / d_ref`
     (`T_map' = [R | t / d_ref]`, keeping `R` in SO(3) dimensionless) so client radar pose
     and consensus point cloud share the exact same normalized coordinate scale.
   - Sky / cloud pixels automatically receive low confidence (C ~ 1.0) while solid structures
     receive C >= 1.5. Requiring `C >= conf_threshold` AND multi-view voxel hit count `hits >= 2`
     suppresses both sky floaters and VAE temporal flicker while tolerating mild loop drift.
"""
from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

log = logging.getLogger("server.recon_3d")


@dataclass
class ReconConfig:
    backend: str = "none"  # "none", "dry", or "lingbot_map2"
    map2_repo: str = "/content/lingbot-map-v2"
    weights_dir: str = "/content/lingbot-map-v2-weights"
    device: str = "cuda:0"
    compile_model: bool = False  # Eager BF16 + FlashInfer already runs at ~97 ms/frame!
    conf_threshold: float = 1.5
    min_voxel_hits: int = 2
    pixel_stride: int = 4
    max_voxels: int = 40000
    max_stream_points: int = 2000
    max_persistent_keyframes: int = 300  # Stay inside 320-view video RoPE sweet spot
    target_explored_cells: int = 1000
    emit_min_interval_s: float = 0.45
    d_ref_min_valid_ratio: float = 0.01
    d_ref_fallback_quantile: float = 0.80
    voxel_size_ratio: float = 0.015
    enable_metric_depth_anchor: bool = False
    metric_depth_min_m: float = 0.1
    metric_depth_max_m: float = 100.0


def _cover_resize_float2d(arr: np.ndarray, target_hw: tuple[int, int]) -> np.ndarray:
    """Resize a 2D float32 array to `target_hw` using aspect-preserving cover + center crop."""
    target_h, target_w = target_hw
    raw_h, raw_w = arr.shape[:2]
    arr_f32 = np.asarray(arr, dtype=np.float32)
    if (raw_h, raw_w) == (target_h, target_w):
        return arr_f32
    scale = max(target_w / raw_w, target_h / raw_h)
    resized_w, resized_h = round(raw_w * scale), round(raw_h * scale)
    img_f = Image.fromarray(arr_f32, mode="F")
    resized = img_f.resize((resized_w, resized_h), resample=Image.Resampling.BILINEAR)
    left, top = (resized_w - target_w) // 2, (resized_h - target_h) // 2
    cropped = resized.crop((left, top, left + target_w, top + target_h))
    return np.asarray(cropped, dtype=np.float32)


@dataclass
class MapUpdatePacket:
    """Protocol-aligned `map_update` payload emitted asynchronously by StreamingRecon3D."""

    chunk_id: int
    points_xyz: list[list[float]]
    points_rgb: list[list[int]]
    pose_map_c2w: list[list[float]]
    explored_ratio: float
    nearest_obstacle_dist: float
    collision_risk: float
    d_ref: float
    total_voxels: int
    consensus_points: int
    recon_ms: float
    server_ts_ms: int


class TemporalVoxelMap:
    """Scale-adaptive temporal voxel hash grid with multi-view hit voting & collision cone."""

    def __init__(
        self,
        *,
        conf_threshold: float = 1.5,
        min_hits: int = 2,
        pixel_stride: int = 4,
        max_voxels: int = 40000,
        max_stream_points: int = 2000,
        target_explored_cells: int = 1000,
        d_ref_min_valid_ratio: float = 0.01,
        d_ref_fallback_quantile: float = 0.80,
        voxel_size_ratio: float = 0.015,
    ) -> None:
        self.conf_threshold = conf_threshold
        self.min_hits = min_hits
        self.pixel_stride = pixel_stride
        self.max_voxels = max_voxels
        self.max_stream_points = max_stream_points
        self.target_explored_cells = max(1, target_explored_cells)
        self.d_ref_min_valid_ratio = d_ref_min_valid_ratio
        self.d_ref_fallback_quantile = d_ref_fallback_quantile
        self.voxel_size_ratio = voxel_size_ratio

        self.d_ref: float | None = None
        self.output_scale: float | None = None
        self.metric_calibrated: bool = False
        self.voxel_size: float = 0.01
        self._step = 0
        # key=(vx, vy, vz) -> [hits, sx, sy, sz, sr, sg, sb, last_step]
        self._voxels: dict[tuple[int, int, int], list[float]] = {}
        self._last_pose_map: np.ndarray = np.eye(4, dtype=np.float32)
        self._last_nearest_norm: float = 1.0

    def clear(self) -> None:
        self._voxels.clear()
        self.d_ref = None
        self.output_scale = None
        self.metric_calibrated = False
        self._step = 0
        self._last_pose_map = np.eye(4, dtype=np.float32)
        self._last_nearest_norm = 1.0

    def get_output_scale(self) -> float:
        """Return export scale factor (1/d_ref normalized, or metric meters/unit when anchored)."""
        if self.output_scale is not None:
            return self.output_scale
        return 1.0 / (self.d_ref or 1.0)

    def calibrate_from_prefix(
        self,
        depths: list[np.ndarray],
        confs: list[np.ndarray],
        *,
        first_depth_m: np.ndarray | None = None,
        metric_depth_min_m: float = 0.1,
        metric_depth_max_m: float = 100.0,
    ) -> tuple[float, float]:
        """Calibrate `d_ref` jointly over high-confidence prefix pixels & optional metric depth."""
        d_all = np.concatenate([np.asarray(d, dtype=np.float32).ravel() for d in depths])
        c_all = np.concatenate([np.asarray(c, dtype=np.float32).ravel() for c in confs])
        valid = np.isfinite(d_all) & (d_all > 1e-4)
        high_conf = valid & (c_all >= self.conf_threshold)

        if np.any(valid):
            min_hc = max(1, int(np.sum(valid) * self.d_ref_min_valid_ratio))
            if int(np.sum(high_conf)) >= min_hc:
                d_ref = float(np.median(d_all[high_conf]))
            else:
                q_val = float(np.quantile(c_all[valid], self.d_ref_fallback_quantile))
                top = valid & (c_all >= q_val)
                d_ref = float(np.median(d_all[top])) if np.any(top) else float(np.median(d_all[valid]))
        else:
            d_ref = 1.0

        self.d_ref = max(0.05, d_ref)
        self.voxel_size = max(0.005, self.voxel_size_ratio * self.d_ref)
        self.output_scale = 1.0 / self.d_ref
        self.metric_calibrated = False

        if first_depth_m is not None and len(depths) > 0:
            d0 = np.asarray(depths[0], dtype=np.float32)
            c0 = np.asarray(confs[0], dtype=np.float32)
            gt0 = _cover_resize_float2d(first_depth_m, d0.shape)
            gt_valid = (
                np.isfinite(gt0)
                & (gt0 >= metric_depth_min_m)
                & (gt0 <= metric_depth_max_m)
                & np.isfinite(d0)
                & (d0 > 1e-4)
            )
            gt_hc = gt_valid & (c0 >= self.conf_threshold)
            mask = gt_hc if int(np.sum(gt_hc)) >= 16 else gt_valid
            if np.any(mask):
                s_metric = float(np.median(gt0[mask] / d0[mask]))
                if np.isfinite(s_metric) and s_metric > 1e-4:
                    self.output_scale = s_metric
                    self.metric_calibrated = True

        return self.d_ref, self.output_scale

    def integrate(
        self,
        depth: np.ndarray,
        conf: np.ndarray,
        rgb_u8: np.ndarray,
        K: np.ndarray,
        T_c2w: np.ndarray,
    ) -> tuple[float, float]:
        """Unproject one frame into the voxel grid and return `(nearest_dist_norm, collision_risk)`."""
        self._step += 1
        self._last_pose_map = np.asarray(T_c2w, dtype=np.float32)

        if self.d_ref is None:
            self.calibrate_from_prefix([depth], [conf])

        d_ref = self.d_ref
        d_min, d_max = 0.12 * d_ref, 8.0 * d_ref

        H, W = depth.shape
        ys = np.arange(0, H, self.pixel_stride)
        xs = np.arange(0, W, self.pixel_stride)
        u, v = np.meshgrid(xs, ys)
        dv = depth[v, u]
        cv = conf[v, u]

        mask = (cv >= self.conf_threshold) & (dv >= d_min) & (dv <= d_max) & np.isfinite(dv)
        if not np.any(mask):
            return self._last_nearest_norm, self._compute_collision_risk(self._last_nearest_norm)

        um = u[mask].astype(np.float32)
        vm = v[mask].astype(np.float32)
        dm = dv[mask].astype(np.float32)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        xc = (um - cx) * dm / max(1e-6, fx)
        yc = (vm - cy) * dm / max(1e-6, fy)
        zc = dm

        # Forward safety cone in OpenCV camera frame
        cone = (np.abs(xc) < 0.25 * d_ref) & (np.abs(yc) < 0.20 * d_ref) & (zc > d_min)
        if np.any(cone):
            self._last_nearest_norm = float(np.percentile(zc[cone], 5)) / d_ref

        pts_cam = np.stack([xc, yc, zc], axis=-1)
        R = self._last_pose_map[:3, :3]
        t = self._last_pose_map[:3, 3]
        pts_w = pts_cam @ R.T + t

        if rgb_u8.shape[0] != H or rgb_u8.shape[1] != W:
            rgb_rs = np.asarray(
                Image.fromarray(rgb_u8).resize((W, H), Image.Resampling.BILINEAR), dtype=np.uint8
            )
        else:
            rgb_rs = rgb_u8
        cols = rgb_rs[v[mask], u[mask]]

        keys = np.floor(pts_w / self.voxel_size).astype(np.int32)
        step_f = float(self._step)
        voxels = self._voxels
        for ka, p, col in zip(keys, pts_w, cols):
            key = (int(ka[0]), int(ka[1]), int(ka[2]))
            acc = voxels.get(key)
            if acc is None:
                voxels[key] = [
                    1.0,
                    float(p[0]),
                    float(p[1]),
                    float(p[2]),
                    float(col[0]),
                    float(col[1]),
                    float(col[2]),
                    step_f,
                ]
            else:
                acc[0] += 1.0
                acc[1] += float(p[0])
                acc[2] += float(p[1])
                acc[3] += float(p[2])
                acc[4] += float(col[0])
                acc[5] += float(col[1])
                acc[6] += float(col[2])
                acc[7] = step_f

        if len(voxels) > self.max_voxels:
            self._evict_stale()

        return self._last_nearest_norm, self._compute_collision_risk(self._last_nearest_norm)

    def _evict_stale(self) -> None:
        """Drop oldest single-hit voxels to keep memory bounded and forgive mild loop drift."""
        target = int(self.max_voxels * 0.85)
        items = sorted(self._voxels.items(), key=lambda kv: (kv[1][0] >= self.min_hits, kv[1][7]))
        drop_n = max(0, len(items) - target)
        for key, _ in items[:drop_n]:
            self._voxels.pop(key, None)

    # TODO(wenhao): Overhaul collision sensing (near-clip wall detection, voxel consensus cone,
    # temporal smoothing, ground separation) together with the 8-frame prefix recon PR.
    @staticmethod
    def _compute_collision_risk(nearest_dist_norm: float) -> float:
        # 0.0 when obstacle >= 0.32 * d_ref; ramps smoothly to 1.0 at <= 0.14 * d_ref
        return float(np.clip((0.32 - nearest_dist_norm) / 0.18, 0.0, 1.0))

    def snapshot(self) -> tuple[list[list[float]], list[list[int]], float, int]:
        """Return downsampled `(points_xyz, points_rgb, explored_ratio, consensus_count)`."""
        min_h = float(self.min_hits)
        consensus = [acc for acc in self._voxels.values() if acc[0] >= min_h]
        # During very first frame before hits>=2 accumulates, fall back to hits>=1
        if not consensus and self._voxels:
            consensus = list(self._voxels.values())

        consensus_count = len(consensus)
        # 2D bird's-eye coverage on (vx, vz) plane
        cells_2d = {(k[0], k[2]) for k, acc in self._voxels.items() if acc[0] >= min_h}
        explored_ratio = float(min(1.0, len(cells_2d) / self.target_explored_cells))

        if consensus_count == 0:
            return [], [], explored_ratio, 0

        if consensus_count > self.max_stream_points:
            idxs = np.linspace(0, consensus_count - 1, self.max_stream_points, dtype=int)
            selected = [consensus[i] for i in idxs]
        else:
            selected = consensus

        d_scale = self.get_output_scale()
        xyz = [
            [
                round((a[1] / a[0]) * d_scale, 3),
                round((a[2] / a[0]) * d_scale, 3),
                round((a[3] / a[0]) * d_scale, 3),
            ]
            for a in selected
        ]
        rgb = [
            [int(a[4] / a[0]), int(a[5] / a[0]), int(a[6] / a[0])]
            for a in selected
        ]
        return xyz, rgb, round(explored_ratio, 4), consensus_count


class StreamingRecon3D:
    """Non-blocking sidecar 3D reconstruction worker fed by `WorldEngine` keyframes."""

    def __init__(self, config: ReconConfig) -> None:
        self.cfg = config
        self._vmap = TemporalVoxelMap(
            conf_threshold=config.conf_threshold,
            min_hits=config.min_voxel_hits,
            pixel_stride=config.pixel_stride,
            max_voxels=config.max_voxels,
            max_stream_points=config.max_stream_points,
            target_explored_cells=config.target_explored_cells,
            d_ref_min_valid_ratio=config.d_ref_min_valid_ratio,
            d_ref_fallback_quantile=config.d_ref_fallback_quantile,
            voxel_size_ratio=config.voxel_size_ratio,
        )
        self._callbacks: list[Callable[[MapUpdatePacket], None]] = []
        self._queue: queue.Queue = queue.Queue(maxsize=12)
        self._closed = threading.Event()
        self._worker: threading.Thread | None = None
        self._model: Any = None
        self._stream: Any = None
        self._torch: Any = None

        self._frames_in_rollout = 0
        self._persistent_in_rollout = 0
        self._pending_rgbs: list[np.ndarray] = []
        self._depth_lock = threading.Lock()
        self._active_first_depth_m: np.ndarray | None = None
        self._last_emit_ts = 0.0
        self._reset_flag = threading.Event()
        self.updates_emitted = 0
        self.error: BaseException | None = None

    def register_map_callback(self, cb: Callable[[MapUpdatePacket], None]) -> None:
        self._callbacks.append(cb)

    def set_first_depth_m(self, depth_m: np.ndarray | None) -> None:
        """Set or clear the optional metric depth anchor for the active session."""
        with self._depth_lock:
            self._active_first_depth_m = None if depth_m is None else np.asarray(depth_m, dtype=np.float32).copy()

    def start(self) -> None:
        if self.cfg.backend == "none" or self._worker is not None:
            return
        if self.cfg.backend == "lingbot_map2":
            self._load_map2()
        else:
            log.info("StreamingRecon3D started in DRY mode")
        self._worker = threading.Thread(target=self._loop, name="recon-3d-worker", daemon=True)
        self._worker.start()

    def _load_map2(self) -> None:
        repo = os.path.abspath(self.cfg.map2_repo)
        if repo not in sys.path:
            sys.path.insert(0, repo)
        venv_bin = str(Path(sys.executable).parent)
        os.environ["PATH"] = f"{venv_bin}:/usr/local/cuda/bin:" + os.environ.get("PATH", "")

        import torch
        from lingbot_map2.models import load_model

        self._torch = torch
        wdir = Path(self.cfg.weights_dir)
        t0 = time.monotonic()
        self._model = load_model(
            str(wdir / "model.safetensors"),
            config=str(wdir / "config.json"),
            device=self.cfg.device,
            depth=True,
            compile=self.cfg.compile_model,
        )
        self._stream = self._model.create_stream()
        log.info(
            "LingBot-Map 2.0 loaded in %.2fs (%dx%d, scale_frames=%d, compile=%s)",
            time.monotonic() - t0,
            self._model.width,
            self._model.height,
            self._model.config.scale_frames,
            self.cfg.compile_model,
        )

    def on_world_reset(self, hard: bool = True) -> None:
        """Invoked by WorldEngine on `init` or `reset` to clear map and restart causal stream."""
        if not hard:
            return
        self._reset_flag.set()
        # Drain stale queued frames from previous rollout
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def on_keyframe(
        self,
        global_chunk_id: int,
        rollout_chunk_id: int,
        frame_idx_in_chunk: int,
        rgb_hwc_u8: np.ndarray,
        pose_c2w: list[list[float]],
    ) -> None:
        """Non-blocking ingestion hook registered via `WorldEngine.register_3d_callback`."""
        if self.cfg.backend == "none" or self._closed.is_set():
            return
        item = (global_chunk_id, rollout_chunk_id, frame_idx_in_chunk, rgb_hwc_u8, pose_c2w)
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(item)
        except queue.Full:
            pass

    def _reset_stream_state(self) -> None:
        self._vmap.clear()
        self._frames_in_rollout = 0
        self._persistent_in_rollout = 0
        self._pending_rgbs.clear()
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = self._model.create_stream()
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
        log.info("StreamingRecon3D stream & voxel map reset cleanly")

    def _loop(self) -> None:
        try:
            while not self._closed.is_set():
                if self._reset_flag.is_set():
                    self._reset_flag.clear()
                    self._reset_stream_state()

                try:
                    item = self._queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                if item is None:
                    break

                if self._reset_flag.is_set():
                    self._reset_flag.clear()
                    self._reset_stream_state()

                global_chunk_id, rollout_chunk_id, frame_idx, rgb_u8, pose_cmd = item
                if self.cfg.backend == "dry":
                    self._process_dry(global_chunk_id, rgb_u8, pose_cmd)
                else:
                    self._process_map2(global_chunk_id, rgb_u8)
        except BaseException as exc:
            log.exception("StreamingRecon3D worker crashed")
            self.error = exc
        finally:
            if self._stream is not None:
                try:
                    self._stream.close()
                except Exception:
                    pass

    def _process_dry(self, chunk_id: int, rgb_u8: np.ndarray, pose_cmd: list[list[float]]) -> None:
        t0 = time.perf_counter()
        self._frames_in_rollout += 1
        H, W = 64, 96
        K = np.array([[70.0, 0.0, W / 2.0], [0.0, 70.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
        depth = 1.5 + 0.6 * np.sin(xx * 0.08 + chunk_id * 0.2) + 0.4 * (yy / H)
        conf = np.where(yy > H * 0.25, 2.5, 1.0).astype(np.float32)
        T = np.asarray(pose_cmd, dtype=np.float32)
        nearest_norm, risk = self._vmap.integrate(depth, conf, rgb_u8, K, T)
        recon_ms = (time.perf_counter() - t0) * 1000.0
        self._maybe_emit(chunk_id, T, nearest_norm, risk, recon_ms, force=(self._frames_in_rollout <= 2))

    def _process_map2(self, chunk_id: int, rgb_u8: np.ndarray) -> None:
        prefix_n = self._model.config.scale_frames
        is_prefix = self._frames_in_rollout < prefix_n
        is_persistent = is_prefix or (self._persistent_in_rollout < self.cfg.max_persistent_keyframes)

        self._pending_rgbs.append(rgb_u8)
        t0 = time.perf_counter()
        pred = self._stream.online(rgb_u8, persistent=is_persistent)
        if self._torch is not None:
            self._torch.cuda.synchronize()
        recon_ms = (time.perf_counter() - t0) * 1000.0

        self._frames_in_rollout += 1
        if is_persistent:
            self._persistent_in_rollout += 1
        if pred is None:
            return

        n_out = len(pred["poses_c2w"])
        if len(self._pending_rgbs) >= n_out:
            batch_rgbs = self._pending_rgbs[-n_out:]
        else:
            batch_rgbs = [rgb_u8] * (n_out - len(self._pending_rgbs)) + self._pending_rgbs
        self._pending_rgbs.clear()

        if n_out > 1 and self._vmap.d_ref is None:
            prefix_depths = [pred["depth"][j, :, :, 0] for j in range(n_out)]
            prefix_confs = [pred["depth_conf"][j] for j in range(n_out)]
            depth_m: np.ndarray | None = None
            if self.cfg.enable_metric_depth_anchor:
                with self._depth_lock:
                    if self._active_first_depth_m is not None:
                        depth_m = self._active_first_depth_m.copy()
            d_ref, scale = self._vmap.calibrate_from_prefix(
                prefix_depths,
                prefix_confs,
                first_depth_m=depth_m,
                metric_depth_min_m=self.cfg.metric_depth_min_m,
                metric_depth_max_m=self.cfg.metric_depth_max_m,
            )
            log.info(
                "Calibrated %d-frame prefix: d_ref=%.4f, output_scale=%.4f (metric=%s)",
                n_out,
                d_ref,
                scale,
                self._vmap.metric_calibrated,
            )

        nearest_norm, risk = 1.0, 0.0
        last_T = np.eye(4, dtype=np.float32)
        for j in range(n_out):
            last_T = pred["poses_c2w"][j]
            K = pred["intrinsics"][j]
            d = pred["depth"][j, :, :, 0]
            c = pred["depth_conf"][j]
            nearest_norm, risk = self._vmap.integrate(d, c, batch_rgbs[j], K, last_T)

        self._maybe_emit(chunk_id, last_T, nearest_norm, risk, recon_ms, force=(n_out > 1))

    def _maybe_emit(
        self,
        chunk_id: int,
        pose_map: np.ndarray,
        nearest_norm: float,
        risk: float,
        recon_ms: float,
        *,
        force: bool = False,
    ) -> None:
        now = time.monotonic()
        if not force and (now - self._last_emit_ts) < self.cfg.emit_min_interval_s:
            return
        self._last_emit_ts = now

        xyz, rgb, explored_ratio, consensus_count = self._vmap.snapshot()
        pose_scaled = np.asarray(pose_map, dtype=np.float32).copy()
        d_scale = self._vmap.get_output_scale()
        pose_scaled[:3, 3] *= d_scale

        pkt = MapUpdatePacket(
            chunk_id=chunk_id,
            points_xyz=xyz,
            points_rgb=rgb,
            pose_map_c2w=pose_scaled.tolist(),
            explored_ratio=explored_ratio,
            nearest_obstacle_dist=round(nearest_norm, 3),
            collision_risk=round(risk, 3),
            d_ref=round(self._vmap.d_ref or 1.0, 4),
            total_voxels=len(self._vmap._voxels),
            consensus_points=consensus_count,
            recon_ms=round(recon_ms, 2),
            server_ts_ms=int(time.time() * 1000),
        )
        self.updates_emitted += 1
        for cb in self._callbacks:
            try:
                cb(pkt)
            except Exception:
                log.exception("Map callback error")

    def close(self, timeout: float = 5.0) -> None:
        self._closed.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._worker is not None:
            self._worker.join(timeout)
            self._worker = None
