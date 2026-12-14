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

3. Auto-Scale Calibration & True Multi-View Voxel Consensus:
   - `LingBot-Map 2.0` outputs arbitrary pseudo-metric scene scale. We auto-calibrate the
     reference scene depth d_ref jointly over high-confidence prefix pixels (8-frame prefix)
     and optionally anchor to true metric depth (`enable_metric_depth_anchor`):
         voxel_size = max(0.005, voxel_size_ratio * d_ref)
         d_min = 0.12 * d_ref,   d_max = 8.0 * d_ref
   - Both emitted `points_xyz` and `pose_map_c2w[:3, 3]` are scaled identically via
     `get_output_scale()` (`1 / d_ref` normalized or `s_metric`) so client radar pose
     and consensus point cloud share the exact same coordinate frame.
   - Each frame pre-aggregates points by voxel cell (`np.unique`) so `view_hits` increments
     by at most `+1` per frame, preventing dense single-frame pixels from bypassing `min_hits >= 2`.
   - Steady-state keyframes pass through a 3-tier `persistent` gate (persist / read-only query /
     static skip) to preserve the 64-frame sliding window and 300-keyframe RoPE budget.

4. Hybrid Collision Sensing & Asymmetric Smoothing:
   - Primary channel: active consensus voxels (`view_hits >= min_hits`, observed within
     `active_voxel_window_steps`) filtered to the world-vertical torso band `|Y_w - t_y| <= 0.18 * d_ref`
     (eliminating false floor alarms on downward camera pitch) and evaluated across both
     the forward corridor and 360-degree body radius (catching strafe/reverse collisions).
   - Secondary channel: single-frame near-clip wall detection (`conf >= 1.5` & `0 < d < d_min`,
     disambiguating wall contact from open sky) + close corridor outpost with 2-frame
     consecutive confirmation, fused through fast-attack / slow-release EMA smoothing.
"""
from __future__ import annotations

import logging
import math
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
    persist_min_trans: float = 0.35
    persist_min_rot_deg: float = 12.0
    query_min_trans: float = 0.05
    query_min_rot_deg: float = 3.0
    active_voxel_window_steps: int = 32
    near_stream_radius_dref: float = 2.5
    near_stream_fraction: float = 0.5
    torso_height_half_dref: float = 0.18
    front_corridor_half_x_dref: float = 0.25
    front_warn_dref: float = 0.32
    front_crit_dref: float = 0.14
    body_warn_dref: float = 0.20
    body_crit_dref: float = 0.08
    near_clip_min_ratio: float = 0.05
    raw_outpost_confirm_frames: int = 2
    risk_attack_alpha: float = 0.65
    risk_release_alpha: float = 0.30


def _pose_delta_metrics(T_ref: np.ndarray, T_cur: np.ndarray) -> tuple[float, float]:
    """Return `(translation_norm, rotation_deg)` between two 4x4 SE(3) poses."""
    trans = float(np.linalg.norm(T_cur[:3, 3] - T_ref[:3, 3]))
    R_rel = T_ref[:3, :3].T @ T_cur[:3, :3]
    cos_theta = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
    rot_deg = math.degrees(math.acos(cos_theta))
    return trans, rot_deg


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
    """Scale-adaptive temporal voxel hash grid with true multi-frame voting & hybrid collision."""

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
        active_voxel_window_steps: int = 32,
        near_stream_radius_dref: float = 2.5,
        near_stream_fraction: float = 0.5,
        torso_height_half_dref: float = 0.18,
        front_corridor_half_x_dref: float = 0.25,
        front_warn_dref: float = 0.32,
        front_crit_dref: float = 0.14,
        body_warn_dref: float = 0.20,
        body_crit_dref: float = 0.08,
        near_clip_min_ratio: float = 0.05,
        raw_outpost_confirm_frames: int = 2,
        risk_attack_alpha: float = 0.65,
        risk_release_alpha: float = 0.30,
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
        self.active_voxel_window_steps = active_voxel_window_steps
        self.near_stream_radius_dref = near_stream_radius_dref
        self.near_stream_fraction = near_stream_fraction
        self.torso_height_half_dref = torso_height_half_dref
        self.front_corridor_half_x_dref = front_corridor_half_x_dref
        self.front_warn_dref = front_warn_dref
        self.front_crit_dref = front_crit_dref
        self.body_warn_dref = body_warn_dref
        self.body_crit_dref = body_crit_dref
        self.near_clip_min_ratio = near_clip_min_ratio
        self.raw_outpost_confirm_frames = max(1, raw_outpost_confirm_frames)
        self.risk_attack_alpha = risk_attack_alpha
        self.risk_release_alpha = risk_release_alpha

        self.d_ref: float | None = None
        self.output_scale: float | None = None
        self.metric_calibrated: bool = False
        self.voxel_size: float = 0.01
        self._step = 0
        # key=(vx, vy, vz) -> [view_hits, point_count, sx, sy, sz, sr, sg, sb, last_step]
        self._voxels: dict[tuple[int, int, int], list[float]] = {}
        self._last_pose_map: np.ndarray = np.eye(4, dtype=np.float32)
        self._last_nearest_norm: float = 8.0
        self._smooth_risk: float = 0.0
        self._raw_near_streak: int = 0

    def clear(self) -> None:
        self._voxels.clear()
        self.d_ref = None
        self.output_scale = None
        self.metric_calibrated = False
        self._step = 0
        self._last_pose_map = np.eye(4, dtype=np.float32)
        self._last_nearest_norm = 8.0
        self._smooth_risk = 0.0
        self._raw_near_streak = 0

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
        if np.any(mask):
            um = u[mask].astype(np.float32)
            vm = v[mask].astype(np.float32)
            dm = dv[mask].astype(np.float32)
            fx, fy = float(K[0, 0]), float(K[1, 1])
            cx, cy = float(K[0, 2]), float(K[1, 2])

            xc = (um - cx) * dm / max(1e-6, fx)
            yc = (vm - cy) * dm / max(1e-6, fy)
            zc = dm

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
            cols = rgb_rs[v[mask], u[mask]].astype(np.float64)

            # Pre-aggregate points per voxel within this single frame so `view_hits`
            # increments by at most +1 per frame (preventing same-frame multi-pixel bypass).
            keys = np.floor(pts_w / self.voxel_size).astype(np.int32)
            uniq_keys, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
            n_u = len(uniq_keys)
            sum_x = np.bincount(inv, weights=pts_w[:, 0], minlength=n_u)
            sum_y = np.bincount(inv, weights=pts_w[:, 1], minlength=n_u)
            sum_z = np.bincount(inv, weights=pts_w[:, 2], minlength=n_u)
            sum_r = np.bincount(inv, weights=cols[:, 0], minlength=n_u)
            sum_g = np.bincount(inv, weights=cols[:, 1], minlength=n_u)
            sum_b = np.bincount(inv, weights=cols[:, 2], minlength=n_u)

            step_f = float(self._step)
            voxels = self._voxels
            for idx_u, ka in enumerate(uniq_keys):
                key = (int(ka[0]), int(ka[1]), int(ka[2]))
                cnt = float(counts[idx_u])
                sx, sy, sz = float(sum_x[idx_u]), float(sum_y[idx_u]), float(sum_z[idx_u])
                sr, sg, sb = float(sum_r[idx_u]), float(sum_g[idx_u]), float(sum_b[idx_u])
                acc = voxels.get(key)
                if acc is None:
                    voxels[key] = [1.0, cnt, sx, sy, sz, sr, sg, sb, step_f]
                else:
                    acc[0] += 1.0
                    acc[1] += cnt
                    acc[2] += sx
                    acc[3] += sy
                    acc[4] += sz
                    acc[5] += sr
                    acc[6] += sg
                    acc[7] += sb
                    acc[8] = step_f

            if len(voxels) > self.max_voxels:
                self._evict_stale()

        return self.evaluate_collision(depth, conf, K, self._last_pose_map)

    def query_only(
        self,
        depth: np.ndarray,
        conf: np.ndarray,
        K: np.ndarray,
        T_c2w: np.ndarray,
    ) -> tuple[float, float]:
        """Evaluate pose + collision for Tier-2 read-only frames without mutating voxels."""
        self._last_pose_map = np.asarray(T_c2w, dtype=np.float32)
        if self.d_ref is None:
            self.calibrate_from_prefix([depth], [conf])
        return self.evaluate_collision(depth, conf, K, self._last_pose_map)

    def evaluate_collision(
        self,
        depth: np.ndarray,
        conf: np.ndarray,
        K: np.ndarray,
        T_c2w: np.ndarray,
    ) -> tuple[float, float]:
        """Hybrid collision sensing: active consensus voxels + 2-frame near-clip outpost + EMA."""
        d_ref = self.d_ref or 1.0
        d_min, d_max = 0.12 * d_ref, 8.0 * d_ref
        T = np.asarray(T_c2w, dtype=np.float32)
        R = T[:3, :3]
        t = T[:3, 3]

        # 1. Primary channel: active consensus voxels in world-vertical torso band
        d_front_voxel = float("inf")
        d_body_voxel = float("inf")
        min_h = float(self.min_hits)
        active = [
            acc
            for acc in self._voxels.values()
            if acc[0] >= min_h and (self._step - acc[8]) <= self.active_voxel_window_steps
        ]
        if active:
            P_w = np.array(
                [[a[2] / a[1], a[3] / a[1], a[4] / a[1]] for a in active],
                dtype=np.float32,
            )
            torso = np.abs(P_w[:, 1] - t[1]) <= self.torso_height_half_dref * d_ref
            if np.any(torso):
                # World-to-camera: P_c = R^T @ (P_w - t) = (P_w - t) @ R
                P_c = (P_w[torso] - t) @ R
                front = (P_c[:, 2] > 0.0) & (np.abs(P_c[:, 0]) < self.front_corridor_half_x_dref * d_ref)
                if np.any(front):
                    d_front_voxel = float(np.percentile(P_c[front, 2], 5)) / d_ref
                horiz_r = np.hypot(P_c[:, 0], P_c[:, 2])
                if horiz_r.size > 0:
                    d_body_voxel = float(np.percentile(horiz_r, 5)) / d_ref

        risk_front_v = self._ramp_risk(d_front_voxel, self.front_warn_dref, self.front_crit_dref)
        risk_body_v = self._ramp_risk(d_body_voxel, self.body_warn_dref, self.body_crit_dref)
        risk_voxel = max(risk_front_v, risk_body_v)
        d_voxel = min(d_front_voxel, d_body_voxel)

        # 2. Secondary channel: single-frame near-clip wall contact + close obstacle outpost
        H, W = depth.shape
        ys = np.arange(0, H, self.pixel_stride)
        xs = np.arange(0, W, self.pixel_stride)
        u, v = np.meshgrid(xs, ys)
        dv = depth[v, u]
        cv = conf[v, u]
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])
        nx = (u.astype(np.float32) - cx) / max(1e-6, fx)
        ny = (v.astype(np.float32) - cy) / max(1e-6, fy)

        center = (np.abs(nx) <= 0.45) & (np.abs(ny) <= 0.35)
        n_center = int(np.sum(center))
        near_clip = (
            center
            & (cv >= self.conf_threshold)
            & np.isfinite(dv)
            & (dv > 1e-4)
            & (dv < d_min)
        )
        if n_center > 0 and (int(np.sum(near_clip)) / n_center) >= self.near_clip_min_ratio:
            d_raw = 0.05
        else:
            d_raw = float("inf")
            valid_raw = (
                (cv >= self.conf_threshold)
                & np.isfinite(dv)
                & (dv >= d_min)
                & (dv <= d_max)
            )
            if np.any(valid_raw):
                dm = dv[valid_raw].astype(np.float32)
                xc = nx[valid_raw] * dm
                yc = ny[valid_raw] * dm
                zc = dm
                P_c_raw = np.stack([xc, yc, zc], axis=-1)
                dy_w = (P_c_raw @ R.T)[:, 1]
                corridor = (np.abs(xc) < self.front_corridor_half_x_dref * d_ref) & (
                    np.abs(dy_w) <= self.torso_height_half_dref * d_ref
                )
                if np.any(corridor):
                    d_raw = float(np.percentile(zc[corridor], 5)) / d_ref

        if d_raw < self.front_warn_dref:
            self._raw_near_streak += 1
        else:
            self._raw_near_streak = 0

        if self._raw_near_streak >= self.raw_outpost_confirm_frames:
            d_raw_confirmed = d_raw
            risk_raw = self._ramp_risk(d_raw_confirmed, self.front_warn_dref, self.front_crit_dref)
        else:
            d_raw_confirmed = float("inf")
            risk_raw = 0.0

        # 3. Fusion + fast-attack / slow-release EMA smoothing
        raw_risk = max(risk_voxel, risk_raw)
        alpha = self.risk_attack_alpha if raw_risk >= self._smooth_risk else self.risk_release_alpha
        self._smooth_risk = float(np.clip(alpha * raw_risk + (1.0 - alpha) * self._smooth_risk, 0.0, 1.0))

        d_eff = min(d_voxel, d_raw_confirmed)
        self._last_nearest_norm = float(min(d_eff, 8.0)) if math.isfinite(d_eff) else 8.0
        return self._last_nearest_norm, self._smooth_risk

    def _evict_stale(self) -> None:
        """Drop oldest single-hit voxels to keep memory bounded and forgive mild loop drift."""
        target = int(self.max_voxels * 0.85)
        items = sorted(self._voxels.items(), key=lambda kv: (kv[1][0] >= self.min_hits, kv[1][8]))
        drop_n = max(0, len(items) - target)
        for key, _ in items[:drop_n]:
            self._voxels.pop(key, None)

    @staticmethod
    def _ramp_risk(dist_norm: float, warn_dref: float, crit_dref: float) -> float:
        if not math.isfinite(dist_norm):
            return 0.0
        span = max(1e-6, warn_dref - crit_dref)
        return float(np.clip((warn_dref - dist_norm) / span, 0.0, 1.0))

    @staticmethod
    def _compute_collision_risk(nearest_dist_norm: float) -> float:
        # 0.0 when obstacle >= 0.32 * d_ref; ramps smoothly to 1.0 at <= 0.14 * d_ref
        return TemporalVoxelMap._ramp_risk(nearest_dist_norm, 0.32, 0.14)

    def snapshot(self) -> tuple[list[list[float]], list[list[int]], float, int]:
        """Return near-first + global downsampled `(points_xyz, points_rgb, explored_ratio, consensus_count)`."""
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
            d_ref = self.d_ref or 1.0
            t_cur = self._last_pose_map[:3, 3]
            centroids = np.array(
                [[a[2] / a[1], a[3] / a[1], a[4] / a[1]] for a in consensus],
                dtype=np.float32,
            )
            dist_sq = np.sum((centroids - t_cur) ** 2, axis=1)
            r_sq = (self.near_stream_radius_dref * d_ref) ** 2
            near_mask = dist_sq <= r_sq
            near_idxs = np.flatnonzero(near_mask)
            far_idxs = np.flatnonzero(~near_mask)

            near_cap = min(len(near_idxs), max(0, int(self.max_stream_points * self.near_stream_fraction)))
            if len(near_idxs) > 0 and near_cap > 0:
                near_sorted = near_idxs[np.argsort(dist_sq[near_idxs])]
                if len(near_sorted) > near_cap:
                    pick_n = np.linspace(0, len(near_sorted) - 1, near_cap, dtype=int)
                    chosen_near = near_sorted[pick_n]
                    unused_near_mask = np.ones(len(near_sorted), dtype=bool)
                    unused_near_mask[pick_n] = False
                    rem_near = near_sorted[unused_near_mask]
                else:
                    chosen_near = near_sorted
                    rem_near = np.empty(0, dtype=int)
            else:
                chosen_near = np.empty(0, dtype=int)
                rem_near = near_idxs

            rem_budget = self.max_stream_points - len(chosen_near)
            if len(far_idxs) > rem_budget and rem_budget > 0:
                chosen_far = far_idxs[np.linspace(0, len(far_idxs) - 1, rem_budget, dtype=int)]
            else:
                chosen_far = far_idxs[:rem_budget] if rem_budget > 0 else np.empty(0, dtype=int)

            still_needed = self.max_stream_points - len(chosen_near) - len(chosen_far)
            chosen_extra = rem_near[:still_needed] if still_needed > 0 and len(rem_near) > 0 else np.empty(0, dtype=int)
            final_idxs = np.concatenate([chosen_near, chosen_far, chosen_extra]).astype(int)
            selected = [consensus[int(i)] for i in final_idxs]
        else:
            selected = consensus

        d_scale = self.get_output_scale()
        xyz = [
            [
                round((a[2] / a[1]) * d_scale, 3),
                round((a[3] / a[1]) * d_scale, 3),
                round((a[4] / a[1]) * d_scale, 3),
            ]
            for a in selected
        ]
        rgb = [
            [int(a[5] / a[1]), int(a[6] / a[1]), int(a[7] / a[1])]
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
            active_voxel_window_steps=config.active_voxel_window_steps,
            near_stream_radius_dref=config.near_stream_radius_dref,
            near_stream_fraction=config.near_stream_fraction,
            torso_height_half_dref=config.torso_height_half_dref,
            front_corridor_half_x_dref=config.front_corridor_half_x_dref,
            front_warn_dref=config.front_warn_dref,
            front_crit_dref=config.front_crit_dref,
            body_warn_dref=config.body_warn_dref,
            body_crit_dref=config.body_crit_dref,
            near_clip_min_ratio=config.near_clip_min_ratio,
            raw_outpost_confirm_frames=config.raw_outpost_confirm_frames,
            risk_attack_alpha=config.risk_attack_alpha,
            risk_release_alpha=config.risk_release_alpha,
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
        self._last_persist_cmd_pose: np.ndarray | None = None
        self._last_seen_cmd_pose: np.ndarray | None = None
        self._depth_lock = threading.Lock()
        self._active_first_depth_m: np.ndarray | None = None
        self._last_emit_ts = 0.0
        self._reset_flag = threading.Event()
        self._warm_ready = threading.Event()
        self.updates_emitted = 0
        self.skipped_static_frames = 0
        self.query_only_frames = 0
        self.error: BaseException | None = None

    @property
    def is_warm(self) -> bool:
        return self._warm_ready.is_set()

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
            self._warm_ready.set()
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
        self._last_persist_cmd_pose = None
        self._last_seen_cmd_pose = None
        if self._stream is not None:
            try:
                self._stream.close()
            except Exception:
                pass
            self._stream = self._model.create_stream()
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()
        log.info("StreamingRecon3D stream & voxel map reset cleanly")

    def _warmup_map2(self) -> None:
        """Pre-compile FlashInfer kernels once at startup so the first player session does not stall."""
        if self._stream is None or self._model is None:
            self._warm_ready.set()
            return
        t0 = time.monotonic()
        try:
            n_warmup = int(getattr(self._model.config, "scale_frames", 8) or 8)
            h = int(getattr(self._model, "height", 288) or 288)
            w = int(getattr(self._model, "width", 512) or 512)
            dummy = np.zeros((h, w, 3), dtype=np.uint8)
            for _ in range(n_warmup):
                self._stream.online(dummy, persistent=True)
            if self._torch is not None and self._torch.cuda.is_available():
                self._torch.cuda.synchronize()
            self._reset_stream_state()
            log.info("LingBot-Map 2.0 FlashInfer warm-up completed in %.2fs", time.monotonic() - t0)
        except Exception:
            log.exception("LingBot-Map 2.0 warm-up failed; continuing lazily")
        finally:
            self._warm_ready.set()

    def _loop(self) -> None:
        try:
            if self.cfg.backend == "lingbot_map2" and self._stream is not None and not self._warm_ready.is_set():
                self._warmup_map2()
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
                    self._process_map2(global_chunk_id, rgb_u8, pose_cmd=pose_cmd)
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

    def _classify_steady_tier(self, pose_cmd: np.ndarray | None) -> str:
        """Route steady-state keyframes into `persist` (write KV+voxels), `query`, or `skip`."""
        can_persist = self._persistent_in_rollout < self.cfg.max_persistent_keyframes
        if pose_cmd is None or self._last_persist_cmd_pose is None:
            return "persist" if can_persist else "query"

        dt_p, dr_p = _pose_delta_metrics(self._last_persist_cmd_pose, pose_cmd)
        if can_persist and (dt_p >= self.cfg.persist_min_trans or dr_p >= self.cfg.persist_min_rot_deg):
            return "persist"

        ref_seen = (
            self._last_seen_cmd_pose
            if self._last_seen_cmd_pose is not None
            else self._last_persist_cmd_pose
        )
        dt_s, dr_s = _pose_delta_metrics(ref_seen, pose_cmd)
        if dt_s >= self.cfg.query_min_trans or dr_s >= self.cfg.query_min_rot_deg:
            return "query"
        return "skip"

    def _process_map2(
        self,
        chunk_id: int,
        rgb_u8: np.ndarray,
        pose_cmd: list[list[float]] | np.ndarray | None = None,
    ) -> None:
        prefix_n = self._model.config.scale_frames
        is_prefix = self._frames_in_rollout < prefix_n
        pose_arr = np.asarray(pose_cmd, dtype=np.float32) if pose_cmd is not None else None

        if is_prefix:
            tier = "persist"
        else:
            tier = self._classify_steady_tier(pose_arr)
            if tier == "skip":
                self.skipped_static_frames += 1
                return

        is_persistent = tier == "persist"
        if is_persistent:
            self._pending_rgbs.append(rgb_u8)

        t0 = time.perf_counter()
        pred = self._stream.online(rgb_u8, persistent=is_persistent)
        if self._torch is not None:
            self._torch.cuda.synchronize()
        recon_ms = (time.perf_counter() - t0) * 1000.0

        self._frames_in_rollout += 1
        if is_persistent:
            self._persistent_in_rollout += 1
        if pose_arr is not None:
            self._last_seen_cmd_pose = pose_arr.copy()
            if is_persistent:
                self._last_persist_cmd_pose = pose_arr.copy()

        if pred is None:
            return

        n_out = len(pred["poses_c2w"])
        if is_persistent:
            if len(self._pending_rgbs) >= n_out:
                batch_rgbs = self._pending_rgbs[-n_out:]
            else:
                batch_rgbs = [rgb_u8] * (n_out - len(self._pending_rgbs)) + self._pending_rgbs
            self._pending_rgbs.clear()
        else:
            batch_rgbs = [rgb_u8] * n_out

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

        nearest_norm, risk = 8.0, self._vmap._smooth_risk
        last_T = np.eye(4, dtype=np.float32)
        for j in range(n_out):
            last_T = pred["poses_c2w"][j]
            K = pred["intrinsics"][j]
            d = pred["depth"][j, :, :, 0]
            c = pred["depth_conf"][j]
            if is_persistent:
                nearest_norm, risk = self._vmap.integrate(d, c, batch_rgbs[j], K, last_T)
            else:
                self.query_only_frames += 1
                nearest_norm, risk = self._vmap.query_only(d, c, K, last_T)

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
