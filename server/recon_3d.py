"""Real-time ego-centric streaming 3D point-cloud & collision (`LingBot-Map 2.0`).

Coordinate-Frame & Mathematical Derivations
-------------------------------------------
1. OpenCV Camera Frame (shared by BOTH `LingBot-World 2.0` and `LingBot-Map 2.0`):
   - +X: right, +Y: down, +Z: forward (optical axis).
   - Given predicted depth map D(v, u), confidence map C(v, u), intrinsics K, and visual
     camera-to-world pose T_map = [R | t] in SE(3) from `LingBot-Map 2.0`:
         P_c = [ (u - c_x) * d / f_x,  (v - c_y) * d / f_y,  d ]^T
         P_w = R @ P_c + t.

2. Why Ego-Centric FOV-Bounded Ultra-Short Sliding Window (Option A)?
   - Generative world models (`LingBot-World 2.0`) lack persistent long-horizon 3D world
     memory and exhibit ~12.6% Action-Geometry Slip; concurrently, `LingBot-Map 2.0` runs at
     ~0.8-1.4 s/update on a shared G4 GPU. Global incremental mapping accumulates stale
     ghost geometry and misses newly turned regions due to queue lag + `min_hits >= 2`.
   - Steady-state `on_keyframe` therefore drops stale queued frames (`maxsize=1` effective),
     while `TemporalVoxelMap` maintains a camera-centric sliding window of `sliding_window_steps`
     epochs pruned to the current camera frustum `(±frustum_half_hfov_deg, ±frustum_half_vfov_deg,
     dist <= frustum_max_dist_dref * d_ref)` union a 360-degree close safety bubble
     `(dist <= body_keep_radius_dref * d_ref)`. Old or out-of-frustum voxels are shed immediately;
     cumulative 2D explored cells remain tracked in `_visited_cells_2d` for monotonic `explored_ratio`.

3. Dual Confidence Gating & Auto-Scale Calibration:
   - `d_ref` calibration, `solid_hits`, and collision sensing use the strict
     `eff_col_conf = max(conf_threshold, collision_conf_threshold)` (default `1.5`), keeping
     soft collision and near-clip detection immune to low-confidence foliage/sky noise.
   - Visual point-cloud unprojection uses `conf_threshold` (default `1.15`) and immediately
     surfaces latest-epoch FOV points in `snapshot()` (`include_current_frame_in_snapshot=True`),
     preserving tree canopies and fast turns without false collision alarms.

4. Angular-Stratified `snapshot()` Downsampling & Hybrid Collision:
   - When candidates exceed `max_stream_points`, points are partitioned into near/far pools and
     selected via `(az_bins x el_bins)` water-filling + per-bucket `linspace` depth stratification
     so dense foreground ground cannot starve upper foliage or side ruins.
   - Hybrid collision evaluates active `solid_hits >= min_hits` voxels in the world-vertical
     torso band `|Y_w - t_y| <= 0.18 * d_ref` (forward corridor + 360-degree body envelope) fused
     with 2-frame near-clip / close-corridor confirmation through fast-attack / slow-release EMA.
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
    conf_threshold: float = 1.15
    collision_conf_threshold: float = 1.5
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
    sliding_window_steps: int = 4
    active_voxel_window_steps: int = 4
    enable_frustum_pruning: bool = True
    frustum_half_hfov_deg: float = 60.0
    frustum_half_vfov_deg: float = 45.0
    frustum_max_dist_dref: float = 4.0
    body_keep_radius_dref: float = 0.60
    include_current_frame_in_snapshot: bool = True
    snapshot_az_bins: int = 16
    snapshot_el_bins: int = 10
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
    """Ego-centric short-window voxel hash grid with dual-confidence & stratified export."""

    def __init__(
        self,
        *,
        conf_threshold: float = 1.15,
        collision_conf_threshold: float = 1.5,
        min_hits: int = 2,
        pixel_stride: int = 4,
        max_voxels: int = 40000,
        max_stream_points: int = 2000,
        target_explored_cells: int = 1000,
        d_ref_min_valid_ratio: float = 0.01,
        d_ref_fallback_quantile: float = 0.80,
        voxel_size_ratio: float = 0.015,
        sliding_window_steps: int = 4,
        active_voxel_window_steps: int = 4,
        enable_frustum_pruning: bool = True,
        frustum_half_hfov_deg: float = 60.0,
        frustum_half_vfov_deg: float = 45.0,
        frustum_max_dist_dref: float = 4.0,
        body_keep_radius_dref: float = 0.60,
        include_current_frame_in_snapshot: bool = True,
        snapshot_az_bins: int = 16,
        snapshot_el_bins: int = 10,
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
        self.collision_conf_threshold = collision_conf_threshold
        self.min_hits = min_hits
        self.pixel_stride = pixel_stride
        self.max_voxels = max_voxels
        self.max_stream_points = max_stream_points
        self.target_explored_cells = max(1, target_explored_cells)
        self.d_ref_min_valid_ratio = d_ref_min_valid_ratio
        self.d_ref_fallback_quantile = d_ref_fallback_quantile
        self.voxel_size_ratio = voxel_size_ratio
        self.sliding_window_steps = max(0, int(sliding_window_steps))
        self.active_voxel_window_steps = max(0, int(active_voxel_window_steps))
        self.enable_frustum_pruning = bool(enable_frustum_pruning)
        self.frustum_half_hfov_deg = float(frustum_half_hfov_deg)
        self.frustum_half_vfov_deg = float(frustum_half_vfov_deg)
        self.frustum_max_dist_dref = float(frustum_max_dist_dref)
        self.body_keep_radius_dref = float(body_keep_radius_dref)
        self.include_current_frame_in_snapshot = bool(include_current_frame_in_snapshot)
        self.snapshot_az_bins = max(1, int(snapshot_az_bins))
        self.snapshot_el_bins = max(1, int(snapshot_el_bins))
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
        self._epoch: int = 0
        # key=(vx, vy, vz) -> [view_hits, point_count, sx, sy, sz, sr, sg, sb, last_epoch, solid_hits]
        self._voxels: dict[tuple[int, int, int], list[float]] = {}
        self._visited_cells_2d: set[tuple[int, int]] = set()
        self._latest_query_xyz: np.ndarray | None = None
        self._latest_query_rgb: np.ndarray | None = None
        self._last_pose_map: np.ndarray = np.eye(4, dtype=np.float32)
        self._last_nearest_norm: float = 8.0
        self._smooth_risk: float = 0.0
        self._raw_near_streak: int = 0

    @property
    def _eff_collision_conf(self) -> float:
        return max(self.conf_threshold, self.collision_conf_threshold)

    def clear(self) -> None:
        self._voxels.clear()
        self._visited_cells_2d.clear()
        self._latest_query_xyz = None
        self._latest_query_rgb = None
        self.d_ref = None
        self.output_scale = None
        self.metric_calibrated = False
        self._epoch = 0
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
        eff_col_conf = self._eff_collision_conf
        high_conf = valid & (c_all >= eff_col_conf)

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
            gt_hc = gt_valid & (c0 >= eff_col_conf)
            mask = gt_hc if int(np.sum(gt_hc)) >= 16 else gt_valid
            if np.any(mask):
                s_metric = float(np.median(gt0[mask] / d0[mask]))
                if np.isfinite(s_metric) and s_metric > 1e-4:
                    self.output_scale = s_metric
                    self.metric_calibrated = True

        return self.d_ref, self.output_scale

    def _unproject_frame(
        self,
        depth: np.ndarray,
        conf: np.ndarray,
        rgb_u8: np.ndarray,
        K: np.ndarray,
        T_c2w: np.ndarray,
        *,
        conf_min: float,
        d_min: float,
        d_max: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Unproject valid pixels from one RGB-D frame into world `(pts_w, cols_f64, conf_vals)`."""
        H, W = depth.shape
        ys = np.arange(0, H, self.pixel_stride)
        xs = np.arange(0, W, self.pixel_stride)
        u, v = np.meshgrid(xs, ys)
        dv = depth[v, u]
        cv = conf[v, u]

        mask = (cv >= conf_min) & (dv >= d_min) & (dv <= d_max) & np.isfinite(dv)
        if not np.any(mask):
            return None

        um = u[mask].astype(np.float32)
        vm = v[mask].astype(np.float32)
        dm = dv[mask].astype(np.float32)
        fx, fy = float(K[0, 0]), float(K[1, 1])
        cx, cy = float(K[0, 2]), float(K[1, 2])

        xc = (um - cx) * dm / max(1e-6, fx)
        yc = (vm - cy) * dm / max(1e-6, fy)
        pts_cam = np.stack([xc, yc, dm], axis=-1)
        R = T_c2w[:3, :3]
        t = T_c2w[:3, 3]
        pts_w = pts_cam @ R.T + t

        if rgb_u8.shape[0] != H or rgb_u8.shape[1] != W:
            rgb_rs = np.asarray(
                Image.fromarray(rgb_u8).resize((W, H), Image.Resampling.BILINEAR), dtype=np.uint8
            )
        else:
            rgb_rs = rgb_u8
        cols = rgb_rs[v[mask], u[mask]].astype(np.float64)
        return pts_w, cols, cv[mask].astype(np.float32)

    def _prune_ego_window(self, T_c2w: np.ndarray) -> int:
        """Drop voxels outside the current camera frustum/safety bubble or past sliding TTL."""
        if not self._voxels:
            return 0
        d_ref = self.d_ref or 1.0
        T = np.asarray(T_c2w, dtype=np.float32)
        R = T[:3, :3]
        t = T[:3, 3]

        keys = list(self._voxels.keys())
        vals = list(self._voxels.values())
        cnt = np.array([a[1] for a in vals], dtype=np.float32)
        sums = np.array([[a[2], a[3], a[4]] for a in vals], dtype=np.float32)
        P_w = sums / np.maximum(cnt[:, None], 1e-6)
        epochs = np.array([a[8] for a in vals], dtype=np.float32)

        fresh = (float(self._epoch) - epochs) <= float(self.sliding_window_steps)
        P_c = (P_w - t) @ R
        dist = np.linalg.norm(P_c, axis=1)
        in_body_bubble = dist <= (self.body_keep_radius_dref * d_ref)

        z_safe = np.maximum(P_c[:, 2], 1e-6)
        az = np.abs(np.arctan2(P_c[:, 0], z_safe))
        el = np.abs(np.arctan2(P_c[:, 1], np.hypot(P_c[:, 0], z_safe)))
        in_frustum = (
            (P_c[:, 2] > 0.0)
            & (dist <= self.frustum_max_dist_dref * d_ref)
            & (az <= math.radians(self.frustum_half_hfov_deg))
            & (el <= math.radians(self.frustum_half_vfov_deg))
        )
        keep = fresh & (in_frustum | in_body_bubble)

        dropped = 0
        for idx, k in enumerate(keys):
            if not keep[idx]:
                self._voxels.pop(k, None)
                dropped += 1
        return dropped

    def integrate(
        self,
        depth: np.ndarray,
        conf: np.ndarray,
        rgb_u8: np.ndarray,
        K: np.ndarray,
        T_c2w: np.ndarray,
        *,
        epoch: int | None = None,
        prune: bool = True,
    ) -> tuple[float, float]:
        """Unproject one frame into the voxel grid and return `(nearest_dist_norm, collision_risk)`."""
        if epoch is None:
            self._epoch += 1
        else:
            self._epoch = max(self._epoch, int(epoch))
        self._last_pose_map = np.asarray(T_c2w, dtype=np.float32)
        self._latest_query_xyz = None
        self._latest_query_rgb = None

        if self.d_ref is None:
            self.calibrate_from_prefix([depth], [conf])

        d_ref = self.d_ref
        d_min = 0.12 * d_ref
        d_max_vis = (max(self.frustum_max_dist_dref, 1.0) if self.enable_frustum_pruning else 8.0) * d_ref
        eff_col_conf = self._eff_collision_conf

        unproj = self._unproject_frame(
            depth,
            conf,
            rgb_u8,
            K,
            self._last_pose_map,
            conf_min=self.conf_threshold,
            d_min=d_min,
            d_max=d_max_vis,
        )
        if unproj is not None:
            pts_w, cols, cvals = unproj

            # Pre-aggregate points per voxel within this single frame so `view_hits` and
            # `solid_hits` increment by at most +1 per frame.
            keys = np.floor(pts_w / self.voxel_size).astype(np.int32)
            uniq_keys, inv, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
            n_u = len(uniq_keys)
            sum_x = np.bincount(inv, weights=pts_w[:, 0], minlength=n_u)
            sum_y = np.bincount(inv, weights=pts_w[:, 1], minlength=n_u)
            sum_z = np.bincount(inv, weights=pts_w[:, 2], minlength=n_u)
            sum_r = np.bincount(inv, weights=cols[:, 0], minlength=n_u)
            sum_g = np.bincount(inv, weights=cols[:, 1], minlength=n_u)
            sum_b = np.bincount(inv, weights=cols[:, 2], minlength=n_u)
            has_solid = (
                np.bincount(inv, weights=(cvals >= eff_col_conf).astype(np.float64), minlength=n_u) > 0
            )

            epoch_f = float(self._epoch)
            voxels = self._voxels
            min_h = float(self.min_hits)
            for idx_u, ka in enumerate(uniq_keys):
                key = (int(ka[0]), int(ka[1]), int(ka[2]))
                cnt = float(counts[idx_u])
                sx, sy, sz = float(sum_x[idx_u]), float(sum_y[idx_u]), float(sum_z[idx_u])
                sr, sg, sb = float(sum_r[idx_u]), float(sum_g[idx_u]), float(sum_b[idx_u])
                solid_inc = 1.0 if has_solid[idx_u] else 0.0
                acc = voxels.get(key)
                if acc is None:
                    acc = [1.0, cnt, sx, sy, sz, sr, sg, sb, epoch_f, solid_inc]
                    voxels[key] = acc
                else:
                    acc[0] += 1.0
                    acc[1] += cnt
                    acc[2] += sx
                    acc[3] += sy
                    acc[4] += sz
                    acc[5] += sr
                    acc[6] += sg
                    acc[7] += sb
                    acc[8] = epoch_f
                    if len(acc) > 9:
                        acc[9] += solid_inc
                    else:
                        acc.append(acc[0] - 1.0 + solid_inc)
                if acc[0] >= min_h:
                    self._visited_cells_2d.add((key[0], key[2]))

            if prune and self.enable_frustum_pruning:
                self._prune_ego_window(self._last_pose_map)
            if len(voxels) > self.max_voxels:
                self._evict_stale()
        elif prune and self.enable_frustum_pruning:
            self._prune_ego_window(self._last_pose_map)

        return self.evaluate_collision(depth, conf, K, self._last_pose_map)

    def query_only(
        self,
        depth: np.ndarray,
        conf: np.ndarray,
        K: np.ndarray,
        T_c2w: np.ndarray,
        rgb_u8: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Evaluate pose + collision for Tier-2 read-only frames & refresh current FOV preview."""
        self._last_pose_map = np.asarray(T_c2w, dtype=np.float32)
        if self.d_ref is None:
            self.calibrate_from_prefix([depth], [conf])
        if self.enable_frustum_pruning:
            self._prune_ego_window(self._last_pose_map)
        if rgb_u8 is not None:
            d_ref = self.d_ref or 1.0
            d_min = 0.12 * d_ref
            d_max_vis = (max(self.frustum_max_dist_dref, 1.0) if self.enable_frustum_pruning else 8.0) * d_ref
            unproj = self._unproject_frame(
                depth,
                conf,
                rgb_u8,
                K,
                self._last_pose_map,
                conf_min=self.conf_threshold,
                d_min=d_min,
                d_max=d_max_vis,
            )
            if unproj is not None:
                pts_w, cols, _ = unproj
                if len(pts_w) > self.max_stream_points:
                    pick = np.linspace(0, len(pts_w) - 1, self.max_stream_points, dtype=int)
                    pts_w = pts_w[pick]
                    cols = cols[pick]
                self._latest_query_xyz = pts_w.astype(np.float32)
                self._latest_query_rgb = cols.astype(np.float32)
            else:
                self._latest_query_xyz = None
                self._latest_query_rgb = None
        return self.evaluate_collision(depth, conf, K, self._last_pose_map)

    def evaluate_collision(
        self,
        depth: np.ndarray,
        conf: np.ndarray,
        K: np.ndarray,
        T_c2w: np.ndarray,
    ) -> tuple[float, float]:
        """Hybrid collision sensing: solid consensus voxels + 2-frame near-clip outpost + EMA."""
        d_ref = self.d_ref or 1.0
        d_min, d_max = 0.12 * d_ref, 8.0 * d_ref
        eff_col_conf = self._eff_collision_conf
        T = np.asarray(T_c2w, dtype=np.float32)
        R = T[:3, :3]
        t = T[:3, 3]

        # 1. Primary channel: active solid consensus voxels in world-vertical torso band
        d_front_voxel = float("inf")
        d_body_voxel = float("inf")
        min_h = float(self.min_hits)
        win_ttl = float(max(self.sliding_window_steps, self.active_voxel_window_steps))
        active = [
            acc
            for acc in self._voxels.values()
            if (acc[9] if len(acc) > 9 else acc[0]) >= min_h and (self._epoch - acc[8]) <= win_ttl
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
            & (cv >= eff_col_conf)
            & np.isfinite(dv)
            & (dv > 1e-4)
            & (dv < d_min)
        )
        if n_center > 0 and (int(np.sum(near_clip)) / n_center) >= self.near_clip_min_ratio:
            d_raw = 0.05
        else:
            d_raw = float("inf")
            valid_raw = (
                (cv >= eff_col_conf)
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

    @staticmethod
    def _stratified_select(
        centroids: np.ndarray,
        idxs: np.ndarray,
        cap: int,
        R: np.ndarray,
        t: np.ndarray,
        az_bins: int,
        el_bins: int,
    ) -> np.ndarray:
        """Select up to `cap` indices via water-filling over (azimuth x elevation) bins + depth spread."""
        if cap <= 0:
            return np.empty(0, dtype=int)
        if len(idxs) <= cap:
            return idxs

        P_c = (centroids[idxs] - t) @ R
        dist = np.linalg.norm(P_c, axis=1)
        az = np.arctan2(P_c[:, 0], P_c[:, 2])
        el = np.arctan2(P_c[:, 1], np.hypot(P_c[:, 0], P_c[:, 2]))

        az_b = np.clip(((az + math.pi) / (2.0 * math.pi) * az_bins).astype(int), 0, az_bins - 1)
        el_b = np.clip(((el + math.pi / 2.0) / math.pi * el_bins).astype(int), 0, el_bins - 1)
        bucket_ids = el_b * az_bins + az_b

        buckets: dict[int, list[int]] = {}
        for pos, b_id in enumerate(bucket_ids.tolist()):
            buckets.setdefault(b_id, []).append(pos)

        # Sort buckets by ascending size for exact O(B log B) water-filling allocation
        ordered = sorted(buckets.items(), key=lambda kv: (len(kv[1]), kv[0]))
        n_b = len(ordered)
        remaining = cap
        chosen_pos: list[np.ndarray] = []

        for i, (_, members_list) in enumerate(ordered):
            left = n_b - i
            fair = remaining // left
            rem_mod = remaining % left
            m_len = len(members_list)
            if m_len <= fair:
                quota = m_len
                remaining -= quota
                sub_ordered = np.asarray(members_list, dtype=int)
            else:
                # All remaining buckets have m_len >= fair + 1; distribute fair / fair+1 across tail
                for j in range(i, n_b):
                    _, tail_list = ordered[j]
                    q_j = fair + (1 if (j - i) < rem_mod else 0)
                    arr = np.asarray(tail_list, dtype=int)
                    arr = arr[np.argsort(dist[arr])]
                    pick = np.linspace(0, len(arr) - 1, q_j, dtype=int)
                    chosen_pos.append(arr[pick])
                break
            chosen_pos.append(sub_ordered)

        if not chosen_pos:
            return np.empty(0, dtype=int)
        return idxs[np.concatenate(chosen_pos).astype(int)]

    def snapshot(self) -> tuple[list[list[float]], list[list[int]], float, int]:
        """Return angular-stratified local FOV `(points_xyz, points_rgb, explored_ratio, consensus_count)`."""
        min_h = float(self.min_hits)
        consensus_keys = [k for k, acc in self._voxels.items() if acc[0] >= min_h]
        for k in consensus_keys:
            self._visited_cells_2d.add((k[0], k[2]))
        consensus_count = len(consensus_keys)
        explored_ratio = float(min(1.0, len(self._visited_cells_2d) / self.target_explored_cells))

        epoch_f = float(self._epoch)
        eligible = [
            acc
            for acc in self._voxels.values()
            if acc[0] >= min_h
            or (self.include_current_frame_in_snapshot and self._epoch > 0 and acc[8] == epoch_f)
        ]
        if not eligible and self._voxels:
            eligible = list(self._voxels.values())

        cand_xyz_parts: list[np.ndarray] = []
        cand_rgb_parts: list[np.ndarray] = []
        if eligible:
            cand_xyz_parts.append(
                np.array([[a[2] / a[1], a[3] / a[1], a[4] / a[1]] for a in eligible], dtype=np.float32)
            )
            cand_rgb_parts.append(
                np.array([[a[5] / a[1], a[6] / a[1], a[7] / a[1]] for a in eligible], dtype=np.float32)
            )
        if self._latest_query_xyz is not None and len(self._latest_query_xyz) > 0:
            cand_xyz_parts.append(self._latest_query_xyz)
            cand_rgb_parts.append(self._latest_query_rgb)

        if not cand_xyz_parts:
            return [], [], round(explored_ratio, 4), consensus_count

        cand_xyz = np.concatenate(cand_xyz_parts, axis=0)
        cand_rgb = np.concatenate(cand_rgb_parts, axis=0)

        if len(cand_xyz) > self.max_stream_points:
            d_ref = self.d_ref or 1.0
            R_cur = self._last_pose_map[:3, :3]
            t_cur = self._last_pose_map[:3, 3]
            dist_sq = np.sum((cand_xyz - t_cur) ** 2, axis=1)
            r_sq = (self.near_stream_radius_dref * d_ref) ** 2
            near_mask = dist_sq <= r_sq
            near_idxs = np.flatnonzero(near_mask)
            far_idxs = np.flatnonzero(~near_mask)

            if len(near_idxs) > 0 and len(far_idxs) > 0:
                near_target = min(len(near_idxs), max(0, int(self.max_stream_points * self.near_stream_fraction)))
                far_target = min(len(far_idxs), self.max_stream_points - near_target)
                if near_target + far_target < self.max_stream_points:
                    near_target = min(len(near_idxs), self.max_stream_points - far_target)
            elif len(near_idxs) > 0:
                near_target = min(len(near_idxs), self.max_stream_points)
                far_target = 0
            else:
                near_target = 0
                far_target = min(len(far_idxs), self.max_stream_points)

            chosen_near = self._stratified_select(
                cand_xyz,
                near_idxs,
                near_target,
                R_cur,
                t_cur,
                self.snapshot_az_bins,
                self.snapshot_el_bins,
            )
            chosen_far = self._stratified_select(
                cand_xyz,
                far_idxs,
                far_target,
                R_cur,
                t_cur,
                self.snapshot_az_bins,
                self.snapshot_el_bins,
            )
            final_idxs = np.concatenate([chosen_near, chosen_far]).astype(int)
            sel_xyz = cand_xyz[final_idxs]
            sel_rgb = cand_rgb[final_idxs]
        else:
            sel_xyz = cand_xyz
            sel_rgb = cand_rgb

        d_scale = self.get_output_scale()
        xyz = np.round(sel_xyz * d_scale, 3).tolist()
        rgb = np.clip(np.rint(sel_rgb), 0, 255).astype(int).tolist()
        return xyz, rgb, round(explored_ratio, 4), consensus_count


class StreamingRecon3D:
    """Non-blocking sidecar 3D reconstruction worker fed by `WorldEngine` keyframes."""

    def __init__(self, config: ReconConfig) -> None:
        self.cfg = config
        self._vmap = TemporalVoxelMap(
            conf_threshold=config.conf_threshold,
            collision_conf_threshold=config.collision_conf_threshold,
            min_hits=config.min_voxel_hits,
            pixel_stride=config.pixel_stride,
            max_voxels=config.max_voxels,
            max_stream_points=config.max_stream_points,
            target_explored_cells=config.target_explored_cells,
            d_ref_min_valid_ratio=config.d_ref_min_valid_ratio,
            d_ref_fallback_quantile=config.d_ref_fallback_quantile,
            voxel_size_ratio=config.voxel_size_ratio,
            sliding_window_steps=config.sliding_window_steps,
            active_voxel_window_steps=config.active_voxel_window_steps,
            enable_frustum_pruning=config.enable_frustum_pruning,
            frustum_half_hfov_deg=config.frustum_half_hfov_deg,
            frustum_half_vfov_deg=config.frustum_half_vfov_deg,
            frustum_max_dist_dref=config.frustum_max_dist_dref,
            body_keep_radius_dref=config.body_keep_radius_dref,
            include_current_frame_in_snapshot=config.include_current_frame_in_snapshot,
            snapshot_az_bins=config.snapshot_az_bins,
            snapshot_el_bins=config.snapshot_el_bins,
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
        self._prefix_complete = False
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
        self._prefix_complete = False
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
        if self._prefix_complete:
            # Steady state: drop all stale queued frames so Map2 always reconstructs the latest view.
            while True:
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        elif self._queue.full():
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
        self._prefix_complete = False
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
        if self._frames_in_rollout >= 2:
            self._prefix_complete = True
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
        shared_epoch = (self._vmap._epoch + 1) if n_out > 1 else None
        for j in range(n_out):
            last_T = pred["poses_c2w"][j]
            K = pred["intrinsics"][j]
            d = pred["depth"][j, :, :, 0]
            c = pred["depth_conf"][j]
            if is_persistent:
                nearest_norm, risk = self._vmap.integrate(
                    d,
                    c,
                    batch_rgbs[j],
                    K,
                    last_T,
                    epoch=shared_epoch,
                    prune=(j == n_out - 1),
                )
            else:
                self.query_only_frames += 1
                nearest_norm, risk = self._vmap.query_only(d, c, K, last_T, rgb_u8=batch_rgbs[j])
        self._prefix_complete = True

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
