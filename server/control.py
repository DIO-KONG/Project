"""Dual-mode SE(3) camera controller for LingBot-World 2.0 (1.3B) streaming inference.

Coordinate-Frame & Mathematical Conventions
-------------------------------------------
1. World & Camera Frame (OpenCV convention, matching LingBot-World 2.0 training):
   - +X: right, +Y: down, +Z: forward (optical axis).
   - A camera-to-world rigid transform is:
         T_c2w = [[R, t], [0, 1]] in SE(3),   R in SO(3), t in R^3.
   - Note for WebGL / Three.js clients (+X right, +Y up, -Z forward):
     Convert with the basis-change matrix B = diag(1, -1, -1, 1):
         T_cv = B @ T_gl @ B^{-1}  (since B^{-1} = B).

2. Framewise Relative Poses Expected by LingBot-World 2.0 (`pose_provider`):
   - For chunk c with n_latents latent slots (default 4, 1 latent = 4 RGB frames = 0.25 s at 16 FPS),
     the pipeline expects framewise relative transforms:
         T_rel[i] = (T_c2w[i - 1])^{-1} @ T_c2w[i]  in SE(3),  shape = (n_latents, 4, 4), float32.
   - On the very first latent of a fresh rollout (chunk_id == 0, slot 0), the anchor frame MUST
     receive the identity transform T_rel[0] = I_4.

3. Drift Mitigation & Bounded Step Magnitude:
   - Angular velocity is clamped to <= 45 deg/s (11.25 deg per 0.25 s latent) to stay inside the
     model's training distribution and avoid catastrophic spatial drift on fast turns.
   - Translation step norm per latent is bounded to <= 1.0 (walk = 0.5, sprint = 1.0) without
     per-chunk max normalization, preserving speed distinction between walking and sprinting.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any

import numpy as np

FPS = 16.0
TEMPORAL_STRIDE = 4
SLOT_SECONDS = TEMPORAL_STRIDE / FPS  # 0.25 s per latent
MAX_ROT_DEG_PER_S = 45.0
WALK_SPEED = 0.5
SPRINT_SPEED = 1.0

# Map both short protocol key names ("W", "SHIFT", "LEFT") and browser KeyboardEvent.code
# ("KeyW", "ShiftLeft", "ArrowLeft") into canonical action axes.
KEY_ALIASES: dict[str, str] = {
    "W": "KeyW",
    "KEYW": "KeyW",
    "S": "KeyS",
    "KEYS": "KeyS",
    "A": "KeyA",
    "KEYA": "KeyA",
    "D": "KeyD",
    "KEYD": "KeyD",
    "Q": "KeyQ",
    "KEYQ": "KeyQ",
    "E": "KeyE",
    "KEYE": "KeyE",
    "I": "ArrowUp",
    "KEYI": "ArrowUp",
    "UP": "ArrowUp",
    "ARROWUP": "ArrowUp",
    "K": "ArrowDown",
    "KEYK": "ArrowDown",
    "DOWN": "ArrowDown",
    "ARROWDOWN": "ArrowDown",
    "J": "ArrowLeft",
    "KEYJ": "ArrowLeft",
    "LEFT": "ArrowLeft",
    "ARROWLEFT": "ArrowLeft",
    "L": "ArrowRight",
    "KEYL": "ArrowRight",
    "RIGHT": "ArrowRight",
    "ARROWRIGHT": "ArrowRight",
    "SHIFT": "ShiftLeft",
    "SHIFTLEFT": "ShiftLeft",
    "SHIFTRIGHT": "ShiftRight",
}

KEY_AXES: dict[str, tuple[str, float]] = {
    "KeyW": ("forward", 1.0),
    "KeyS": ("forward", -1.0),
    "KeyD": ("strafe", 1.0),
    "KeyA": ("strafe", -1.0),
    "KeyE": ("vertical", 1.0),
    "KeyQ": ("vertical", -1.0),
    "ArrowUp": ("pitch", 1.0),
    "ArrowDown": ("pitch", -1.0),
    "ArrowRight": ("yaw", 1.0),
    "ArrowLeft": ("yaw", -1.0),
}


class ControlRolloutReset(Exception):
    """Raised by StreamingControl.sample_relative_poses to trigger a hot rollout reset."""


def normalize_key_name(key: str) -> str:
    """Normalize short or browser key names into canonical KeyboardEvent.code values."""
    cleaned = str(key).strip()
    return KEY_ALIASES.get(cleaned.upper(), cleaned)


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def project_to_so3(R: np.ndarray) -> np.ndarray:
    """Project an arbitrary 3x3 matrix onto SO(3) via SVD to eliminate numerical drift."""
    U, _, Vt = np.linalg.svd(R.astype(np.float64))
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0.0:
        U[:, -1] *= -1.0
        R_proj = U @ Vt
    return R_proj


def sanitize_se3(T: np.ndarray) -> np.ndarray:
    """Ensure a 4x4 matrix is a valid finite SE(3) rigid transform."""
    out = np.eye(4, dtype=np.float64)
    arr = np.asarray(T, dtype=np.float64)
    if arr.shape != (4, 4):
        raise ValueError(f"Expected 4x4 SE(3) matrix, got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError("SE(3) matrix contains non-finite values")
    out[:3, :3] = project_to_so3(arr[:3, :3])
    out[:3, 3] = arr[:3, 3]
    return out


def _clamp_rotation_so3(R: np.ndarray, max_rad: float) -> np.ndarray:
    """Clamp an SO(3) rotation matrix angle around its axis to <= `max_rad`."""
    R_clean = project_to_so3(R)
    cos_theta = float(np.clip((np.trace(R_clean) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta <= max_rad or theta < 1e-7:
        return R_clean
    sin_theta = math.sin(theta)
    if abs(sin_theta) >= 1e-5:
        w = np.array(
            [
                R_clean[2, 1] - R_clean[1, 2],
                R_clean[0, 2] - R_clean[2, 0],
                R_clean[1, 0] - R_clean[0, 1],
            ],
            dtype=np.float64,
        ) / (2.0 * sin_theta)
    else:
        diag = np.maximum(0.0, (np.diag(R_clean) + 1.0) * 0.5)
        k = int(np.argmax(diag))
        col = R_clean[:, k].copy()
        col[k] += 1.0
        w = col
    w /= max(1e-12, float(np.linalg.norm(w)))
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + math.sin(max_rad) * K + (1.0 - math.cos(max_rad)) * (K @ K)


def _clamp_vec3(v: np.ndarray, max_norm: float = 1.0) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > max_norm and n > 1e-12:
        return v * (max_norm / n)
    return v


@dataclass
class PendingRolloutSwitch:
    """Deferred rollout transition applied cleanly at the next chunk boundary."""

    prompt: str | None = None
    image_bytes: bytes | None = None
    preserve_last_frame: bool = False
    reason: str = "reset"


@dataclass
class StreamingControl:
    """Thread-safe dual-mode camera controller (`camera_actions` + explicit `se3_pose`)."""

    fps: float = FPS
    max_rot_deg_per_s: float = MAX_ROT_DEG_PER_S
    max_translation_step: float = 1.0
    slots: int = 4
    reset_exc_cls: type[Exception] = ControlRolloutReset

    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)
    _held_keys: set[str] = field(default_factory=set, init=False)
    _per_slot_keys: list[set[str]] | None = field(default=None, init=False)
    _mouse_yaw_deg: float = field(default=0.0, init=False)
    _mouse_pitch_deg: float = field(default=0.0, init=False)
    _pending_se3_c2w: list[np.ndarray] | None = field(default=None, init=False)
    _current_c2w: np.ndarray = field(default_factory=lambda: np.eye(4, dtype=np.float64), init=False)
    _pending_switch: PendingRolloutSwitch | None = field(default=None, init=False)
    _last_event_id: int = field(default=0, init=False)
    _intrinsics: tuple[float, float, float, float] = field(default=(0.85, 1.47, 0.5, 0.5), init=False)
    _intro_remaining: int = field(default=0, init=False)
    _intro_delta_xyz: np.ndarray = field(
        default_factory=lambda: np.array([0.35, 0.0, 0.15], dtype=np.float64), init=False
    )
    _chunk_pose_meta: dict[int, tuple[list[list[list[float]]], int]] = field(
        default_factory=dict, init=False, repr=False
    )

    def arm_intro_sweep(
        self,
        n_latents: int = 4,
        delta_xyz: tuple[float, float, float] = (0.35, 0.0, 0.15),
    ) -> None:
        """Arm deterministic calibration translation slots executed after anchor slot 0."""
        with self._lock:
            self._intro_remaining = max(0, int(n_latents))
            self._intro_delta_xyz = np.asarray(delta_xyz, dtype=np.float64)

    @property
    def intro_sweep_remaining(self) -> int:
        with self._lock:
            return self._intro_remaining

    def update_actions(self, actions: list[str], event_id: int | None = None) -> None:
        """Set currently held movement/look keys (state mode)."""
        norm = {normalize_key_name(k) for k in actions}
        with self._lock:
            self._held_keys = norm
            self._per_slot_keys = None
            self._pending_se3_c2w = None
            if event_id is not None:
                self._last_event_id = int(event_id)

    def update_per_slot_actions(self, per_slot_actions: list[list[str]], event_id: int | None = None) -> None:
        """Set per-latent action lists (from `composite_input.camera_actions`)."""
        parsed = [{normalize_key_name(k) for k in slot} for slot in per_slot_actions if isinstance(slot, list)]
        if not parsed:
            return
        with self._lock:
            self._per_slot_keys = parsed
            self._held_keys = set(parsed[-1])
            self._pending_se3_c2w = None
            if event_id is not None:
                self._last_event_id = int(event_id)

    def add_mouse_delta(self, dx_px: float, dy_px: float, deg_per_px: float = 0.04) -> None:
        """Accumulate mouse look deltas (degrees) to be consumed by the next chunk."""
        with self._lock:
            self._mouse_yaw_deg += float(dx_px) * deg_per_px
            self._mouse_pitch_deg -= float(dy_px) * deg_per_px

    def update_se3_poses(
        self,
        poses_c2w: list[Any],
        intrinsics: list[float] | None = None,
        event_id: int | None = None,
    ) -> None:
        """Queue explicit camera-to-world SE(3) poses `[N, 4, 4]` for the next chunk."""
        sanitized = [sanitize_se3(np.asarray(p, dtype=np.float64)) for p in poses_c2w]
        if not sanitized:
            return
        with self._lock:
            self._pending_se3_c2w = sanitized
            if intrinsics and len(intrinsics) == 4:
                self._intrinsics = tuple(float(x) for x in intrinsics)  # type: ignore[assignment]
            if event_id is not None:
                self._last_event_id = int(event_id)

    def request_rollout_switch(
        self,
        *,
        prompt: str | None = None,
        image_bytes: bytes | None = None,
        preserve_last_frame: bool = False,
        reason: str = "reset",
    ) -> None:
        """Request a clean rollout restart (new level, reset, or dynamic prompt continuation)."""
        with self._lock:
            self._pending_switch = PendingRolloutSwitch(
                prompt=prompt,
                image_bytes=image_bytes,
                preserve_last_frame=preserve_last_frame,
                reason=reason,
            )

    def consume_rollout_switch(self) -> PendingRolloutSwitch | None:
        """Pop the pending rollout switch descriptor (called by WorldEngine between rollouts)."""
        with self._lock:
            sw = self._pending_switch
            self._pending_switch = None
            return sw

    def has_pending_switch(self) -> bool:
        with self._lock:
            return self._pending_switch is not None

    def reset_pose(self, initial_c2w: np.ndarray | None = None) -> None:
        """Reset integrated camera pose (called at the start of a fresh level rollout)."""
        with self._lock:
            self._current_c2w = (
                np.eye(4, dtype=np.float64) if initial_c2w is None else sanitize_se3(initial_c2w)
            )
            self._pending_se3_c2w = None
            self._mouse_yaw_deg = 0.0
            self._mouse_pitch_deg = 0.0
            self._intro_remaining = 0
            self._chunk_pose_meta.clear()

    def get_current_pose_c2w(self) -> list[list[float]]:
        """Return the latest camera-to-world SE(3) matrix as a nested float list."""
        with self._lock:
            return self._current_c2w.astype(np.float32).tolist()

    def get_chunk_pose_meta(self, chunk_id: int) -> tuple[list[list[list[float]]] | None, int]:
        """Return `(per_latent_poses_c2w, ack_event_id)` captured when `chunk_id` was sampled."""
        with self._lock:
            return self._chunk_pose_meta.get(chunk_id, (None, self._last_event_id))

    def _delta_from_keys(self, keys: set[str], extra_yaw_deg: float, extra_pitch_deg: float) -> np.ndarray:
        axes = {"forward": 0.0, "strafe": 0.0, "vertical": 0.0, "pitch": 0.0, "yaw": 0.0}
        for k in keys:
            if k in KEY_AXES:
                axis, sign = KEY_AXES[k]
                axes[axis] += sign
        sprinting = "ShiftLeft" in keys or "ShiftRight" in keys
        speed = SPRINT_SPEED if sprinting else WALK_SPEED

        # OpenCV camera frame: +X right (strafe), +Y down (-vertical), +Z forward
        trans_raw = np.array([axes["strafe"], -axes["vertical"], axes["forward"]], dtype=np.float64)
        trans = _clamp_vec3(trans_raw, 1.0) * speed

        max_step_deg = self.max_rot_deg_per_s * (TEMPORAL_STRIDE / self.fps)
        yaw_deg = float(np.clip(axes["yaw"] * max_step_deg + extra_yaw_deg, -max_step_deg, max_step_deg))
        pitch_deg = float(np.clip(axes["pitch"] * max_step_deg + extra_pitch_deg, -max_step_deg, max_step_deg))

        delta = np.eye(4, dtype=np.float64)
        delta[:3, :3] = _rot_y(math.radians(yaw_deg)) @ _rot_x(math.radians(-pitch_deg))
        delta[:3, 3] = _clamp_vec3(trans, self.max_translation_step)
        return delta

    def sample_relative_poses(self, chunk_id: int, n_latents: int) -> np.ndarray:
        """Compute `[n_latents, 4, 4]` float32 framewise relative OpenCV poses for chunk `chunk_id`.

        Matches `LingBotWorldPipeline.pose_provider(chunk_id, n_latents)` exactly.
        """
        with self._lock:
            if self._pending_switch is not None and chunk_id > 0:
                raise self.reset_exc_cls(self._pending_switch.reason)

            ack_eid = self._last_event_id
            se3_targets = self._pending_se3_c2w
            self._pending_se3_c2w = None
            per_slot = self._per_slot_keys
            self._per_slot_keys = None
            held = set(self._held_keys)
            yaw_rem = self._mouse_yaw_deg
            pitch_rem = self._mouse_pitch_deg
            self._mouse_yaw_deg = 0.0
            self._mouse_pitch_deg = 0.0

            framewise = np.empty((n_latents, 4, 4), dtype=np.float64)
            latent_c2ws: list[list[list[float]]] = []
            start_idx = 0
            if chunk_id == 0:
                framewise[0] = np.eye(4, dtype=np.float64)
                latent_c2ws.append(self._current_c2w.astype(np.float32).tolist())
                start_idx = 1

            intro_slots_here = min(self._intro_remaining, max(0, n_latents - start_idx))
            if intro_slots_here > 0:
                # Discard any player mouse look accumulated during deterministic calibration
                # so post-intro handoff has zero sudden camera snap.
                yaw_rem = 0.0
                pitch_rem = 0.0
                step_vec = _clamp_vec3(self._intro_delta_xyz, self.max_translation_step)
                for i in range(start_idx, start_idx + intro_slots_here):
                    delta = np.eye(4, dtype=np.float64)
                    delta[:3, 3] = step_vec
                    self._current_c2w = sanitize_se3(self._current_c2w @ delta)
                    framewise[i] = delta
                    latent_c2ws.append(self._current_c2w.astype(np.float32).tolist())
                    self._intro_remaining -= 1
                player_start = start_idx + intro_slots_here
            else:
                player_start = start_idx

            if player_start < n_latents:
                if se3_targets is not None:
                    # Resample client-supplied c2w poses to n_latents and compute relative transforms:
                    #   T_rel[i] = (T_prev)^{-1} @ T_target[i]
                    max_step_rad = math.radians(self.max_rot_deg_per_s * (TEMPORAL_STRIDE / self.fps))
                    for i in range(player_start, n_latents):
                        src_idx = min(len(se3_targets) - 1, int(i * len(se3_targets) / max(1, n_latents)))
                        target = se3_targets[src_idx]
                        rel = np.linalg.inv(self._current_c2w) @ target
                        rel[:3, :3] = _clamp_rotation_so3(rel[:3, :3], max_step_rad)
                        rel[:3, 3] = _clamp_vec3(rel[:3, 3], self.max_translation_step)
                        self._current_c2w = sanitize_se3(self._current_c2w @ rel)
                        framewise[i] = rel
                        latent_c2ws.append(self._current_c2w.astype(np.float32).tolist())
                else:
                    active_slots = max(1, n_latents - player_start)
                    yaw_per_slot = yaw_rem / active_slots
                    pitch_per_slot = pitch_rem / active_slots
                    for i in range(player_start, n_latents):
                        slot_keys = (
                            per_slot[min(len(per_slot) - 1, i)] if per_slot is not None else held
                        )
                        delta = self._delta_from_keys(slot_keys, yaw_per_slot, pitch_per_slot)
                        self._current_c2w = sanitize_se3(self._current_c2w @ delta)
                        framewise[i] = delta
                        latent_c2ws.append(self._current_c2w.astype(np.float32).tolist())

            self._chunk_pose_meta.pop(chunk_id, None)
            self._chunk_pose_meta[chunk_id] = (latent_c2ws, ack_eid)
            while len(self._chunk_pose_meta) > 16:
                self._chunk_pose_meta.pop(next(iter(self._chunk_pose_meta)), None)

            return np.ascontiguousarray(framewise, dtype=np.float32)

    def make_pose_provider(self):
        """Return a callable compatible with `LingBotWorldPipeline.pose_provider`."""
        return self.sample_relative_poses
