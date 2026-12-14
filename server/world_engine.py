"""Persistent real-time world-model inference engine wrapping `lingbot-world-v2-realtime`.

Key architectural guarantees (informed by Phase 0 Colab G4 benchmarks):
1. Single long-lived compiled pipeline: `build_pipe()` + initial warm-up runs ONCE per server
   process (avoiding the ~80 s warm-up or ~250 s cold compile on every client reconnect/reset).
2. Hot rollout switching (< 2 s): Client `init`, `reset`, or dynamic `composite_input(prompt=...)`
   raises `RolloutReset` at the next chunk boundary, swaps `first_frame` (or anchors on the last
   generated RGB frame for seamless mid-session prompt transitions!) and resumes immediately.
3. Non-blocking frame delivery: Follows `LiveSource`'s pinned-buffer + CUDA-event + host-thread
   pattern, encoding WebP/JPEG asynchronously in a small thread pool so I/O never stalls the GPU.
4. Dry backend (`backend="dry"`): Runs the full multi-threaded chunk/sink/encoder pipeline on CPU
   with synthetic frames for local CI & development without requiring a GPU or weights.
"""
from __future__ import annotations

import io
import logging
import math
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .control import ControlRolloutReset, StreamingControl

log = logging.getLogger("server.world_engine")


@dataclass
class EncodedFramePacket:
    """Ready-to-send frame payload emitted by WorldEngine."""

    chunk_id: int
    frame_idx_in_chunk: int
    frame_id: int
    fmt: str
    image_bytes: bytes
    pose_c2w: list[list[float]]
    chunk_gen_ms: float
    encode_ms: float
    server_ts_ms: int
    vram_used_gb: float
    ack_event_id: int = 0
    rgb_preview: np.ndarray | None = None  # optional hook for 3D recon / VLM sidecars


@dataclass
class EngineConfig:
    backend: str = "lingbot"  # "lingbot" (Colab G4 GPU) or "dry" (CPU test stand-in)
    lingbot_repo: str = "/content/lingbot-world-v2-realtime"
    ckpt_dir: str = ""
    assets_dir: str = ""
    action_path: str = ""
    default_image: str = ""
    default_prompt: str = (
        "Ancient floating stone ruins above glowing clouds, crisp directional lighting."
    )
    preset: str = "fast"
    chunk_size: int = 4
    frame_num: int = 1201  # 75 s uninterrupted rollout per level (halves zero-padding tensor size vs 2401)
    seed: int = 42
    shift: float = 5.0
    max_area: int = 480 * 832
    width: int = 832
    height: int = 464
    fps: int = 16
    output_format: str = "webp"
    output_quality: int = 88
    dry_chunk_seconds: float = 0.25
    enable_intro_sweep: bool = True
    intro_sweep_latents: int = 4
    intro_sweep_delta_xyz: tuple[float, float, float] = (0.35, 0.0, 0.15)
    prefix_sample_indices: tuple[int, ...] = (0, 2, 4, 6, 8, 10, 12, 14)
    use_raw_first_frame: bool = False
    pause_when_idle: bool = False


def _query_vram_gb() -> tuple[float, float]:
    """Return `(allocated_gb, peak_allocated_gb)` on CUDA device 0, or `(0.0, 0.0)` on CPU."""
    try:
        import torch

        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated(0) / (1024**3)
            peak = torch.cuda.max_memory_allocated(0) / (1024**3)
            return round(alloc, 2), round(peak, 2)
    except Exception:
        pass
    return 0.0, 0.0


def compute_lingbot_output_size(
    img_w: int,
    img_h: int,
    max_area: int = 480 * 832,
    vae_stride: int = 8,
    patch: int = 2,
) -> tuple[int, int]:
    """Mirror upstream `lingbot.play.live.output_size` latent alignment logic."""
    ar = img_h / img_w
    lat_h = round(math.sqrt(max_area * ar) // vae_stride // patch * patch)
    lat_w = round(math.sqrt(max_area / ar) // vae_stride // patch * patch)
    return lat_w * vae_stride, lat_h * vae_stride


def validate_first_frame_16_9(
    img_w: int,
    img_h: int,
    *,
    max_area: int = 480 * 832,
    expected_size: tuple[int, int] = (832, 464),
) -> None:
    """Enforce 16:9 first_frame aspect ratio so LingBot latent shape stays locked at 832x464."""
    if img_w <= 0 or img_h <= 0:
        raise ValueError(f"Invalid first_frame dimensions: {img_w}x{img_h}")
    out_w, out_h = compute_lingbot_output_size(img_w, img_h, max_area=max_area)
    ratio = img_w / img_h
    if (out_w, out_h) != expected_size or abs(ratio - (16.0 / 9.0)) > 0.03:
        raise ValueError(
            f"first_frame must have a 16:9 aspect ratio resolving to "
            f"{expected_size[0]}x{expected_size[1]}, got {img_w}x{img_h} "
            f"(ratio={ratio:.4f}, would resolve to {out_w}x{out_h})"
        )


def validate_first_frame_bytes(
    image_bytes: bytes,
    *,
    max_area: int = 480 * 832,
    expected_size: tuple[int, int] = (832, 464),
) -> tuple[int, int]:
    """Decode image header from bytes and verify strict 16:9 / 832x464 compatibility."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            w, h = img.size
    except Exception as exc:
        raise ValueError(f"Invalid first_frame image bytes: {exc}") from exc
    validate_first_frame_16_9(w, h, max_area=max_area, expected_size=expected_size)
    return w, h


def install_causal_zero_tail_vae_fastpath(
    pipe: Any,
    *,
    prefix_iters: int = 20,
    mean_tol: float = 1e-3,
    max_tol: float = 5e-2,
    cat_fn: Any = None,
) -> bool:
    """Wrap `pipe.vae.encode` with an exact causal fixed-point fast-path for I2V zero-padded tails.

    Upstream `lingbot_world.py` builds `[img, zeros(F - 1)]` (shape `[3, F, H, W]`) and runs
    `Wan2_1_VAE.encode` chunk-by-chunk (`1 + (F - 1) // 4` iterations). Because `Encoder3d` is
    strictly causal (`CACHE_T = 2`), once the zero-padded temporal tail reaches steady state
    (~20 iterations, where `mean_diff ~ 2e-4` and `max_diff` hits the `bf16` 1-ULP floor
    `~3.1e-2`), subsequent latent slices are identical. We encode only `1 + 4 * prefix_iters`
    frames (`81`), verify convergence (`mean_diff <= mean_tol` and `max_diff <= max_tol`), and
    tile the tail latent; otherwise we transparently fall back to full `orig_encode`.
    """
    vae = getattr(pipe, "vae", None)
    orig_encode = getattr(vae, "encode", None) if vae is not None else None
    if vae is None or not callable(orig_encode) or getattr(vae, "_causal_zero_tail_wrapped", False):
        return False

    prefix_t = 1 + 4 * int(prefix_iters)

    def _fast_encode(videos: list[Any]) -> list[Any]:
        concat = cat_fn
        if concat is None:
            import torch

            concat = torch.cat
        results: list[Any] = []
        for u in videos:
            shape = getattr(u, "shape", ())
            if (
                getattr(u, "ndim", 0) == 4
                and len(shape) == 4
                and shape[1] > prefix_t
                and (shape[1] - 1) % 4 == 0
                and not bool(u[:, 1:].any().item())
            ):
                t0 = time.perf_counter()
                mu_prefix = orig_encode([u[:, :prefix_t]])[0]
                delta = mu_prefix[:, -1] - mu_prefix[:, -2]
                abs_delta = delta.abs() if hasattr(delta, "abs") else np.abs(delta)
                mean_diff = float(abs_delta.mean().item())
                max_diff = float(abs_delta.max().item())
                if mean_diff <= mean_tol and max_diff <= max_tol and mu_prefix.shape[1] >= 2:
                    total_iters = 1 + (shape[1] - 1) // 4
                    rem = total_iters - mu_prefix.shape[1]
                    last_slice = mu_prefix[:, -1:]
                    if hasattr(last_slice, "expand"):
                        tail = last_slice.expand(-1, rem, -1, -1)
                    else:
                        tail = np.broadcast_to(last_slice, (mu_prefix.shape[0], rem, *mu_prefix.shape[2:]))
                    out = concat([mu_prefix, tail], dim=1)
                    if hasattr(out, "contiguous"):
                        out = out.contiguous()
                    log.info(
                        "Causal zero-tail VAE fast-path: T=%d -> prefix=%d (%d iters) in %.1f ms (mean_diff=%.2e, max_diff=%.2e)",
                        shape[1],
                        prefix_t,
                        mu_prefix.shape[1],
                        (time.perf_counter() - t0) * 1000.0,
                        mean_diff,
                        max_diff,
                    )
                    results.append(out)
                    continue
                log.warning(
                    "Causal zero-tail VAE fast-path fell back to full encode (mean_diff=%.3e, max_diff=%.3e)",
                    mean_diff,
                    max_diff,
                )
            results.append(orig_encode([u])[0])
        return results

    vae.encode = _fast_encode
    vae._causal_zero_tail_wrapped = True
    return True


def _make_default_pil_image(width: int, height: int) -> Image.Image:
    """Create a deterministic gradient fallback seed image if no file is provided."""
    y = np.linspace(25, 95, height, dtype=np.uint8)[:, None]
    x = np.linspace(30, 140, width, dtype=np.uint8)[None, :]
    r = np.broadcast_to(y, (height, width))
    g = np.broadcast_to((x // 2 + y // 2).astype(np.uint8), (height, width))
    b = np.broadcast_to(x, (height, width))
    rgb = np.stack([r, g, b], axis=-1)
    return Image.fromarray(rgb, mode="RGB")


def _encode_rgb(rgb: np.ndarray, fmt: str, quality: int) -> tuple[bytes, float]:
    t0 = time.perf_counter()
    img = Image.fromarray(rgb, mode="RGB")
    buf = io.BytesIO()
    if fmt.lower() == "webp":
        # method=0 cuts libwebp CPU encode time from ~28 ms -> ~5 ms at 832x464
        img.save(buf, format="WEBP", quality=quality, method=0)
    else:
        img.save(buf, format="JPEG", quality=quality, subsampling="4:2:0")
    return buf.getvalue(), (time.perf_counter() - t0) * 1000.0


class _DryPipeline:
    """Lightweight CPU stand-in matching LingBotWorldPipeline's generate/frame_sink/pose_provider API."""

    def __init__(self, width: int = 832, height: int = 464, chunk_seconds: float = 0.25):
        self.width = width
        self.height = height
        self.chunk_seconds = chunk_seconds
        self.frame_sink = None
        self.pose_provider = None
        self.chunk_gate = None

    def generate(self, prompt: str, img: Image.Image, action_path: str, chunk_size: int = 4, frame_num: int = 361, **_kw):
        n_chunks = max(2, ((frame_num - 1) // 4 + 1) // chunk_size)
        base = np.asarray(img.resize((self.width, self.height)), dtype=np.float32) / 127.5 - 1.0
        for c in range(n_chunks):
            if self.chunk_gate is not None:
                self.chunk_gate(c)
            t0 = time.monotonic()
            rel = None
            if self.pose_provider is not None:
                rel = self.pose_provider(c, chunk_size)
            time.sleep(self.chunk_seconds)
            n = 4 * (chunk_size - 1) + 1 if c == 0 else chunk_size * 4
            # Shift pattern gently based on chunk & pose translation so frames visibly respond to input
            shift_x = int((c * 7) + (rel[-1, 0, 3] * 25 if rel is not None else 0))
            rolled = np.roll(base, shift_x, axis=1)
            frames = np.repeat(rolled.transpose(2, 0, 1)[:, None, :, :], n, axis=1)  # [3, F, H, W]
            if self.frame_sink is not None:
                off = 0
                for li in range(chunk_size):
                    k = 1 if (c == 0 and li == 0) else 4
                    self.frame_sink(c, frames[:, off : off + k], None, t0, off)
                    off += k
        return None


class WorldEngine:
    """Long-lived world-model inference worker with hot session/level/prompt switching."""

    def __init__(self, config: EngineConfig) -> None:
        self.cfg = config
        self.control = StreamingControl(fps=float(config.fps), slots=config.chunk_size)
        self.frames_per_chunk = 4 * config.chunk_size
        self.width = config.width
        self.height = config.height

        self._pipe: Any = None
        self._torch: Any = None
        self._reset_exc_cls: type[Exception] = ControlRolloutReset
        self._output_format = config.output_format
        self._output_quality = config.output_quality

        self._active_prompt = config.default_prompt
        self._base_prompt = config.default_prompt
        self._active_img = self._load_initial_image()
        self._base_img = self._active_img.copy()
        self._last_rgb: np.ndarray | None = None
        self._state_lock = threading.Lock()
        self._prefix_indices_set = frozenset(config.prefix_sample_indices)
        self._prefix_max_idx = max(config.prefix_sample_indices) if config.prefix_sample_indices else -1
        self._rollout_first_frame_rgb: np.ndarray = np.asarray(
            self._active_img.resize((self.width, self.height), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )

        self._pending_gpu: queue.Queue = queue.Queue()
        self._encoder_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="webp-enc")
        self._frame_callbacks: list[Callable[[EncodedFramePacket], None]] = []
        self._chunk_3d_callbacks: list[Callable[[int, int, int, np.ndarray, list[list[float]]], None]] = []
        self._reset_callbacks: list[Callable[[bool], None]] = []

        self._closed = threading.Event()
        self._warm_ready = threading.Event()
        self._client_active = threading.Event()
        self._running = False
        self._gen_thread: threading.Thread | None = None
        self._host_thread: threading.Thread | None = None

        self._chunk_base = 0
        self._rollout_chunks = 0
        self._rollouts = 0
        # Generation IDs prevent in-flight chunks from a previous rollout leaking after init/reset
        self._expected_gen_id = 0
        self._active_gen_id = 0
        self._last_chunk_t0: float | None = None
        self._last_chunk_gen_id: int | None = None
        self._last_chunk_gen_ms: float = 0.0
        self.error: BaseException | None = None
        self.total_frames_emitted = 0
        self.peak_vram_gb = 0.0

    def _load_initial_image(self) -> Image.Image:
        if self.cfg.default_image and os.path.isfile(self.cfg.default_image):
            img = Image.open(self.cfg.default_image)
            validate_first_frame_16_9(img.width, img.height, max_area=self.cfg.max_area)
            return img.convert("RGB")
        example_img = Path(self.cfg.lingbot_repo) / "examples/03/image.jpg"
        if example_img.is_file():
            return Image.open(example_img).convert("RGB")
        return _make_default_pil_image(self.cfg.width, self.cfg.height)

    def register_frame_callback(self, cb: Callable[[EncodedFramePacket], None]) -> None:
        self._frame_callbacks.append(cb)

    def register_3d_callback(
        self, cb: Callable[[int, int, int, np.ndarray, list[list[float]]], None]
    ) -> None:
        """Hook for Phase 3 streaming 3D reconstruction (`LingBot-Map 2.0`).

        Signature: `cb(global_chunk_id, rollout_chunk_id, frame_idx_in_chunk, rgb_hwc_u8, pose_c2w)`.
        """
        self._chunk_3d_callbacks.append(cb)

    def register_reset_callback(self, cb: Callable[[bool], None]) -> None:
        """Hook invoked when the world rollout resets (`hard=True` on init/reset, `False` on prompt shift)."""
        self._reset_callbacks.append(cb)

    @property
    def is_warm(self) -> bool:
        return self._warm_ready.is_set()

    def set_client_active(self, active: bool) -> None:
        """Mark whether at least one player session is active (wakes idle GPU loop)."""
        if active:
            self._client_active.set()
        else:
            self._client_active.clear()

    def build_and_start(self) -> None:
        """Build the persistent pipeline once and start the background generation/host loops."""
        if self._running:
            return
        if self.cfg.backend == "dry":
            self._pipe = _DryPipeline(
                width=self.cfg.width,
                height=self.cfg.height,
                chunk_seconds=self.cfg.dry_chunk_seconds,
            )
            self._reset_exc_cls = ControlRolloutReset
            self.control.reset_exc_cls = ControlRolloutReset
            self._warm_ready.set()
            log.info("WorldEngine started in DRY mode (%dx%d @ %d FPS)", self.width, self.height, self.cfg.fps)
        else:
            self._build_lingbot_pipe()

        self._pipe.frame_sink = self._sink
        self._pipe.pose_provider = self.control.make_pose_provider()
        self._pipe.chunk_gate = self._chunk_gate
        with self._state_lock:
            self._rollout_first_frame_rgb = np.asarray(
                self._active_img.resize((self.width, self.height), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        if self.cfg.enable_intro_sweep:
            self.control.arm_intro_sweep(
                self.cfg.intro_sweep_latents, self.cfg.intro_sweep_delta_xyz
            )

        self._running = True
        self._host_thread = threading.Thread(target=self._host_loop, name="world-host", daemon=True)
        self._gen_thread = threading.Thread(target=self._gen_loop, name="world-gen", daemon=True)
        self._host_thread.start()
        self._gen_thread.start()

    def _build_lingbot_pipe(self) -> None:
        repo = os.path.abspath(self.cfg.lingbot_repo)
        if repo not in sys.path:
            sys.path.insert(0, repo)
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", os.path.join(repo, ".inductor_cache"))
        os.environ["PATH"] = "/usr/local/cuda/bin:" + os.environ.get("PATH", "")

        import torch
        from lingbot.play.control import RolloutReset as UpstreamRolloutReset
        from lingbot.play.live import build_pipe, output_size

        self._torch = torch
        self._reset_exc_cls = UpstreamRolloutReset
        self.control.reset_exc_cls = UpstreamRolloutReset

        ckpt_dir = self.cfg.ckpt_dir or os.path.join(repo, "weights/lingbot-world-v2-1.3b-causal-fast")
        assets_dir = self.cfg.assets_dir or os.path.join(repo, "weights/lingbot-world-v2-14b-causal-fast")
        if not self.cfg.action_path:
            self.cfg.action_path = os.path.join(repo, "examples/03")

        self.width, self.height = output_size(*self._active_img.size, max_area=self.cfg.max_area)
        t0 = time.monotonic()
        self._pipe = build_pipe(ckpt_dir, assets_dir, preset=self.cfg.preset)
        install_causal_zero_tail_vae_fastpath(self._pipe)
        alloc, peak = _query_vram_gb()
        self.peak_vram_gb = max(self.peak_vram_gb, peak)
        log.info(
            "LingBot-World 2.0 pipeline built in %.1fs (%dx%d, VRAM alloc=%.2f GB, peak=%.2f GB)",
            time.monotonic() - t0,
            self.width,
            self.height,
            alloc,
            peak,
        )

    def configure_session(
        self,
        *,
        prompt: str | None = None,
        first_frame_bytes: bytes | None = None,
        output_format: str | None = None,
        output_quality: int | None = None,
    ) -> None:
        """Apply client `init` settings and hot-switch the rollout without recompiling."""
        if first_frame_bytes is not None:
            validate_first_frame_bytes(first_frame_bytes, max_area=self.cfg.max_area)
        with self._state_lock:
            if output_format:
                self._output_format = output_format.lower()
            if output_quality is not None:
                self._output_quality = int(output_quality)
            self._expected_gen_id += 1
        self.control.request_rollout_switch(
            prompt=prompt,
            image_bytes=first_frame_bytes,
            preserve_last_frame=False,
            reason="client_init",
        )
        if self.cfg.pause_when_idle:
            self._client_active.set()

    def update_dynamic_prompt(self, prompt: str) -> None:
        """Seamless mid-session prompt intervention anchored on the player's latest generated frame."""
        self.control.request_rollout_switch(
            prompt=prompt,
            image_bytes=None,
            preserve_last_frame=True,
            reason="dynamic_prompt",
        )

    def reset_level(self) -> None:
        """Reset rollout back to the current level's original `first_frame` and prompt."""
        with self._state_lock:
            base_prompt = self._base_prompt
            self._expected_gen_id += 1
        self.control.request_rollout_switch(
            prompt=base_prompt,
            image_bytes=None,
            preserve_last_frame=False,
            reason="level_reset",
        )

    def _apply_pending_switch(self) -> None:
        sw = self.control.consume_rollout_switch()
        if sw is None:
            return
        with self._state_lock:
            if sw.image_bytes:
                img = Image.open(io.BytesIO(sw.image_bytes)).convert("RGB")
                self._base_img = img
                self._active_img = img
            elif sw.preserve_last_frame and self._last_rgb is not None:
                self._active_img = Image.fromarray(self._last_rgb, mode="RGB")
            else:
                self._active_img = self._base_img.copy()
            self._rollout_first_frame_rgb = np.asarray(
                self._active_img.resize((self.width, self.height), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )

            if sw.prompt:
                self._active_prompt = sw.prompt
                if not sw.preserve_last_frame:
                    self._base_prompt = sw.prompt
            self._active_gen_id = self._expected_gen_id
        if not sw.preserve_last_frame:
            self.control.reset_pose()
            if self.cfg.enable_intro_sweep:
                self.control.arm_intro_sweep(
                    self.cfg.intro_sweep_latents, self.cfg.intro_sweep_delta_xyz
                )
        for rcb in self._reset_callbacks:
            try:
                rcb(not sw.preserve_last_frame)
            except Exception:
                log.exception("Reset callback error")
        log.info(
            "Applied hot rollout switch (%s, gen=%d) | prompt=%.64s",
            sw.reason,
            self._active_gen_id,
            self._active_prompt,
        )

    def _chunk_gate(self, chunk_id: int) -> None:
        if self._closed.is_set():
            raise self._reset_exc_cls("engine_closed")
        if self.control.has_pending_switch() and chunk_id > 0:
            raise self._reset_exc_cls("pending_switch")
        if (
            self.cfg.pause_when_idle
            and self._warm_ready.is_set()
            and not self._client_active.is_set()
            and chunk_id > 0
        ):
            raise self._reset_exc_cls("idle_pause")

    def _gen_loop(self) -> None:
        try:
            while not self._closed.is_set():
                if (
                    self.cfg.pause_when_idle
                    and self._warm_ready.is_set()
                    and not self._client_active.is_set()
                ):
                    log.info("WorldEngine warm & idle (0 clients); pausing GPU generation until client init")
                    while not self._closed.is_set() and not self._client_active.is_set():
                        self._client_active.wait(timeout=0.25)
                    if self._closed.is_set():
                        break
                self._apply_pending_switch()
                with self._state_lock:
                    prompt = self._active_prompt
                    img = self._active_img.copy()
                seed = self.cfg.seed + self._rollouts
                try:
                    self._pipe.generate(
                        prompt,
                        img,
                        action_path=self.cfg.action_path or ".",
                        chunk_size=self.cfg.chunk_size,
                        max_area=self.cfg.max_area,
                        frame_num=self.cfg.frame_num,
                        shift=self.cfg.shift,
                        seed=seed,
                        offload_model=False,
                    )
                except (self._reset_exc_cls, ControlRolloutReset) as exc:
                    if self._closed.is_set():
                        break
                    log.info("Rollout %d unwound cleanly (%s)", self._rollouts, exc)
                self._rollouts += 1
                self._chunk_base += self._rollout_chunks
                self._rollout_chunks = 0
        except BaseException as exc:
            log.exception("WorldEngine generation thread crashed")
            self.error = exc
        finally:
            self._pending_gpu.put(None)

    def _sink(self, chunk_id: int, fr: Any, stream: Any, chunk_gen_start: float, frame_offset: int = 0) -> None:
        """Non-blocking GPU/CPU sink invoked by pipeline per latent (LINGBOT_DECODE_FIRST=1)."""
        self._rollout_chunks = max(self._rollout_chunks, chunk_id + 1)
        global_chunk_id = self._chunk_base + chunk_id
        gen_id = self._active_gen_id
        latent_c2ws, ack_eid = self.control.get_chunk_pose_meta(chunk_id)

        if self._torch is not None and hasattr(fr, "is_cuda") and fr.is_cuda:
            torch = self._torch
            with torch.cuda.stream(stream):
                u8 = fr.permute(1, 2, 3, 0).add(1.0).mul(127.5).round_().clamp_(0, 255).to(torch.uint8)
                host_buf = torch.empty(u8.shape, dtype=torch.uint8, pin_memory=True)
                host_buf.copy_(u8, non_blocking=True)
                ev = torch.cuda.Event()
                ev.record(stream)
            self._pending_gpu.put(
                (gen_id, global_chunk_id, chunk_id, host_buf, ev, chunk_gen_start, frame_offset, latent_c2ws, ack_eid)
            )
        else:
            # Dry / CPU tensor or numpy array [C, F, H, W] in [-1, 1]
            arr = fr.detach().cpu().numpy() if hasattr(fr, "detach") else np.asarray(fr)
            u8 = np.clip(np.round((np.transpose(arr, (1, 2, 3, 0)) + 1.0) * 127.5), 0, 255).astype(np.uint8)
            self._pending_gpu.put(
                (gen_id, global_chunk_id, chunk_id, u8, None, chunk_gen_start, frame_offset, latent_c2ws, ack_eid)
            )

    def _host_loop(self) -> None:
        warm_target = max(6, 18 // self.cfg.chunk_size + 2)
        while True:
            item = self._pending_gpu.get()
            if item is None:
                break
            gen_id, global_chunk_id, rollout_chunk_id, buf, ev, t0, off, latent_c2ws, ack_eid = item
            if ev is not None:
                ev.synchronize()
                rgb_batch = buf.numpy()
            else:
                rgb_batch = buf

            if off == 0:
                if (
                    rollout_chunk_id > 0
                    and self._last_chunk_t0 is not None
                    and self._last_chunk_gen_id == gen_id
                ):
                    self._last_chunk_gen_ms = (t0 - self._last_chunk_t0) * 1000.0
                else:
                    self._last_chunk_gen_ms = 0.0
                self._last_chunk_t0 = t0
                self._last_chunk_gen_id = gen_id
                if not self._warm_ready.is_set() and global_chunk_id >= warm_target:
                    self._warm_ready.set()
                    log.info("WorldEngine warm-up completed at chunk %d", global_chunk_id)

            if self.cfg.pause_when_idle and not self._client_active.is_set():
                continue

            # Drop stale in-flight chunks belonging to a superseded rollout so neither the
            # client nor LingBot-Map 2.0 sees a teleportation scene cut after init/reset.
            with self._state_lock:
                expected_gen = self._expected_gen_id
                fmt = self._output_format
                quality = self._output_quality
                if gen_id >= expected_gen:
                    self._last_rgb = rgb_batch[-1].copy()
            if gen_id < expected_gen:
                continue

            alloc_gb, peak_gb = _query_vram_gb()
            self.peak_vram_gb = max(self.peak_vram_gb, peak_gb)
            fallback_pose = self.control.get_current_pose_c2w()

            def _pose_for_frame(fidx: int) -> list[list[float]]:
                if not latent_c2ws:
                    return fallback_pose
                if rollout_chunk_id == 0:
                    lidx = 0 if fidx == 0 else (fidx - 1) // 4 + 1
                else:
                    lidx = fidx // 4
                return latent_c2ws[min(len(latent_c2ws) - 1, max(0, lidx))]

            # Feed 3D sidecar: collect exact 8 uniformly spaced prefix frames across the 1s
            # intro sweep (rollout indices 0,2,...,14 regardless of chunk_size), then 1 kf/chunk.
            if self._chunk_3d_callbacks:
                chunk0_frames = 4 * (self.cfg.chunk_size - 1) + 1
                base_ridx = (
                    0
                    if rollout_chunk_id == 0
                    else chunk0_frames + (rollout_chunk_id - 1) * self.frames_per_chunk
                )
                for i in range(len(rgb_batch)):
                    fidx = off + i
                    rollout_frame_idx = base_ridx + fidx
                    is_init_prefix = rollout_frame_idx in self._prefix_indices_set
                    is_steady_kf = rollout_frame_idx > self._prefix_max_idx and fidx == 0
                    if is_init_prefix or is_steady_kf:
                        if rollout_frame_idx == 0 and self.cfg.use_raw_first_frame:
                            with self._state_lock:
                                kf = self._rollout_first_frame_rgb.copy()
                        else:
                            kf = rgb_batch[i].copy()
                        pose_f = _pose_for_frame(fidx)
                        for cb3d in self._chunk_3d_callbacks:
                            try:
                                cb3d(global_chunk_id, rollout_chunk_id, fidx, kf, pose_f)
                            except Exception:
                                log.exception("3D callback error")

            # Encode frames in parallel within the tiny batch (typically 1 or 4 frames)
            futures = [self._encoder_pool.submit(_encode_rgb, rgb_batch[i], fmt, quality) for i in range(len(rgb_batch))]
            for i, fut in enumerate(futures):
                img_bytes, encode_ms = fut.result()
                fidx = off + i
                pkt = EncodedFramePacket(
                    chunk_id=global_chunk_id,
                    frame_idx_in_chunk=fidx,
                    frame_id=global_chunk_id * self.frames_per_chunk + fidx,
                    fmt=fmt,
                    image_bytes=img_bytes,
                    pose_c2w=_pose_for_frame(fidx),
                    chunk_gen_ms=round(self._last_chunk_gen_ms, 2),
                    encode_ms=round(encode_ms, 2),
                    server_ts_ms=int(time.time() * 1000),
                    vram_used_gb=alloc_gb,
                    ack_event_id=ack_eid,
                )
                self.total_frames_emitted += 1
                for cb in self._frame_callbacks:
                    try:
                        cb(pkt)
                    except Exception:
                        log.exception("Frame callback error")

    def close(self, timeout: float = 10.0) -> None:
        self._closed.set()
        self._client_active.set()
        if self._gen_thread is not None:
            self._gen_thread.join(timeout)
        if self._host_thread is not None:
            self._host_thread.join(timeout)
        self._encoder_pool.shutdown(wait=False)
        self._running = False
