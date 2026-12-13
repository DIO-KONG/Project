"""End-to-end Colab G4 probe & benchmark for LingBot-Map 2.0 on real LingBot-World 2.0 frames.

What this script does on Colab G4 (run via `colab exec --timeout 600 -f scripts/colab/probe_lingbot_map2.py`):
  1. Clones `Robbyant/lingbot-map-v2` to `/content/lingbot-map-v2` and installs ONLY missing
     dependencies (`flashinfer-python`, `opencv-python`, `lingbot-map-v2 --no-deps`) into
     `/content/lingbot-world-v2-realtime/.venv` without touching `torch==2.8.0+cu128`.
  2. Downloads ONLY `config.json` + `model.safetensors` (4.31 GB, skipping the 4.31 GB
     duplicate `model_weights.pt`) to Google Drive cache and copies to local NVMe.
  3. Captures 64 real interactive `832x464` generated frames + commanded SE(3) poses from the
     local `ws://127.0.0.1:30000` `LingBot-World 2.0` server (if running; else reuses existing
     `/content/map2_probe_frames`).
  4. Runs `LingBot-Map 2.0` (`load_model` + `stream.online(rgb_u8)`) on those 64 real frames
     while `LingBot-World 2.0` stays resident on the SAME RTX PRO 6000 GPU (true co-location!).
  5. Measures:
       - 8-frame prefix init time (ms) & steady per-frame latency p50/p95 (ms)
       - GPU VRAM before/after (PyTorch + nvidia-smi)
       - `depth_conf` quantiles & valid pixel fraction
       - Action-Geometry Slip (commanded step norm vs visual estimated step norm & Sim(3) ATE)
       - Temporal Voxel Voting ablation (raw points vs hits>=2 filtered points & collision dist)
  6. Exports JSON report (`/content/g4_lingbot_map2_probe.json`) and colored `.ply` point clouds
     to `/content/drive/MyDrive/Colab/CSC4140/outputs/map2_probe/` for local visual inspection.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

VENV_PY = Path("/content/lingbot-world-v2-realtime/.venv/bin/python")
VENV_BIN = VENV_PY.parent
DRIVE_BASE = Path("/content/drive/MyDrive/Colab/CSC4140")
MAP2_REPO = Path("/content/lingbot-map-v2")
DRIVE_WEIGHTS = DRIVE_BASE / "weights/lingbot-map-v2-base-streaming"
NVME_WEIGHTS = Path("/content/lingbot-map-v2-weights")


def run_sh(cmd: str | list[str], timeout: int = 600) -> None:
    print(f"$ {cmd}", flush=True)
    proc = subprocess.Popen(
        ["bash", "-c", cmd] if isinstance(cmd, str) else cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip(), flush=True)
    rc = proc.wait(timeout=timeout)
    if rc != 0:
        raise RuntimeError(f"Command failed (rc={rc}): {cmd}")


def step1_install_and_weights() -> None:
    assert VENV_PY.exists(), f"Missing {VENV_PY}; run bootstrap_g4.sh first."
    if not MAP2_REPO.exists():
        run_sh(f"git clone --depth 1 https://github.com/Robbyant/lingbot-map-v2.git {MAP2_REPO}")

    # Install only missing deps into existing venv without replacing torch==2.8.0+cu128
    check_cmd = f"PATH={VENV_BIN}:$PATH {VENV_PY} -c 'import lingbot_map2, flashinfer, cv2, shutil; assert shutil.which(\"ninja\"); print(\"MAP2_DEPS_OK\")'"
    if subprocess.run(["bash", "-c", check_cmd], capture_output=True).returncode != 0:
        uv_bin = f"{VENV_BIN}/uv" if (VENV_BIN / "uv").exists() else "uv"
        run_sh(
            f"{uv_bin} pip install --python {VENV_PY} "
            "ninja flashinfer-python opencv-python-headless einops safetensors 'huggingface_hub>=0.25'"
        )
        run_sh(f"{uv_bin} pip install --python {VENV_PY} --no-deps -e {MAP2_REPO}")

    # Cache ONLY config.json + model.safetensors (4.31 GB) in Drive & sync to local NVMe
    DRIVE_WEIGHTS.mkdir(parents=True, exist_ok=True)
    NVME_WEIGHTS.mkdir(parents=True, exist_ok=True)
    if not (DRIVE_WEIGHTS / "model.safetensors").exists() or not (DRIVE_WEIGHTS / "SHA256SUMS").exists():
        print("[step1] Downloading config.json, SHA256SUMS, and model.safetensors (4.31 GB) to Drive cache...", flush=True)
        dl_code = f"""
from huggingface_hub import hf_hub_download
for fn in ("config.json", "SHA256SUMS", "model.safetensors"):
    p = hf_hub_download(
        repo_id="robbyant/lingbot-map-v2-base-streaming",
        filename=fn,
        local_dir="{DRIVE_WEIGHTS}",
    )
    print("Downloaded:", p, flush=True)
"""
        run_sh([str(VENV_PY), "-c", dl_code])
    else:
        print("[step1] Reusing Drive-cached lingbot-map-v2-base-streaming weights.", flush=True)

    for fn in ("config.json", "SHA256SUMS", "model.safetensors"):
        if not (NVME_WEIGHTS / fn).exists():
            run_sh(f"cp -v {DRIVE_WEIGHTS}/{fn} {NVME_WEIGHTS}/")


INNER_BENCH = r'''
import asyncio, io, json, socket, statistics, subprocess, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch

FRAMES_DIR = Path("/content/map2_probe_frames")
OUT_JSON = Path("/content/g4_lingbot_map2_probe.json")
DRIVE_OUT = Path("/content/drive/MyDrive/Colab/CSC4140/outputs/map2_probe")
WEIGHTS = Path("/content/lingbot-map-v2-weights")


def nvidia_smi_mem_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).strip()
    return int(out.splitlines()[0].strip())


def port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


async def capture_live_frames(n_frames: int = 64) -> None:
    import msgspec.msgpack, websockets

    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    for f in FRAMES_DIR.glob("*.png"):
        f.unlink()

    poses_cmd = []
    meta = []
    async with websockets.connect(
        "ws://127.0.0.1:30000/v1/realtime_video/generate",
        max_size=2**23,
        ping_interval=30,
        ping_timeout=60,
    ) as ws:
        await ws.send(
            msgspec.msgpack.encode(
                {
                    "type": "init",
                    "prompt": "Ancient stone ruins with tall carved pillars, arches, and mossy bridges under clear daylight, crisp 3D depth.",
                    "realtime_output_format": "webp",
                    "output_compression": 95,
                }
            )
        )
        ready = msgspec.msgpack.decode(await asyncio.wait_for(ws.recv(), timeout=15.0))
        print(f"[capture] Connected to live ws_server: {ready}", flush=True)
        await ws.send(
            msgspec.msgpack.encode(
                {
                    "type": "event",
                    "kind": "camera_actions",
                    "event_id": 1,
                    "payload": {"mode": "state", "transitions": [{"actions": ["W"]}]},
                }
            )
        )
        count = 0
        while count < n_frames:
            raw = await asyncio.wait_for(ws.recv(), timeout=120.0)
            m = msgspec.msgpack.decode(raw)
            if m.get("type") != "frame":
                continue
            Image.open(io.BytesIO(m["image_bytes"])).convert("RGB").save(FRAMES_DIR / f"{count:04d}.png")
            poses_cmd.append(m["pose_c2w"])
            meta.append({"idx": count, "chunk_id": m["chunk_id"], "tel": m["telemetry"]})
            count += 1
            if count == 20:
                await ws.send(
                    msgspec.msgpack.encode(
                        {
                            "type": "event",
                            "kind": "camera_actions",
                            "event_id": 2,
                            "payload": {"mode": "state", "transitions": [{"actions": ["W", "RIGHT"]}]},
                        }
                    )
                )
            elif count == 42:
                await ws.send(
                    msgspec.msgpack.encode(
                        {
                            "type": "event",
                            "kind": "camera_actions",
                            "event_id": 3,
                            "payload": {"mode": "state", "transitions": [{"actions": ["D", "LEFT"]}]},
                        }
                    )
                )
    np.save(FRAMES_DIR / "poses_cmd.npy", np.asarray(poses_cmd, dtype=np.float32))
    (FRAMES_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[capture] Saved {count} real generated frames -> {FRAMES_DIR}", flush=True)


def write_ply_xyzrgb(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(xyz)
    header = (
        "ply\nformat ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(header)
        for p, c in zip(xyz, rgb):
            f.write(f"{p[0]:.4f} {p[1]:.4f} {p[2]:.4f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def unproject_frame(
    depth: np.ndarray,
    conf: np.ndarray,
    rgb_u8: np.ndarray,
    K: np.ndarray,
    T_c2w: np.ndarray,
    conf_thresh: float = 1.5,
    d_min: float = 0.2,
    d_max: float = 20.0,
    stride: int = 4,
) -> tuple[np.ndarray, np.ndarray, float]:
    H, W = depth.shape
    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    u, v = np.meshgrid(xs, ys)
    d = depth[v, u]
    c = conf[v, u]
    mask = (c >= conf_thresh) & (d >= d_min) & (d <= d_max) & np.isfinite(d)
    if not np.any(mask):
        return np.empty((0, 3), dtype=np.float32), np.empty((0, 3), dtype=np.uint8), float("inf")

    u_m = u[mask].astype(np.float32)
    v_m = v[mask].astype(np.float32)
    d_m = d[mask].astype(np.float32)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    x_c = (u_m - cx) * d_m / fx
    y_c = (v_m - cy) * d_m / fy
    z_c = d_m
    pts_cam = np.stack([x_c, y_c, z_c], axis=-1)

    # Forward safety cone in OpenCV camera frame: |x| < 0.6, |y| < 0.5, z > 0.2
    cone = (np.abs(x_c) < 0.6) & (np.abs(y_c) < 0.5) & (z_c > d_min)
    nearest_front = float(np.percentile(z_c[cone], 5)) if np.any(cone) else float("inf")

    R = T_c2w[:3, :3].astype(np.float32)
    t = T_c2w[:3, 3].astype(np.float32)
    pts_w = pts_cam @ R.T + t

    # Resize rgb_u8 to match depth (H, W)
    if rgb_u8.shape[0] != H or rgb_u8.shape[1] != W:
        rgb_rs = np.asarray(Image.fromarray(rgb_u8).resize((W, H), Image.Resampling.BILINEAR), dtype=np.uint8)
    else:
        rgb_rs = rgb_u8
    colors = rgb_rs[v[mask].astype(int), u[mask].astype(int)]
    return pts_w, colors, nearest_front


def umeyama_sim3_ate(src: np.ndarray, dst: np.ndarray) -> tuple[float, float]:
    """Align src (N,3) to dst (N,3) with Sim(3) and return (scale, rmse)."""
    if len(src) < 3:
        return 1.0, 0.0
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    var_s = float(np.mean(np.sum(sc * sc, axis=1)))
    if var_s < 1e-8:
        return 1.0, 0.0
    cov = (dc.T @ sc) / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float(np.trace(np.diag(D) @ S) / var_s)
    t = mu_d - scale * (R @ mu_s)
    aligned = scale * (src @ R.T) + t
    rmse = float(np.sqrt(np.mean(np.sum((aligned - dst) ** 2, axis=1))))
    return scale, rmse


def main() -> None:
    if port_open(30000):
        asyncio.run(capture_live_frames(64))
    else:
        print("[probe] ws_server :30000 not open; checking cached /content/map2_probe_frames...", flush=True)

    pngs = sorted(FRAMES_DIR.glob("*.png"))
    assert len(pngs) >= 16, f"Need >=16 frames in {FRAMES_DIR}, found {len(pngs)}"
    rgbs = [np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8) for p in pngs]
    poses_cmd = np.load(FRAMES_DIR / "poses_cmd.npy") if (FRAMES_DIR / "poses_cmd.npy").exists() else None

    vram_before_mib = nvidia_smi_mem_mib()
    from lingbot_map2.models import load_model

    t_load0 = time.monotonic()
    model = load_model(
        str(WEIGHTS / "model.safetensors"),
        config=str(WEIGHTS / "config.json"),
        device="cuda:0",
        depth=True,
        compile=False,
    )
    load_s = time.monotonic() - t_load0
    vram_after_load_mib = nvidia_smi_mem_mib()
    print(
        f"[probe] Loaded LingBot-Map 2.0 in {load_s:.2f}s | input={model.width}x{model.height} "
        f"| scale_frames={model.config.scale_frames} | VRAM {vram_before_mib} -> {vram_after_load_mib} MiB",
        flush=True,
    )

    # Simulate real gameplay streaming:
    # - First 8 frames (every 2nd frame of chunk 0: 0,2,4,6,8,10,12,14) initialize prefix in 1 second!
    # - Afterwards feed every 2nd frame (8 Hz stress test, alternating persistent=True/False)
    sample_ids = list(range(0, len(rgbs), 2))  # 32 frames out of 64
    prefix_n = model.config.scale_frames

    prefix_t0 = time.monotonic()
    prefix_init_ms = 0.0
    lat_persist_ms = []
    lat_nonpersist_ms = []
    poses_map = []
    cmd_matched = []
    conf_samples = []
    valid_ratios_15 = []
    valid_ratios_20 = []
    nearest_front_series = []

    raw_xyz_all, raw_rgb_all = [], []
    # Temporal Voxel Hash Grid: key=(vx,vy,vz) -> [hits, sum_x, sum_y, sum_z, sum_r, sum_g, sum_b]
    voxel_size = 0.08
    voxels: dict[tuple[int, int, int], list[float]] = {}

    with model.create_stream() as stream:
        for step_i, frame_idx in enumerate(sample_ids):
            rgb = rgbs[frame_idx]
            is_prefix = step_i < prefix_n
            is_persistent = is_prefix or (step_i % 2 == 0)

            t0 = time.perf_counter()
            pred = stream.online(rgb, persistent=is_persistent)
            torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            if pred is None:
                continue

            if is_prefix and step_i == prefix_n - 1:
                prefix_init_ms = (time.monotonic() - prefix_t0) * 1000.0
                print(f"[probe] 8-frame prefix initialized in {prefix_init_ms:.1f} ms", flush=True)
            elif is_persistent:
                lat_persist_ms.append(dt_ms)
            else:
                lat_nonpersist_ms.append(dt_ms)

            n_out = len(pred["poses_c2w"])
            for j in range(n_out):
                src_idx = sample_ids[j] if n_out > 1 else frame_idx
                T = pred["poses_c2w"][j]
                K = pred["intrinsics"][j]
                d = pred["depth"][j, :, :, 0]
                c = pred["depth_conf"][j]

                poses_map.append(T)
                if poses_cmd is not None and src_idx < len(poses_cmd):
                    cmd_matched.append(poses_cmd[src_idx])

                conf_samples.append(np.percentile(c, [10, 50, 90]).tolist())
                valid_ratios_15.append(float(np.mean(c >= 1.5)))
                valid_ratios_20.append(float(np.mean(c >= 2.0)))

                pts_w, cols, near_d = unproject_frame(d, c, rgbs[src_idx], K, T, conf_thresh=1.5, stride=4)
                nearest_front_series.append(round(near_d, 3) if np.isfinite(near_d) else None)
                if len(pts_w) > 0:
                    raw_xyz_all.append(pts_w)
                    raw_rgb_all.append(cols)
                    keys = np.floor(pts_w / voxel_size).astype(np.int32)
                    for k_arr, p, col in zip(keys, pts_w, cols):
                        key = (int(k_arr[0]), int(k_arr[1]), int(k_arr[2]))
                        acc = voxels.get(key)
                        if acc is None:
                            voxels[key] = [1.0, float(p[0]), float(p[1]), float(p[2]), float(col[0]), float(col[1]), float(col[2])]
                        else:
                            acc[0] += 1.0
                            acc[1] += float(p[0]); acc[2] += float(p[1]); acc[3] += float(p[2])
                            acc[4] += float(col[0]); acc[5] += float(col[1]); acc[6] += float(col[2])

    vram_peak_mib = nvidia_smi_mem_mib()
    torch_peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)

    # Compute filtered voxel-voted cloud (hits >= 2)
    filt_xyz, filt_rgb = [], []
    for acc in voxels.values():
        h = acc[0]
        if h >= 2.0:
            filt_xyz.append([acc[1] / h, acc[2] / h, acc[3] / h])
            filt_rgb.append([acc[4] / h, acc[5] / h, acc[6] / h])
    raw_xyz = np.concatenate(raw_xyz_all, axis=0) if raw_xyz_all else np.empty((0, 3))
    raw_rgb = np.concatenate(raw_rgb_all, axis=0) if raw_rgb_all else np.empty((0, 3))
    filt_xyz_arr = np.asarray(filt_xyz, dtype=np.float32) if filt_xyz else np.empty((0, 3))
    filt_rgb_arr = np.asarray(filt_rgb, dtype=np.uint8) if filt_rgb else np.empty((0, 3))

    # Action-Geometry Slip analysis
    map_t = np.asarray([T[:3, 3] for T in poses_map], dtype=np.float64)
    map_steps = np.linalg.norm(np.diff(map_t, axis=0), axis=1)
    slip_stats = {}
    if len(cmd_matched) == len(poses_map):
        cmd_t = np.asarray([T[:3, 3] for T in cmd_matched], dtype=np.float64)
        cmd_steps = np.linalg.norm(np.diff(cmd_t, axis=0), axis=1)
        scale, ate = umeyama_sim3_ate(map_t, cmd_t)
        slip_stats = {
            "sim3_scale_map_to_cmd": round(scale, 4),
            "sim3_ate_cmd_units": round(ate, 4),
            "cmd_path_len": round(float(np.sum(cmd_steps)), 4),
            "map_path_len_raw": round(float(np.sum(map_steps)), 4),
            "map_step_p50": round(float(np.median(map_steps)), 4),
            "map_step_p95": round(float(np.percentile(map_steps, 95)), 4),
        }

    # Export downsampled PLYs for inspection
    raw_sub = np.linspace(0, len(raw_xyz) - 1, min(len(raw_xyz), 20000), dtype=int) if len(raw_xyz) else []
    write_ply_xyzrgb(DRIVE_OUT / "map2_raw.ply", raw_xyz[raw_sub], raw_rgb[raw_sub])
    write_ply_xyzrgb(DRIVE_OUT / "map2_voxel_voted.ply", filt_xyz_arr, filt_rgb_arr)

    def _p95(xs):
        return round(float(np.percentile(xs, 95)), 2) if xs else None

    report = {
        "model": "robbyant/lingbot-map-v2-base-streaming",
        "compile": False,
        "input_resolution": f"{model.width}x{model.height}",
        "frames_processed": len(sample_ids),
        "world_server_colocated": port_open(30000),
        "model_load_s": round(load_s, 2),
        "prefix_8frame_init_ms": round(prefix_init_ms, 2),
        "steady_persistent_p50_ms": round(statistics.median(lat_persist_ms), 2) if lat_persist_ms else None,
        "steady_persistent_p95_ms": _p95(lat_persist_ms),
        "steady_nonpersistent_p50_ms": round(statistics.median(lat_nonpersist_ms), 2) if lat_nonpersist_ms else None,
        "steady_nonpersistent_p95_ms": _p95(lat_nonpersist_ms),
        "vram_before_mib": vram_before_mib,
        "vram_after_load_mib": vram_after_load_mib,
        "vram_peak_total_mib": vram_peak_mib,
        "map2_vram_delta_mib": vram_peak_mib - vram_before_mib,
        "map2_torch_peak_gb": round(torch_peak_gb, 2),
        "depth_conf_median_avg": round(float(np.mean([x[1] for x in conf_samples])), 3),
        "valid_ratio_conf_ge_1_5": round(float(np.mean(valid_ratios_15)), 4),
        "valid_ratio_conf_ge_2_0": round(float(np.mean(valid_ratios_20)), 4),
        "raw_points_total": int(len(raw_xyz)),
        "unique_voxels_total": int(len(voxels)),
        "voxel_voted_points_hits_ge_2": int(len(filt_xyz_arr)),
        "action_geometry_slip": slip_stats,
        "nearest_front_dist_samples": nearest_front_series[:16],
        "ply_exports": {
            "raw": str(DRIVE_OUT / "map2_raw.ply"),
            "voxel_voted": str(DRIVE_OUT / "map2_voxel_voted.ply"),
        },
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n")
    (DRIVE_OUT / "g4_lingbot_map2_probe.json").write_text(json.dumps(report, indent=2) + "\n")
    print("=== LINGBOT-MAP 2.0 PROBE REPORT ===")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def main() -> None:
    step1_install_and_weights()
    runner = Path("/content/_run_map2_probe.py")
    runner.write_text(INNER_BENCH, encoding="utf-8")
    os.environ["PATH"] = f"{VENV_BIN}:/usr/local/cuda/bin:" + os.environ.get("PATH", "")
    run_sh([str(VENV_PY), str(runner)], timeout=540)


if __name__ == "__main__":
    main()
