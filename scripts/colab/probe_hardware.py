"""Probe Colab runtime hardware (GPU model, compute capability, VRAM, CPU, disk).

Usage (Wenhao only):
    ./.venv/bin/colab exec -s csc4140-probe -f scripts/colab/probe_hardware.py
"""
from __future__ import annotations

import os
import platform
import shutil


def main() -> None:
    print("Python:", platform.python_version())
    print("CPU cores:", os.cpu_count())
    disk = shutil.disk_usage("/content")
    print(f"/content disk free: {disk.free / (1024**3):.1f} GB / {disk.total / (1024**3):.1f} GB")

    try:
        import torch
    except ImportError:
        print("PyTorch: NOT INSTALLED")
        return

    print(f"PyTorch: {torch.__version__} | CUDA runtime: {torch.version.cuda}")
    if not torch.cuda.is_available():
        print("GPU: NONE (CPU runtime)")
        return

    name = torch.cuda.get_device_name(0)
    cc = torch.cuda.get_device_capability(0)
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024**3)
    print(f"GPU: {name} | arch: sm_{cc[0]}{cc[1]} | VRAM: {vram_gb:.2f} GB | SMs: {props.multi_processor_count}")
    if cc == (12, 0):
        print("PASS: Blackwell sm_120 detected — compatible with prebuilt lingbot-world-v2-realtime wheels.")
    else:
        print(f"WARN: sm_{cc[0]}{cc[1]} != sm_120 — prebuilt sm_120 SageAttention wheel will NOT match.")


if __name__ == "__main__":
    main()
