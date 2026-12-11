"""Verify required LingBot-World 2.0 (1.3B) weights & prebuilt sm_120 wheels on Google Drive.

Usage (Wenhao only, after `colab drivemount`):
    ./.venv/bin/colab exec -s csc4140-dl -f scripts/colab/verify_drive_weights.py
"""
from __future__ import annotations

from pathlib import Path

BASE = Path("/content/drive/MyDrive/Colab/CSC4140")

REQUIRED_FILES = [
    "weights/lingbot-world-v2-14b-causal-fast/Wan2.1_VAE.pth",
    "weights/lingbot-world-v2-14b-causal-fast/models_t5_umt5-xxl-enc-bf16.pth",
    "weights/lingbot-world-v2-14b-causal-fast/config.json",
    "weights/lingbot-world-v2-14b-causal-fast/google/umt5-xxl/tokenizer.json",
    "weights/lingbot-world-v2-14b-causal-fast/google/umt5-xxl/tokenizer_config.json",
    "weights/lingbot-world-v2-14b-causal-fast/google/umt5-xxl/special_tokens_map.json",
    "weights/lingbot-world-v2-14b-causal-fast/google/umt5-xxl/spiece.model",
    "wheels/sageattention-2.2.0-cp312-cp312-linux_x86_64.whl",
    "wheels/flash_attn-2.8.3.post1-cp312-cp312-linux_x86_64.whl",
]


def main() -> None:
    assert BASE.exists(), f"Drive directory not found: {BASE}. Did you run `colab drivemount`?"
    total_bytes = 0
    for rel in REQUIRED_FILES:
        p = BASE / rel
        assert p.exists() and p.stat().st_size > 0, f"MISSING OR EMPTY: {p}"
        size = p.stat().st_size
        total_bytes += size
        print(f"OK  {size / 1e6:8.1f} MB  {rel}")

    dit_dir = BASE / "weights/lingbot-world-v2-1.3b-causal-fast"
    dit_files = sorted(list(dit_dir.rglob("*.safetensors")) + list(dit_dir.rglob("*.pth")))
    assert dit_files, f"No 1.3B DiT weight files found under {dit_dir}"
    for p in dit_files:
        size = p.stat().st_size
        total_bytes += size
        print(f"OK  {size / 1e6:8.1f} MB  {p.relative_to(BASE)}")

    print(f"\nALL CHECKS PASSED. Total verified assets: {total_bytes / (1024**3):.2f} GB")


if __name__ == "__main__":
    main()
