import os
import subprocess
import urllib.request
from pathlib import Path

BASE = Path("/content/drive/MyDrive/Colab/CSC4140")
WEIGHTS = BASE / "weights"
WHEELS = BASE / "wheels"
(BASE / "cache").mkdir(parents=True, exist_ok=True)
WEIGHTS.mkdir(parents=True, exist_ok=True)
WHEELS.mkdir(parents=True, exist_ok=True)

token = os.environ.get("HF_TOKEN")
assert token, "HF_TOKEN not set! Pass via: colab exec --env HF_TOKEN=..."

# 确保最新版 huggingface_hub（提供 hf / huggingface-cli）
subprocess.run(["pip", "install", "-q", "-U", "huggingface_hub[cli]"], check=True)
from huggingface_hub import snapshot_download, hf_hub_download

print("[1/3] Downloading 1.3B causal-fast DiT weights...")
snapshot_download(
    repo_id="robbyant/lingbot-world-v2-1.3b-causal-fast",
    local_dir=str(WEIGHTS / "lingbot-world-v2-1.3b-causal-fast"),
    token=token,
)

print("[2/3] Downloading ONLY shared T5 / Wan2.1 VAE / Tokenizer from 14B repo...")
shared_files = [
    "Wan2.1_VAE.pth",
    "config.json",
    "models_t5_umt5-xxl-enc-bf16.pth",
    "google/umt5-xxl/tokenizer.json",
    "google/umt5-xxl/tokenizer_config.json",
    "google/umt5-xxl/special_tokens_map.json",
    "google/umt5-xxl/spiece.model",
]
for fname in shared_files:
    hf_hub_download(
        repo_id="robbyant/lingbot-world-v2-14b-causal-fast",
        filename=fname,
        local_dir=str(WEIGHTS / "lingbot-world-v2-14b-causal-fast"),
        token=token,
    )

print("[3/3] Caching prebuilt sm_120 wheels (for RTX PRO 6000 / 5090, cp312, torch 2.8)...")
rel = "https://github.com/kaarelkaarelson/lingbot-world-v2-realtime/releases/download/v0.1.0"
for whl in [
    "sageattention-2.2.0-cp312-cp312-linux_x86_64.whl",
    "flash_attn-2.8.3.post1-cp312-cp312-linux_x86_64.whl",
]:
    dst = WHEELS / whl
    if not dst.exists():
        print(f"  Fetching {whl}...")
        urllib.request.urlretrieve(f"{rel}/{whl}", dst)

print("ALL ASSETS READY IN:", BASE)
