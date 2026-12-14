#!/usr/bin/env bash
# Cold-start bootstrap for Colab G4 (RTX PRO 6000 Blackwell, sm_120, 96 GB VRAM) dual-stream server.
# Installs both LingBot-World 2.0 (1.3B) and LingBot-Map 2.0, syncs csc4140-project, and installs cloudflared.
#
# Prerequisites:
#   1. `./.venv/bin/colab new -s csc4140-g4 --gpu G4` (or `acquire_g4.py`)
#   2. `./.venv/bin/colab drivemount -s csc4140-g4` (run interactively by Wenhao in local terminal)
# Usage:
#   ./.venv/bin/colab ssh -s csc4140-g4 -i ~/.ssh/colab -- bash < scripts/colab/bootstrap_g4.sh
#   ./.venv/bin/colab exec -s csc4140-g4 -f scripts/colab/run_server.py
#   ./.venv/bin/colab exec -s csc4140-g4 --env "CF_TUNNEL_TOKEN=$CF_TUNNEL_TOKEN" -f scripts/colab/start_tunnel.py
set -euo pipefail

DRIVE_BASE="/content/drive/MyDrive/Colab/CSC4140"
WORKDIR="/content/lingbot-world-v2-realtime"
MAP2_DIR="${MAP2_DIR:-/content/lingbot-map-v2}"
MAP2_NVME_WEIGHTS="${MAP2_WEIGHTS:-/content/lingbot-map-v2-weights}"
MAP2_DRIVE_WEIGHTS="$DRIVE_BASE/weights/lingbot-map-v2-base-streaming"
PROJECT_DIR="${CSC4140_PROJECT_DIR:-/content/csc4140-project}"
PROJECT_REPO_URL="${CSC4140_REPO_URL:-https://github.com/DIO-KONG/Project.git}"
PROJECT_BRANCH="${CSC4140_BRANCH:-main}"
CLOUDFLARED_BIN="/content/bin/cloudflared"

if [ ! -d "$DRIVE_BASE/weights" ]; then
  echo "ERROR: $DRIVE_BASE/weights not found. Did you run 'colab drivemount'?" >&2
  exit 1
fi

echo "== [1/7] Clone lingbot-world-v2-realtime =="
if [ ! -d "$WORKDIR" ]; then
  git clone https://github.com/kaarelkaarelson/lingbot-world-v2-realtime.git "$WORKDIR"
fi
cd "$WORKDIR"

echo "== [2/7] Prepare Python 3.12 virtualenv via uv =="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
unset UV_SYSTEM_PYTHON CONDA_PREFIX
[ -d .venv ] || uv venv --python 3.12 .venv
# shellcheck disable=SC1091
source .venv/bin/activate
VENV_PY="$WORKDIR/.venv/bin/python"

echo "== [3/7] Install PyTorch 2.8.0 (cu128) + LingBot-World deps + prebuilt sm_120 wheels =="
uv pip install --python "$VENV_PY" -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$VENV_PY" -q -r requirements.txt
uv pip install --python "$VENV_PY" -q --no-deps -e .
uv pip install --python "$VENV_PY" -q msgspec websockets pillow pyyaml

uv pip install --python "$VENV_PY" -q "$DRIVE_BASE/wheels/sageattention-2.2.0-cp312-cp312-linux_x86_64.whl"
uv pip install --python "$VENV_PY" -q "$DRIVE_BASE/wheels/flash_attn-2.8.3.post1-cp312-cp312-linux_x86_64.whl" || \
  echo "WARN: flash_attn wheel skipped; falling back to SDPA (~2% slower)."

echo "== [4/7] Sync LingBot-World weights & compile caches from Google Drive -> NVMe =="
mkdir -p weights .inductor_cache
rsync -ah --info=progress2 \
  "$DRIVE_BASE/weights/lingbot-world-v2-1.3b-causal-fast/" \
  weights/lingbot-world-v2-1.3b-causal-fast/
rsync -ah --info=progress2 \
  "$DRIVE_BASE/weights/lingbot-world-v2-14b-causal-fast/" \
  weights/lingbot-world-v2-14b-causal-fast/

if [ -f "$DRIVE_BASE/cache/inductor_cache_g4.tar" ]; then
  echo "Restoring cached torch.compile inductor tarball (fast single-file read)..."
  tar -xf "$DRIVE_BASE/cache/inductor_cache_g4.tar" -C .
elif [ -f "$DRIVE_BASE/cache/inductor_cache_g4.tar.gz" ]; then
  echo "Restoring cached torch.compile inductor tar.gz..."
  tar -xzf "$DRIVE_BASE/cache/inductor_cache_g4.tar.gz" -C .
elif [ -d "$DRIVE_BASE/cache/inductor_cache_g4" ]; then
  echo "WARN: Unpacked Drive inductor_cache_g4/ has thousands of tiny files (slow on Drive FUSE)."
  echo "      Skipping slow FUSE rsync; after warm-up, pack a single tarball with:"
  echo "      tar -cf $DRIVE_BASE/cache/inductor_cache_g4.tar -C $WORKDIR .inductor_cache"
fi

if [ -f "$DRIVE_BASE/cache/flashinfer_cache_g4.tar" ]; then
  echo "Restoring cached FlashInfer JIT tarball..."
  mkdir -p "$HOME/.cache"
  tar -xf "$DRIVE_BASE/cache/flashinfer_cache_g4.tar" -C "$HOME/.cache"
fi

echo "== [5/7] Install & sync LingBot-Map 2.0 (repo, --no-deps, weights) =="
if [ ! -d "$MAP2_DIR" ]; then
  git clone --depth 1 https://github.com/Robbyant/lingbot-map-v2.git "$MAP2_DIR"
fi

if ! PATH="$WORKDIR/.venv/bin:$PATH" "$VENV_PY" -c 'import lingbot_map2, flashinfer, cv2, shutil; assert shutil.which("ninja")' >/dev/null 2>&1; then
  echo "Installing LingBot-Map 2.0 deps (preserving torch==2.8.0+cu128)..."
  uv pip install --python "$VENV_PY" -q ninja flashinfer-python opencv-python-headless einops safetensors 'huggingface_hub>=0.25'
  uv pip install --python "$VENV_PY" -q --no-deps -e "$MAP2_DIR"
fi

mkdir -p "$MAP2_DRIVE_WEIGHTS" "$MAP2_NVME_WEIGHTS"
if [ ! -f "$MAP2_DRIVE_WEIGHTS/model.safetensors" ] || [ ! -f "$MAP2_DRIVE_WEIGHTS/SHA256SUMS" ] || [ ! -f "$MAP2_DRIVE_WEIGHTS/config.json" ]; then
  echo "Drive cache missing LingBot-Map 2.0 weights; self-healing download via huggingface_hub -> Drive..."
  MAP2_DRIVE_WEIGHTS="$MAP2_DRIVE_WEIGHTS" "$VENV_PY" - <<'PY'
import os
from huggingface_hub import hf_hub_download

target = os.environ["MAP2_DRIVE_WEIGHTS"]
for fn in ("config.json", "SHA256SUMS", "model.safetensors"):
    p = hf_hub_download(repo_id="robbyant/lingbot-map-v2-base-streaming", filename=fn, local_dir=target)
    print("Downloaded:", p, flush=True)
PY
fi
cp -u "$MAP2_DRIVE_WEIGHTS/"{config.json,SHA256SUMS,model.safetensors} "$MAP2_NVME_WEIGHTS/"

echo "== [6/7] Sync csc4140-project repo & pre-install cloudflared =="
if [ -d "$PROJECT_DIR/.git" ]; then
  git -C "$PROJECT_DIR" fetch --all --prune
  git -C "$PROJECT_DIR" checkout "$PROJECT_BRANCH"
  git -C "$PROJECT_DIR" pull --ff-only origin "$PROJECT_BRANCH"
else
  git clone --branch "$PROJECT_BRANCH" "$PROJECT_REPO_URL" "$PROJECT_DIR"
fi

if [ ! -x "$CLOUDFLARED_BIN" ]; then
  echo "Downloading cloudflared -> $CLOUDFLARED_BIN ..."
  mkdir -p "$(dirname "$CLOUDFLARED_BIN")"
  curl -fsSL -o "$CLOUDFLARED_BIN" \
    https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64
  chmod 0755 "$CLOUDFLARED_BIN"
fi

echo "== [7/7] Sanity check GPU, dual-stream deps, project HEAD & artifacts =="
CSC4140_PROJECT_DIR="$PROJECT_DIR" MAP2_NVME_WEIGHTS="$MAP2_NVME_WEIGHTS" CLOUDFLARED_BIN="$CLOUDFLARED_BIN" \
  PATH="$WORKDIR/.venv/bin:$PATH" "$VENV_PY" - <<'PY'
import os, shutil, subprocess
import torch, sageattention, torchao, diffusers, msgspec, websockets, lingbot_map2, flashinfer, cv2

assert shutil.which("ninja"), "ninja missing on PATH"
cc = torch.cuda.get_device_capability(0)
vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
head = subprocess.check_output(["git", "-C", os.environ["CSC4140_PROJECT_DIR"], "rev-parse", "--short", "HEAD"], text=True).strip()
map2_ok = os.path.isfile(os.path.join(os.environ["MAP2_NVME_WEIGHTS"], "model.safetensors"))
cf_ok = os.access(os.environ["CLOUDFLARED_BIN"], os.X_OK)

print(f"READY: torch {torch.__version__} | {torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]}, {vram:.1f} GB)")
print(f"       torchao {torchao.__version__} | diffusers {diffusers.__version__} | websockets {websockets.__version__}")
print(f"       lingbot_map2 + flashinfer + cv2 + ninja OK | map2_weights={map2_ok} | cloudflared={cf_ok}")
print(f"       csc4140-project HEAD={head}")
PY
