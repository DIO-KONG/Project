#!/usr/bin/env bash
# Bootstrap Colab G4 (RTX PRO 6000 Blackwell, sm_120, 96 GB VRAM) for LingBot-World 2.0 (1.3B).
# Prerequisites:
#   1. `colab new -s csc4140-g4 --gpu G4`
#   2. `colab drivemount -s csc4140-g4` (run interactively by Wenhao)
# Usage:
#   ./.venv/bin/colab ssh -s csc4140-g4 -- bash < scripts/colab/bootstrap_g4.sh
set -euo pipefail

DRIVE_BASE="/content/drive/MyDrive/Colab/CSC4140"
WORKDIR="/content/lingbot-world-v2-realtime"

if [ ! -d "$DRIVE_BASE/weights" ]; then
  echo "ERROR: $DRIVE_BASE/weights not found. Did you run 'colab drivemount'?" >&2
  exit 1
fi

echo "== [1/5] Clone lingbot-world-v2-realtime =="
if [ ! -d "$WORKDIR" ]; then
  git clone https://github.com/kaarelkaarelson/lingbot-world-v2-realtime.git "$WORKDIR"
fi
cd "$WORKDIR"

echo "== [2/5] Prepare Python 3.12 virtualenv via uv =="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
unset UV_SYSTEM_PYTHON CONDA_PREFIX
[ -d .venv ] || uv venv --python 3.12 .venv
# shellcheck disable=SC1091
source .venv/bin/activate
VENV_PY="$WORKDIR/.venv/bin/python"

echo "== [3/5] Install PyTorch 2.8.0 (cu128) + deps + prebuilt sm_120 wheels =="
uv pip install --python "$VENV_PY" -q torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$VENV_PY" -q -r requirements.txt
uv pip install --python "$VENV_PY" -q --no-deps -e .
uv pip install --python "$VENV_PY" -q msgspec websockets pillow pyyaml

uv pip install --python "$VENV_PY" -q "$DRIVE_BASE/wheels/sageattention-2.2.0-cp312-cp312-linux_x86_64.whl"
uv pip install --python "$VENV_PY" -q "$DRIVE_BASE/wheels/flash_attn-2.8.3.post1-cp312-cp312-linux_x86_64.whl" || \
  echo "WARN: flash_attn wheel skipped; falling back to SDPA (~2% slower)."

echo "== [4/5] Sync weights & inductor cache from Google Drive -> local NVMe =="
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

if [ -f "$DRIVE_BASE/weights/lingbot-map-v2-base-streaming/model.safetensors" ]; then
  echo "Syncing cached LingBot-Map 2.0 weights (4.31 GB) -> /content/lingbot-map-v2-weights ..."
  mkdir -p /content/lingbot-map-v2-weights
  cp -u "$DRIVE_BASE/weights/lingbot-map-v2-base-streaming/"{config.json,SHA256SUMS,model.safetensors} /content/lingbot-map-v2-weights/
fi

echo "== [5/5] Sanity check GPU & kernels =="
"$VENV_PY" - <<'PY'
import torch, sageattention, torchao, diffusers
cc = torch.cuda.get_device_capability(0)
vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"READY: torch {torch.__version__} | {torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]}, {vram:.1f} GB)")
print(f"       torchao {torchao.__version__} | diffusers {diffusers.__version__}")
PY
