#!/usr/bin/env bash
# Open an encrypted SSH port-forwarding tunnel from local machine to an EXISTING Colab session.
# Refuses to silently auto-create a CPU VM if the session does not exist.
#
# Usage (Wenhao only):
#   ./scripts/tunnel_g4.sh [session_name] [port] [--force]
# Examples:
#   ./scripts/tunnel_g4.sh csc4140-g4 30000
#   ./scripts/tunnel_g4.sh csc4140-g4 30000 --force
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COLAB_BIN="$REPO_ROOT/.venv/bin/colab"
KEY_PATH="${COLAB_SSH_KEY:-$HOME/.ssh/colab}"
SESSION="${1:-csc4140-g4}"
PORT="${2:-30000}"
FORCE_FLAG=""
if [ "${3:-}" = "--force" ]; then
  FORCE_FLAG="--force"
fi

if [ ! -x "$COLAB_BIN" ]; then
  echo "ERROR: $COLAB_BIN not found or not executable." >&2
  exit 1
fi
if [ ! -f "$KEY_PATH" ]; then
  echo "ERROR: SSH key $KEY_PATH not found. Colab rejects RSA; use an ed25519 key." >&2
  exit 1
fi

# Guardrail: verify target session already exists so proxy-mode never silently creates a CPU VM.
if ! "$COLAB_BIN" sessions 2>/dev/null | grep -q "^\[${SESSION}\]"; then
  echo "ERROR: Active Colab session '${SESSION}' not found." >&2
  echo "Create it explicitly first, e.g.:" >&2
  echo "  ./.venv/bin/colab new -s ${SESSION} --gpu G4" >&2
  exit 1
fi

echo "[tunnel] Forwarding localhost:${PORT} <-> Colab session '${SESSION}' (127.0.0.1:${PORT})"
echo "[tunnel] Note: Colab allows 1 concurrent SSH connection; use 'colab exec' to launch remote servers."
echo "[tunnel] Press Ctrl-C to close the tunnel (does NOT stop the Colab VM)."

exec ssh -N \
  -L "${PORT}:127.0.0.1:${PORT}" \
  -i "$KEY_PATH" \
  -o "ProxyCommand=${COLAB_BIN} ssh --proxy-mode -s ${SESSION} -i ${KEY_PATH} ${FORCE_FLAG}" \
  -o IdentitiesOnly=yes \
  -o ControlMaster=no \
  -o ControlPath=none \
  -o ExitOnForwardFailure=yes \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=6 \
  root@colab-g4
