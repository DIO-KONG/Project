#!/usr/bin/env bash
# Open an encrypted SSH port-forwarding tunnel from local machine to an active Colab G4 session.
# Usage (Wenhao only):
#   ./scripts/tunnel_g4.sh [session_name] [local_and_remote_port]
# Example:
#   ./scripts/tunnel_g4.sh csc4140-g4 30000
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COLAB_BIN="$REPO_ROOT/.venv/bin/colab"
KEY_PATH="${COLAB_SSH_KEY:-$HOME/.ssh/colab}"
SESSION="${1:-csc4140-g4}"
PORT="${2:-30000}"

if [ ! -x "$COLAB_BIN" ]; then
  echo "ERROR: $COLAB_BIN not found or not executable." >&2
  exit 1
fi
if [ ! -f "$KEY_PATH" ]; then
  echo "ERROR: SSH key $KEY_PATH not found. Colab rejects RSA; generate an ed25519 key first." >&2
  exit 1
fi

echo "[tunnel] Forwarding localhost:${PORT} <-> Colab session '${SESSION}' (127.0.0.1:${PORT})"
echo "[tunnel] Press Ctrl-C to close the tunnel (does NOT stop the Colab VM)."

exec ssh -N \
  -L "${PORT}:127.0.0.1:${PORT}" \
  -i "$KEY_PATH" \
  -o "ProxyCommand=${COLAB_BIN} ssh --proxy-mode -s ${SESSION} -i ${KEY_PATH}" \
  -o StrictHostKeyChecking=no \
  -o UserKnownHostsFile=/dev/null \
  -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=6 \
  root@colab-g4
