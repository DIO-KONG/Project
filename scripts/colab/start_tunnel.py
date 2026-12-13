"""Start a Cloudflare Tunnel (Named Tunnel via CF_TUNNEL_TOKEN or Quick Tunnel) on Colab G4.

Runs via `colab exec` (0 SSH slots!) and bypasses `colab ssh`'s ~0.38 Mbps Jupyter relay.

Usage (Wenhao only):
  # Named Tunnel (recommended — permanent custom subdomain on diokong.com, immune to 429):
    set -a && source .env && set +a
    ./.venv/bin/colab exec -s csc4140-g4 --env "CF_TUNNEL_TOKEN=$CF_TUNNEL_TOKEN" -f scripts/colab/start_tunnel.py

  # Quick Tunnel fallback (no token):
    ./.venv/bin/colab exec -s csc4140-g4 -f scripts/colab/start_tunnel.py
"""
from __future__ import annotations

import os
import re
import subprocess
import time
import urllib.request
from pathlib import Path

BIN_PATH = Path("/content/bin/cloudflared")
LOG_PATH = Path("/content/cloudflared.log")
PID_PATH = Path("/content/cloudflared.pid")
PORT = int(os.environ.get("WS_PORT", "30000"))
DL_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"


def ensure_binary() -> None:
    if BIN_PATH.exists() and os.access(BIN_PATH, os.X_OK):
        return
    BIN_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"[tunnel] Downloading cloudflared -> {BIN_PATH} ...", flush=True)
    urllib.request.urlretrieve(DL_URL, BIN_PATH)
    BIN_PATH.chmod(0o755)
    print("[tunnel] Downloaded cloudflared successfully.", flush=True)


def stop_existing() -> None:
    if PID_PATH.exists():
        try:
            os.kill(int(PID_PATH.read_text().strip()), 15)
            time.sleep(1.0)
        except Exception:
            pass


def main() -> None:
    ensure_binary()
    stop_existing()

    token = os.environ.get("CF_TUNNEL_TOKEN", "").strip()
    if token:
        mode = "named"
        # Pass token via TUNNEL_TOKEN env var so it never appears in `ps` argv or logs
        env = dict(os.environ)
        env["TUNNEL_TOKEN"] = token
        cmd = [
            str(BIN_PATH),
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            "http2",
            "run",
        ]
    else:
        mode = "quick"
        env = dict(os.environ)
        cmd = [
            str(BIN_PATH),
            "tunnel",
            "--no-autoupdate",
            "--protocol",
            "http2",
            "--url",
            f"http://127.0.0.1:{PORT}",
        ]

    log_f = open(LOG_PATH, "wb")
    proc = subprocess.Popen(
        cmd,
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    PID_PATH.write_text(str(proc.pid))

    url_re = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
    t0 = time.monotonic()
    while time.monotonic() - t0 < 25.0:
        text = LOG_PATH.read_text(errors="replace")
        if mode == "named":
            if "Registered tunnel connection" in text:
                print(f"[tunnel] Named Tunnel PID={proc.pid} CONNECTED ({time.monotonic() - t0:.1f}s)", flush=True)
                for line in text.splitlines()[-8:]:
                    if "Registered tunnel connection" in line or "Updated to new configuration" in line:
                        print("  ", line, flush=True)
                return
        else:
            m = url_re.search(text)
            if m:
                wss_url = m.group(0).replace("https://", "wss://") + "/v1/realtime_video/generate"
                print(f"[tunnel] Quick Tunnel PID={proc.pid} READY ({time.monotonic() - t0:.1f}s)", flush=True)
                print(f"[tunnel] WSS_URL={wss_url}", flush=True)
                return
        if proc.poll() is not None:
            print(f"[tunnel] ERROR: cloudflared ({mode}) exited early:", flush=True)
            print(text[-1500:], flush=True)
            raise SystemExit(1)
        time.sleep(0.5)

    print(f"[tunnel] Timed out waiting for {mode} tunnel connection; recent log:", flush=True)
    print(LOG_PATH.read_text(errors="replace")[-1500:], flush=True)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
