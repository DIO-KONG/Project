"""Launch `server.ws_server` in the background on Colab G4 via `colab exec` (uses 0 SSH slots!).

Workflow (Wenhao only):
  1. Ensure G4 is bootstrapped (`bootstrap_g4.sh`) and repo synced to `/content/csc4140-project`
     (or upload `server/` into `/content/csc4140-project/server/`).
  2. Run via `colab exec` (does NOT consume the single SSH slot):
       ./.venv/bin/colab exec -s csc4140-g4 -f scripts/colab/run_server.py
  3. Open local port-forward tunnel (consumes the 1 SSH slot):
       ./scripts/tunnel_g4.sh csc4140-g4 30000
  4. Test from local machine:
       ./.venv/bin/python scripts/test_ws_client.py --frames 120 --out benchmarks/g4_ws_e2e.json
"""
from __future__ import annotations

import os
import socket
import subprocess
import time
from pathlib import Path

PROJECT_DIR = Path(os.environ.get("CSC4140_PROJECT_DIR", "/content/csc4140-project"))
LINGBOT_REPO = Path(os.environ.get("LINGBOT_REPO", "/content/lingbot-world-v2-realtime"))
VENV_PYTHON = LINGBOT_REPO / ".venv/bin/python"
LOG_PATH = Path("/content/ws_server.log")
PID_PATH = Path("/content/ws_server.pid")
PORT = int(os.environ.get("WS_PORT", "30000"))


def is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def stop_existing() -> None:
    if PID_PATH.exists():
        try:
            old_pid = int(PID_PATH.read_text().strip())
            os.kill(old_pid, 15)
            t_wait = time.monotonic()
            while time.monotonic() - t_wait < 8.0:
                try:
                    os.kill(old_pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.25)
            else:
                print(f"[run_server] PID {old_pid} did not exit on SIGTERM; sending SIGKILL")
                try:
                    os.kill(old_pid, 9)
                    time.sleep(1.0)
                except ProcessLookupError:
                    pass
            print(f"[run_server] Stopped previous server PID {old_pid}")
        except ProcessLookupError:
            pass
        except Exception as exc:
            print(f"[run_server] Note stopping old PID: {exc}")
    t_port = time.monotonic()
    while is_port_open(PORT) and time.monotonic() - t_port < 3.0:
        time.sleep(0.2)


def main() -> None:
    assert VENV_PYTHON.exists(), f"Missing {VENV_PYTHON}; run scripts/colab/bootstrap_g4.sh first."
    assert (PROJECT_DIR / "server/ws_server.py").exists(), (
        f"Missing {PROJECT_DIR}/server/ws_server.py. Clone/pull your project repo into {PROJECT_DIR} first."
    )

    stop_existing()

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{PROJECT_DIR}:{LINGBOT_REPO}:" + env.get("PYTHONPATH", "")
    env["PATH"] = f"{VENV_PYTHON.parent}:/usr/local/cuda/bin:" + env.get("PATH", "")
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(LINGBOT_REPO / ".inductor_cache"))

    map2_weights = Path(os.environ.get("MAP2_WEIGHTS", "/content/lingbot-map-v2-weights"))
    default_recon = "lingbot_map2" if (map2_weights / "model.safetensors").exists() else "none"
    recon_backend = os.environ.get("RECON_BACKEND", default_recon)

    cmd = [
        str(VENV_PYTHON),
        "-m",
        "server.ws_server",
        "--backend",
        "lingbot",
        "--recon-backend",
        recon_backend,
        "--map2-weights",
        str(map2_weights),
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--quality",
        os.environ.get("WS_QUALITY", "88"),
        "--lingbot-repo",
        str(LINGBOT_REPO),
    ]
    print(f"[run_server] Launching ws_server with recon_backend={recon_backend}")
    log_file = open(LOG_PATH, "wb")
    proc = subprocess.Popen(
        cmd,
        cwd=str(PROJECT_DIR),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    PID_PATH.write_text(str(proc.pid))
    print(f"[run_server] Started server PID={proc.pid}, log={LOG_PATH}")

    # Wait up to 90 s for pipeline build + WebSocket bind (chunk warm-up continues in background)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 90.0:
        if proc.poll() is not None:
            print(f"[run_server] ERROR: server exited early with code {proc.returncode}")
            print(LOG_PATH.read_text(errors="replace")[-3000:])
            raise SystemExit(1)
        if is_port_open(PORT):
            print(f"[run_server] READY: ws://127.0.0.1:{PORT}/v1/realtime_video/generate ({time.monotonic() - t0:.1f}s)")
            print("[run_server] Recent log tail:")
            print(LOG_PATH.read_text(errors="replace")[-1200:])
            return
        time.sleep(1.0)

    print("[run_server] Timed out waiting for port bind; recent log:")
    print(LOG_PATH.read_text(errors="replace")[-2000:])
    raise SystemExit(1)


if __name__ == "__main__":
    main()
