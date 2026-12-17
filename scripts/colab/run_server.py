"""Launch `server.ws_server` in the background on Colab G4 via `colab exec` (uses 0 SSH slots!).

Workflow (Wenhao only):
  1. Ensure G4 is bootstrapped (`scripts/colab/bootstrap_g4.sh`), which syncs weights,
     `lingbot-map-v2`, `csc4140-project`, and `cloudflared`.
  2. Start the backend server via `colab exec` (0 SSH slots):
       ./.venv/bin/colab exec -s csc4140-g4 -f scripts/colab/run_server.py
     Optional env overrides (`--env KEY=VAL`):
       RECON_BACKEND=lingbot_map2|none     WS_QUALITY=88
       WS_PRESET=fast|exact                WS_FRAME_NUM=2401
       WS_DEFAULT_IMAGE=/path/to/img.png   WS_METRICS_OUT=/content/metrics.json
       USE_RAW_FIRST_FRAME=1               DISABLE_INTRO_SWEEP=1
       ENABLE_METRIC_DEPTH_ANCHOR=1        NO_PAUSE_WHEN_IDLE=1
  3. Start Cloudflare Named Tunnel via `colab exec` (0 SSH slots):
       set -a && source .env && set +a
       ./.venv/bin/colab exec -s csc4140-g4 --env "CF_TUNNEL_TOKEN=$CF_TUNNEL_TOKEN" -f scripts/colab/start_tunnel.py
     (Public endpoint: `wss://colab.diokong.com/v1/realtime_video/generate`, `/health`: `https://colab.diokong.com/health`).
  4. Test from local machine:
       ./.venv/bin/python scripts/test_ws_client.py --url wss://colab.diokong.com/v1/realtime_video/generate --frames 120 --out benchmarks/g4_ws_e2e.json
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import time
import urllib.request
from pathlib import Path
from typing import Any, Mapping

PROJECT_DIR = Path(os.environ.get("CSC4140_PROJECT_DIR", "/content/csc4140-project"))
LINGBOT_REPO = Path(os.environ.get("LINGBOT_REPO", "/content/lingbot-world-v2-realtime"))
VENV_PYTHON = LINGBOT_REPO / ".venv/bin/python"
LOG_PATH = Path("/content/ws_server.log")
PID_PATH = Path("/content/ws_server.pid")
PORT = int(os.environ.get("WS_PORT", "30000"))

_TRUTHY = {"1", "true", "yes", "on"}


def _env_flag(env: Mapping[str, str], name: str) -> bool:
    return env.get(name, "").strip().lower() in _TRUTHY


def build_server_cmd(
    env: Mapping[str, str],
    *,
    venv_python: Path = VENV_PYTHON,
    lingbot_repo: Path = LINGBOT_REPO,
    port: int | None = None,
) -> tuple[list[str], str]:
    """Construct the `python -m server.ws_server` CLI invocation from env vars."""
    target_port = PORT if port is None else port
    map2_repo = Path(env.get("MAP2_REPO", "/content/lingbot-map-v2"))
    map2_weights = Path(env.get("MAP2_WEIGHTS", "/content/lingbot-map-v2-weights"))
    default_recon = "lingbot_map2" if (map2_weights / "model.safetensors").exists() else "none"
    recon_backend = (env.get("RECON_BACKEND") or default_recon).strip()

    cmd = [
        str(venv_python),
        "-m",
        "server.ws_server",
        "--backend",
        "lingbot",
        "--recon-backend",
        recon_backend,
        "--map2-repo",
        str(map2_repo),
        "--map2-weights",
        str(map2_weights),
        "--host",
        "127.0.0.1",
        "--port",
        str(target_port),
        "--quality",
        env.get("WS_QUALITY", "88").strip() or "88",
        "--preset",
        env.get("WS_PRESET", "fast").strip() or "fast",
        "--frame-num",
        env.get("WS_FRAME_NUM", "1201").strip() or "1201",
        "--lingbot-repo",
        str(lingbot_repo),
    ]

    default_image = env.get("WS_DEFAULT_IMAGE", "").strip()
    if default_image:
        cmd.extend(["--default-image", default_image])
    metrics_out = env.get("WS_METRICS_OUT", "").strip()
    if metrics_out:
        cmd.extend(["--metrics-out", metrics_out])

    for env_key, cli_flag in (
        ("RECON_CONF_THRESHOLD", "--recon-conf-threshold"),
        ("RECON_WINDOW_STEPS", "--recon-window-steps"),
        ("RECON_MAX_RADIUS_DREF", "--recon-max-radius-dref"),
        ("RECON_FOV_MARGIN_DEG", "--recon-fov-margin-deg"),
    ):
        val = env.get(env_key, "").strip()
        if val:
            cmd.extend([cli_flag, val])

    if _env_flag(env, "USE_RAW_FIRST_FRAME"):
        cmd.append("--use-raw-first-frame")
    if _env_flag(env, "DISABLE_INTRO_SWEEP"):
        cmd.append("--disable-intro-sweep")
    if _env_flag(env, "ENABLE_METRIC_DEPTH_ANCHOR"):
        cmd.append("--enable-metric-depth-anchor")
    if _env_flag(env, "NO_PAUSE_WHEN_IDLE"):
        cmd.append("--no-pause-when-idle")

    return cmd, recon_backend


def is_port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.5)
        return s.connect_ex(("127.0.0.1", port)) == 0


def fetch_health(port: int) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2.0) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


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

    cmd, recon_backend = build_server_cmd(env)
    map2_repo = Path(env.get("MAP2_REPO", "/content/lingbot-map-v2"))
    if recon_backend == "lingbot_map2":
        assert map2_repo.exists(), (
            f"RECON_BACKEND=lingbot_map2 requested, but {map2_repo} is missing; "
            "run scripts/colab/bootstrap_g4.sh first."
        )

    toggled_flags = [f for f in cmd if f.startswith("--") and f not in {
        "--backend", "--recon-backend", "--map2-repo", "--map2-weights",
        "--host", "--port", "--quality", "--preset", "--frame-num", "--lingbot-repo",
    }]
    print(f"[run_server] Launching ws_server with recon_backend={recon_backend}, flags={toggled_flags}")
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

    # Wait up to 150 s for pipeline build + WebSocket bind (chunk warm-up continues in background)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 150.0:
        if proc.poll() is not None:
            print(f"[run_server] ERROR: server exited early with code {proc.returncode}")
            print(LOG_PATH.read_text(errors="replace")[-3000:])
            raise SystemExit(1)
        health = fetch_health(PORT)
        if health is not None or is_port_open(PORT):
            elapsed = time.monotonic() - t0
            print(f"[run_server] READY: ws://127.0.0.1:{PORT}/v1/realtime_video/generate ({elapsed:.1f}s)")
            if health is not None:
                print(
                    "[run_server] /health -> "
                    f"engine={health.get('engine')} recon={health.get('recon_backend')} "
                    f"warm={health.get('warm')} flags={health.get('flags')}"
                )
            print("[run_server] Recent log tail:")
            print(LOG_PATH.read_text(errors="replace")[-1200:])
            return
        time.sleep(1.0)

    print("[run_server] Timed out waiting for port bind; recent log:")
    print(LOG_PATH.read_text(errors="replace")[-2000:])
    raise SystemExit(1)


if __name__ == "__main__":
    main()
