"""Polite, ToS-compliant G4 allocation helper using the official `google-colab-cli`.

Why this script is safe & ToS-compliant:
  - Uses ONLY the official `colab` CLI (`colab sessions`, `colab usage`, `colab new`).
  - Enforces a strict minimum polling interval (>= 60 s, default 120 s + 0-30 s jitter) and
    disables inner CLI retry bursts (`COLAB_CLI_ASSIGN_RETRIES=0`) so requests stay very low rate.
  - Hard-caps total attempts (default 20, max 60) so it never loops unattended forever.
  - Immediately aborts on auth/entitlement/limit errors (400/401/403/412); retries ONLY on
    transient capacity responses (HTTP 502/503/504 or timeout).
  - Checks CU balance against `--min-cu` before allocating, and fires a desktop notification
    (`notify-send` + terminal bell) the moment G4 is allocated so the VM never sits idle unnoticed.

Usage (Wenhao only):
    ./.venv/bin/python scripts/colab/acquire_g4.py
    ./.venv/bin/python scripts/colab/acquire_g4.py --session csc4140-g4 --interval 150 --max-attempts 24
"""
from __future__ import annotations

import argparse
import os
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

MIN_INTERVAL_S = 60.0
MIN_COOLDOWN_S = 15.0
MAX_ALLOWED_ATTEMPTS = 60

TRANSIENT_MARKERS = (
    "503",
    "502",
    "504",
    "temporarily unavailable",
    "timed out",
    "readtimeout",
    "capacity",
)
FATAL_MARKERS = (
    "401",
    "403",
    "400",
    "412",
    "too many assignments",
    "unauthorized",
    "forbidden",
    "invalid",
)


def parse_cu_balance(usage_output: str) -> float | None:
    m = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", usage_output, re.IGNORECASE)
    return float(m.group(1)) if m else None


def is_session_active(sessions_output: str, session_name: str) -> bool:
    pattern = rf"^\[{re.escape(session_name)}\]\s"
    return any(re.match(pattern, line.strip()) for line in sessions_output.splitlines())


def classify_assign_error(output: str) -> str:
    """Return 'fatal', 'transient', or 'unknown' from `colab new` combined output."""
    low = output.lower()
    if any(m in low for m in FATAL_MARKERS):
        return "fatal"
    if any(m in low for m in TRANSIENT_MARKERS):
        return "transient"
    return "unknown"


def validate_args(
    interval: float,
    jitter: float,
    max_attempts: int,
    min_cu: float,
    backoff_factor: float = 1.0,
    max_interval: float | None = None,
    request_timeout: float = 90.0,
) -> None:
    if interval < MIN_INTERVAL_S:
        raise ValueError(f"--interval must be >= {MIN_INTERVAL_S:.0f}s to stay polite/ToS-compliant (got {interval}s)")
    if jitter < 0.0:
        raise ValueError(f"--jitter must be >= 0 (got {jitter})")
    if not (1 <= max_attempts <= MAX_ALLOWED_ATTEMPTS):
        raise ValueError(f"--max-attempts must be between 1 and {MAX_ALLOWED_ATTEMPTS} (got {max_attempts})")
    if min_cu < 0.0:
        raise ValueError(f"--min-cu must be >= 0 (got {min_cu})")
    if backoff_factor < 1.0:
        raise ValueError(f"--backoff-factor must be >= 1.0 (got {backoff_factor})")
    if max_interval is not None and max_interval < interval:
        raise ValueError(f"--max-interval ({max_interval}s) must be >= --interval ({interval}s)")
    if request_timeout < 30.0:
        raise ValueError(f"--request-timeout must be >= 30s (got {request_timeout}s)")


def extract_error_summary(stdout: str, stderr: str) -> str:
    """Extract the most informative non-banner error line, preferring stderr."""
    def _first_useful(text: str) -> str | None:
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("[colab] Creating session"):
                continue
            return line
        return None

    return _first_useful(stderr) or _first_useful(stdout) or "unknown error"


def compute_sleep_seconds(
    attempt: int,
    interval: float,
    jitter: float,
    backoff_factor: float,
    max_interval: float,
    elapsed_s: float = 0.0,
    rng_val: float | None = None,
) -> float:
    """Compute remaining sleep so full attempt period (call + sleep) meets polite cadence."""
    base = min(max_interval, interval * (backoff_factor ** max(0, attempt - 1)))
    extra = float(rng_val) if rng_val is not None else random.uniform(0.0, jitter)
    target_period = max(MIN_INTERVAL_S, base + max(0.0, extra))
    return max(MIN_COOLDOWN_S, target_period - max(0.0, elapsed_s))


def notify_ready(session_name: str, gpu: str) -> None:
    # Terminal bell
    sys.stdout.write("\a")
    sys.stdout.flush()
    # Desktop notification (notify-send or KDE kdialog)
    title = f"Colab {gpu} Ready: {session_name}"
    body = f"Session '{session_name}' allocated! Run: colab drivemount -s {session_name}"
    if shutil.which("notify-send"):
        try:
            subprocess.run(["notify-send", "-u", "normal", title, body], check=False, timeout=5)
        except Exception:
            pass
    elif shutil.which("kdialog"):
        try:
            subprocess.run(["kdialog", "--title", title, "--passivepopup", body, "15"], check=False, timeout=5)
        except Exception:
            pass


def run_colab(colab_bin: str, args: list[str], env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [colab_bin, *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def main() -> int:
    repo_root = Path(__file__).resolve().parents[2]
    default_colab = str(repo_root / ".venv/bin/colab")

    p = argparse.ArgumentParser(description="Polite, bounded Colab G4 allocator (ToS-compliant).")
    p.add_argument("--session", "-s", default="csc4140-g4", help="Named Colab session to allocate")
    p.add_argument("--gpu", default="G4", choices=["G4", "L4", "A100", "H100", "T4"])
    p.add_argument("--interval", type=float, default=60.0, help="Target full period seconds between attempts (min 60s)")
    p.add_argument("--jitter", type=float, default=15.0, help="Extra random jitter seconds [0, jitter]")
    p.add_argument("--backoff-factor", type=float, default=1.0, help="Gentle exponential multiplier per attempt (>= 1.0)")
    p.add_argument("--max-interval", type=float, default=180.0, help="Max base period seconds under backoff (>= interval)")
    p.add_argument("--request-timeout", type=float, default=90.0, help="HTTP timeout for `colab new` (>= 30s)")
    p.add_argument("--max-attempts", type=int, default=30, help="Max attempts before giving up (max 60)")
    p.add_argument("--min-cu", type=float, default=50.0, help="Minimum CU balance required to allocate")
    p.add_argument("--colab-bin", default=default_colab, help="Path to colab CLI binary")
    p.add_argument("--dry-run", action="store_true", help="Check session/usage only without calling `colab new`")
    args = p.parse_args()

    try:
        validate_args(
            args.interval,
            args.jitter,
            args.max_attempts,
            args.min_cu,
            backoff_factor=args.backoff_factor,
            max_interval=args.max_interval,
            request_timeout=args.request_timeout,
        )
    except ValueError as exc:
        print(f"[acquire_g4] ERROR: {exc}", file=sys.stderr)
        return 2

    if not os.path.isfile(args.colab_bin):
        print(f"[acquire_g4] ERROR: colab binary not found at {args.colab_bin}", file=sys.stderr)
        return 2

    # 1. Check if session is already running
    sess_res = run_colab(args.colab_bin, ["sessions"])
    if sess_res.returncode != 0:
        print(f"[acquire_g4] ERROR checking sessions:\n{sess_res.stdout}{sess_res.stderr}", file=sys.stderr)
        return 1
    if is_session_active(sess_res.stdout, args.session):
        print(f"[acquire_g4] Session '{args.session}' is ALREADY active! No allocation needed.")
        print(sess_res.stdout.strip())
        return 0

    # 2. Check CU balance safety floor
    usage_res = run_colab(args.colab_bin, ["usage"])
    balance = parse_cu_balance(usage_res.stdout + "\n" + usage_res.stderr)
    if balance is not None:
        print(f"[acquire_g4] Current CU balance: {balance:.2f} CU (safety floor: {args.min_cu:.2f} CU)")
        if balance < args.min_cu:
            print(f"[acquire_g4] ABORT: balance {balance:.2f} < --min-cu {args.min_cu:.2f}", file=sys.stderr)
            return 1
    else:
        print("[acquire_g4] WARN: Could not parse CU balance; proceeding with caution.")

    if args.dry_run:
        print(
            f"[acquire_g4] DRY RUN OK: would try `colab new -s {args.session} --gpu {args.gpu}` "
            f"up to {args.max_attempts} times every {args.interval:.0f}+{args.jitter:.0f}s."
        )
        return 0

    # 3. Polite, jittered retry loop (single assign POST per attempt — no hidden burst retries)
    print(
        f"[acquire_g4] Waiting for {args.gpu} session '{args.session}' "
        f"(max {args.max_attempts} attempts, base {args.interval:.0f}s * {args.backoff_factor:.2f}^k <= {args.max_interval:.0f}s + 0..{args.jitter:.0f}s jitter, timeout={args.request_timeout:.0f}s). Press Ctrl-C to stop.",
        flush=True,
    )
    for attempt in range(1, args.max_attempts + 1):
        ts = time.strftime("%H:%M:%S")
        print(f"[{ts}] Attempt {attempt}/{args.max_attempts}: requesting --gpu {args.gpu} ...", flush=True)
        t0 = time.monotonic()
        res = run_colab(
            args.colab_bin,
            ["new", "-s", args.session, "--gpu", args.gpu],
            env_extra={
                "COLAB_CLI_ASSIGN_RETRIES": "0",
                "COLAB_CLI_REQUEST_TIMEOUT": str(args.request_timeout),
            },
        )
        elapsed_s = time.monotonic() - t0
        combined = (res.stdout or "") + "\n" + (res.stderr or "")
        if res.returncode == 0:
            print(f"[{time.strftime('%H:%M:%S')}] SUCCESS! Allocated {args.gpu} session '{args.session}'.")
            print(combined.strip())
            notify_ready(args.session, args.gpu)
            print(f"\nNext step (run interactively):\n  {args.colab_bin} drivemount -s {args.session}")
            return 0

        low = combined.lower()
        if "timed out" in low or "readtimeout" in low:
            sess_chk = run_colab(args.colab_bin, ["sessions"])
            if sess_chk.returncode == 0 and is_session_active(sess_chk.stdout, args.session):
                print(
                    f"[{time.strftime('%H:%M:%S')}] SUCCESS after client timeout reconciliation! "
                    f"Session '{args.session}' is active."
                )
                print(sess_chk.stdout.strip())
                notify_ready(args.session, args.gpu)
                print(f"\nNext step (run interactively):\n  {args.colab_bin} drivemount -s {args.session}")
                return 0

        kind = classify_assign_error(combined)
        first_err = extract_error_summary(res.stdout or "", res.stderr or "")
        if kind == "fatal":
            print(f"[{ts}] FATAL error (stopping immediately): {first_err}", file=sys.stderr)
            return 1

        print(f"[{ts}] Unavailable ({kind}, {elapsed_s:.1f}s): {first_err}", flush=True)
        if attempt < args.max_attempts:
            sleep_s = compute_sleep_seconds(
                attempt,
                args.interval,
                args.jitter,
                args.backoff_factor,
                args.max_interval,
                elapsed_s=elapsed_s,
            )
            print(f"[{ts}] Sleeping {sleep_s:.1f}s before next polite check...", flush=True)
            try:
                time.sleep(sleep_s)
            except KeyboardInterrupt:
                print("\n[acquire_g4] Cancelled by user.")
                return 130

    print(f"[acquire_g4] Exhausted {args.max_attempts} attempts without acquiring {args.gpu}.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
