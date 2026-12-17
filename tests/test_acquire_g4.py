"""Unit tests for scripts/colab/acquire_g4.py guardrails and parsers."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


def _load_acquire():
    path = Path(__file__).resolve().parents[1] / "scripts" / "colab" / "acquire_g4.py"
    spec = importlib.util.spec_from_file_location("acquire_g4", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_parsers_and_error_classification() -> None:
    m = _load_acquire()
    assert m.parse_cu_balance("Current balance: 993.36 compute units\nUsage rate: 0.00/hr") == 993.36
    assert m.parse_cu_balance("unexpected") is None

    sess = "[csc4140-g4] m-s-abc | Hardware: G4 | Shape: Standard\n"
    assert m.is_session_active(sess, "csc4140-g4") is True
    assert m.is_session_active(sess, "csc4140-dl") is False

    assert m.classify_assign_error("Backend returned HTTP 503 while allocating G4") == "transient"
    assert m.classify_assign_error("HTTP 403 Forbidden") == "fatal"
    assert m.classify_assign_error("HTTP 412 Too Many Assignments") == "fatal"


def test_polite_guardrails_reject_aggressive_polling() -> None:
    m = _load_acquire()
    m.validate_args(
        interval=120.0,
        jitter=30.0,
        max_attempts=20,
        min_cu=50.0,
        backoff_factor=1.15,
        max_interval=300.0,
        request_timeout=90.0,
    )
    with pytest.raises(ValueError, match=">= 60s"):
        m.validate_args(interval=10.0, jitter=0.0, max_attempts=5, min_cu=50.0)
    with pytest.raises(ValueError, match="max-attempts"):
        m.validate_args(interval=120.0, jitter=0.0, max_attempts=200, min_cu=50.0)
    with pytest.raises(ValueError, match="backoff-factor"):
        m.validate_args(interval=120.0, jitter=0.0, max_attempts=5, min_cu=50.0, backoff_factor=0.9)
    with pytest.raises(ValueError, match="max-interval"):
        m.validate_args(interval=150.0, jitter=0.0, max_attempts=5, min_cu=50.0, max_interval=120.0)
    with pytest.raises(ValueError, match="request-timeout"):
        m.validate_args(interval=120.0, jitter=0.0, max_attempts=5, min_cu=50.0, request_timeout=15.0)


def test_compute_sleep_seconds_backoff_and_cap() -> None:
    m = _load_acquire()
    s1 = m.compute_sleep_seconds(1, 150.0, 30.0, 1.2, 300.0, rng_val=10.0)
    s2 = m.compute_sleep_seconds(2, 150.0, 30.0, 1.2, 300.0, rng_val=10.0)
    s10 = m.compute_sleep_seconds(10, 150.0, 30.0, 1.2, 300.0, rng_val=10.0)
    assert abs(s1 - 160.0) < 1e-6
    assert abs(s2 - 190.0) < 1e-6
    assert abs(s10 - 310.0) < 1e-6

    # Period deduction avoids wasting server wait (~30s) on top of interval while enforcing MIN_COOLDOWN_S
    s_deduct = m.compute_sleep_seconds(1, 60.0, 15.0, 1.0, 180.0, elapsed_s=30.0, rng_val=10.0)
    s_floor = m.compute_sleep_seconds(1, 60.0, 15.0, 1.0, 180.0, elapsed_s=80.0, rng_val=5.0)
    assert abs(s_deduct - 40.0) < 1e-6
    assert abs(s_floor - m.MIN_COOLDOWN_S) < 1e-6


def test_extract_error_summary_prefers_real_stderr() -> None:
    m = _load_acquire()
    err = m.extract_error_summary(
        "[colab] Creating session 'csc4140-g4'...\n",
        "[colab] Backend returned HTTP 503 while allocating G4.\nDetails...\n",
    )
    assert "HTTP 503" in err
    assert "Creating session" not in err
