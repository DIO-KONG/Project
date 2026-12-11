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
    m.validate_args(interval=120.0, jitter=30.0, max_attempts=20, min_cu=50.0)
    with pytest.raises(ValueError, match=">= 60s"):
        m.validate_args(interval=10.0, jitter=0.0, max_attempts=5, min_cu=50.0)
    with pytest.raises(ValueError, match="max-attempts"):
        m.validate_args(interval=120.0, jitter=0.0, max_attempts=200, min_cu=50.0)
