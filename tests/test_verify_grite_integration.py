"""Check harness guardrails; actual isolated executable/wheel run is separate."""
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location("integration_check", Path(__file__).resolve().parents[1] / "scripts" / "verify_grite_integration.py")
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def test_harness_rejects_stale_or_unidentified_engine():
    rev = "a" * 40
    engine = {"name": "GRITE", "version": "0.1.0", "revision": rev}
    payload = {"engine": "GRITE", "engine_version": "0.1.0", "engine_revision": rev}
    check.assert_identity(payload, engine, rev)
    for candidate in ({**payload, "engine_revision": "unknown"},
                      {**payload, "engine_revision": "b" * 40},
                      {**payload, "engine_version": "0.2.0"}):
        with pytest.raises(ValueError, match="must match"):
            check.assert_identity(candidate, engine, rev)


def test_harness_does_not_mask_zero_or_tiny_disagreements():
    assert check.compare_array([0., 1e-40], [0., 1e-40], label="raw")["max_abs"] == 0.
    with pytest.raises(ValueError, match="mismatch"):
        check.compare_array([0., 1e-40], [1e-99, 1e-40], label="raw")
    with pytest.raises(ValueError, match="mismatch"):
        check.compare_array([1e-40], [2e-40], label="raw")
