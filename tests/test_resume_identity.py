"""M1_RESUME reuses a 512² frame only when its recorded identity still matches.

Run from the repository root::

    python3 -m pytest tests/test_resume_identity.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from simularity.bl.geodesic import suite
from simularity.bl.geodesic.configs import CONFIG_ORDER
from simularity.bl.geodesic.settings import LADDER


def _fake_image():
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    mask = np.zeros((512, 512), dtype=np.uint8)
    return {
        "rgb": rgb,
        "mask": mask,
        "unresolved": [],
        "n_captured": 0,
        "n_escaped": 512 * 512,
        "n_unresolved": 0,
        "max_h": 0.0,
        "max_k_rel": 0.0,
        "max_k_abs_dimless": 0.0,
        "n_steps": 1,
        "scipy": suite.SCIPY_VERSION,
        "rtol_effective": 1e-13,
        "core_seconds": 0.0,
    }


def _write_cache(directory: Path, name: str, rung: dict, identity: dict, marker: int = 0):
    stem = directory / f"{name}_{rung['name']}"
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    rgb[0, 0] = (marker, 0, 0)
    mask = np.zeros((512, 512), dtype=np.uint8)
    Image.fromarray(rgb, mode="RGB").save(stem.with_suffix(".png"))
    Image.fromarray(mask, mode="L").save(stem.with_name(stem.name + "_class.png"))
    meta = {
        "unresolved": [],
        "n_unresolved": 0,
        "n_steps": 1,
        "n_escaped": 512 * 512,
        **identity,
    }
    stem.with_suffix(".json").write_text(json.dumps(meta))


def _write_all_caches(directory: Path, marker: int = 7):
    for rung in LADDER:
        for name in CONFIG_ORDER:
            identity = suite._render_identity(name, rung)
            assert identity is not None
            _write_cache(directory, name, rung, identity, marker=marker)


def _run_resume(monkeypatch, directory: Path):
    calls = []

    def render(cfg, width, height, rtol, atol, workers=None):
        calls.append((cfg.name, rtol, atol))
        return _fake_image()

    monkeypatch.setattr(suite, "RENDERS", directory)
    monkeypatch.setattr(suite, "render_configuration", render)
    monkeypatch.setenv("M1_RESUME", "1")
    images = suite._renders(suite.Report())
    return calls, images


def test_resume_reuses_a_matching_cached_frame(tmp_path, monkeypatch):
    _write_all_caches(tmp_path, marker=7)
    calls, images = _run_resume(monkeypatch, tmp_path)
    assert calls == []
    assert len(images) == len(LADDER) * len(CONFIG_ORDER)
    assert int(images[("C3", "tight")]["rgb"][0, 0, 0]) == 7
    assert images[("C3", "tight")]["commit"] == suite._source_commit()
    assert images[("C3", "tight")]["tolerances"] == {
        "rtol_requested": suite.VALIDATION_RTOL,
        "atol": suite.VALIDATION_ATOL,
    }


@pytest.mark.parametrize(
    "mutate",
    [
        lambda meta: meta.__setitem__("commit", "other-commit"),
        lambda meta: meta.__setitem__("code", "other-code"),
        lambda meta: meta.__setitem__("config", "C9"),
        lambda meta: meta["configuration"].__setitem__("a", 0.1),
        lambda meta: meta.__setitem__("resolution", [256, 256]),
        lambda meta: meta["tolerances"].__setitem__("rtol_requested", 0.1),
        lambda meta: meta["tolerances"].__setitem__("atol", 0.1),
        lambda meta: meta.__setitem__("scipy", "0.0.0"),
        lambda meta: meta.pop("commit"),
        lambda meta: meta.pop("code"),
        lambda meta: meta.pop("config"),
        lambda meta: meta.pop("configuration"),
        lambda meta: meta.pop("resolution"),
        lambda meta: meta.pop("tolerances"),
        lambda meta: meta.pop("scipy"),
    ],
)
def test_resume_rerenders_when_identity_differs_or_is_missing(tmp_path, monkeypatch, mutate):
    _write_all_caches(tmp_path, marker=7)
    sidecar = tmp_path / "C3_tight.json"
    meta = json.loads(sidecar.read_text())
    mutate(meta)
    sidecar.write_text(json.dumps(meta))
    calls, images = _run_resume(monkeypatch, tmp_path)
    assert calls == [("C3", suite.VALIDATION_RTOL, suite.VALIDATION_ATOL)]
    # The rerender replaced the cached marker. Every other frame was reused.
    assert int(images[("C3", "tight")]["rgb"][0, 0, 0]) == 0
    assert int(images[("C4", "tight")]["rgb"][0, 0, 0]) == 7
    rewritten = json.loads(sidecar.read_text())
    expected = suite._render_identity("C3", next(rung for rung in LADDER if rung["name"] == "tight"))
    for key, value in expected.items():
        assert rewritten[key] == value
