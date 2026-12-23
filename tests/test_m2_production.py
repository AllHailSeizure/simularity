"""Provenance, export resume, and the frozen 17-view M2 production table."""

from __future__ import annotations

import json
import subprocess
from math import pi
from pathlib import Path

import numpy as np
import pytest

from m1.render_identity import cache_provenance, source_commit
from m2.configs import M2_FOV, M2_VIEWS, VIEW_ORDER, configuration_record, view_by_name
from m2.observer import Event, Observer
from m2 import render
from m3.benchmark import M2_VIEWS as BENCHMARK_VIEWS


def test_source_commit_matches_this_checkout():
    commit = source_commit()
    expected = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert commit == expected


def test_source_commit_is_none_outside_a_checkout(tmp_path):
    assert source_commit(tmp_path) is None
    provenance = cache_provenance(tmp_path)
    assert provenance["commit"] is None
    assert provenance["version"]
    assert provenance["code"]


def test_source_commit_ignores_unrelated_parent_git(tmp_path):
    subprocess.check_call(["git", "init"], cwd=tmp_path, stdout=subprocess.DEVNULL)
    subprocess.check_call(["git", "config", "user.email", "test@example.com"], cwd=tmp_path)
    subprocess.check_call(["git", "config", "user.name", "Test"], cwd=tmp_path)
    (tmp_path / "README").write_text("unrelated\n")
    subprocess.check_call(["git", "add", "README"], cwd=tmp_path)
    subprocess.check_call(
        ["git", "commit", "-m", "unrelated"],
        cwd=tmp_path,
        stdout=subprocess.DEVNULL,
    )
    parent = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    installed = tmp_path / "site-packages"
    installed.mkdir()
    (installed / "m1").mkdir()
    assert source_commit(installed) is None
    assert source_commit(installed) != parent
    nested = Path(__file__).resolve().parents[1] / "build" / "provenance-nested"
    nested.mkdir(parents=True, exist_ok=True)
    assert source_commit(nested) is None


def test_export_resume_without_git_commit_renders_once(tmp_path, monkeypatch):
    monkeypatch.setattr("m1.render_identity.source_commit", lambda root=None: None)
    observer = Observer(Event(0, 0, 10), "boost", [0.2, 0, 0])
    calls = []
    real_render = render.render

    def wrapped(*args, **kwargs):
        calls.append((kwargs.get("rtol"), kwargs.get("atol")))
        return real_render(*args, **kwargs)

    monkeypatch.setattr(render, "render", wrapped)
    first = render.export(tmp_path, observer, 3, pi / 2, resume=True)
    second = render.export(tmp_path, observer, 3, pi / 2, resume=True)
    assert len(calls) == 1
    np.testing.assert_array_equal(first["rgb"], second["rgb"])
    identity = json.loads((tmp_path / "metadata.json").read_text())["identity"]
    assert identity["commit"] is None
    assert identity["version"]
    assert identity["code"]
    render.export(tmp_path, observer, 3, pi / 2, resume=True, rtol=1e-10)
    assert len(calls) == 2


def test_export_resume_rerenders_when_code_digest_changes(tmp_path, monkeypatch):
    observer = Observer(Event(0, 0, 10), "boost", [0.2, 0, 0])
    render.export(tmp_path, observer, 3, pi / 2, resume=True)
    calls = []
    real_render = render.render

    def wrapped(*args, **kwargs):
        calls.append(1)
        return real_render(*args, **kwargs)

    monkeypatch.setattr(render, "render", wrapped)
    monkeypatch.setattr(
        "m1.render_identity.code_identity",
        lambda root=None: "changed-code-digest",
    )
    render.export(tmp_path, observer, 3, pi / 2, resume=True)
    assert calls == [1]


def test_frozen_seventeen_view_table():
    record = configuration_record()
    assert record["n_views"] == 17
    assert record["fov_deg"] == 100.0
    assert VIEW_ORDER == tuple(view["name"] for view in M2_VIEWS)
    assert [view["name"] for view in BENCHMARK_VIEWS] == list(VIEW_ORDER)
    assert {"D0", "D1", "D_flat_longitudinal"} <= set(VIEW_ORDER)
    assert {"D5_outward", "D10_outward", "D11_outward", "D_off_equatorial"} <= set(VIEW_ORDER)
    assert M2_FOV == pytest.approx(record["views"][0]["fov"])
    d4 = view_by_name("D4")
    assert d4["r"] == 6.0 and d4["a"] == 0.0
    assert "marginally stable" in d4["stability"]
    d1 = next(view for view in record["views"] if view["name"] == "D1")
    assert d1["beta"] == [0.8, 0.0, 0.0]
    assert d1["optical_axis"] == "-e_(r)"
    outward = next(view for view in record["views"] if view["name"] == "D10_outward")
    assert outward["optical_axis"] == "+e_(r)"
    assert "180°" in outward["yaw"]
    off = next(view for view in record["views"] if view["name"] == "D_off_equatorial")
    assert off["theta_o_deg"] == pytest.approx(60.0)
    for view in record["views"]:
        assert view["charge"] == 0.0
        assert view["observer"]
        assert view["optical_axis"]
        assert view["image_axes"]
        assert view["boost_relative_to_camera"]
        assert view["stability"]
        assert view["fov_clipping"]
        assert view["theta_o"]
        assert "r" in view


def test_m3_export_resume_without_git_commit_renders_once(tmp_path, monkeypatch):
    from m3.camera import CartesianObserver
    from m3.render import export, render as m3_render

    monkeypatch.setattr("m1.render_identity.source_commit", lambda root=None: None)
    camera = CartesianObserver.from_bl(Event(0, 0, 10), "zamo")
    calls = []
    real_render = m3_render

    def wrapped(*args, **kwargs):
        calls.append(1)
        return real_render(*args, **kwargs)

    monkeypatch.setattr("m3.render.render", wrapped)
    export(tmp_path, camera, 3, pi / 2, backend="python", resume=True)
    export(tmp_path, camera, 3, pi / 2, backend="python", resume=True)
    assert calls == [1]
    export(tmp_path, camera, 3, pi / 2, backend="python", resume=True, rtol=1e-10)
    assert calls == [1, 1]


def _stub_production_payload() -> dict:
    return {
        "hardware": {
            "cpu": "test",
            "logical_cores": 1,
            "workers": 1,
            "os": "test",
            "python": "3",
            "backend": "cpp",
            "provenance": {"version": "0.2.0", "commit": None, "code": "digest"},
        },
        "issue_18": {"passed": True, "checks": {}},
        "passes": {},
        "totals": {
            "wall_seconds": 0.0,
            "core_seconds": 0.0,
            "wall_hours": 0.0,
            "core_hours": 0.0,
        },
    }


def test_installed_package_writes_outputs_outside_site_packages(tmp_path, monkeypatch):
    """Wheel regeneration must not write renders, reports, or logs into site-packages."""
    from m2 import production

    install = tmp_path / "site-packages"
    install.mkdir()
    work = tmp_path / "work"
    work.mkdir()
    explicit = tmp_path / "elsewhere"
    monkeypatch.setattr(production, "package_location", lambda: install)
    monkeypatch.chdir(work)

    assert production.default_output_root() == work.resolve()
    folder = production.frame_directory(1024, "D0", "cheap")
    assert folder == work.resolve() / "renders" / "m2" / "1024" / "D0_cheap"
    assert install not in folder.parents

    production.write_reports(_stub_production_payload())
    assert (work / "reports" / "m2_production.json").is_file()
    assert (work / "reports" / "m2_production.md").is_file()
    assert (work / "logs" / "m2_production.json").is_file()
    assert not (install / "renders").exists()
    assert not (install / "reports").exists()
    assert not (install / "logs").exists()

    production.write_reports(_stub_production_payload(), root=explicit)
    assert production.frame_directory(512, "D1", "tight", root=explicit) == (
        explicit.resolve() / "renders" / "m2" / "512" / "D1_tight"
    )
    assert (explicit / "reports" / "m2_production.json").is_file()
    assert (explicit / "logs" / "m2_production.json").is_file()
    assert not (install / "renders").exists()


def test_cli_output_dir_selects_writable_root(tmp_path, monkeypatch):
    from m2 import production

    seen = {}

    def fake_run(**kwargs):
        seen.update(kwargs)
        return {"issue_18": {"passed": True}, "passes": {}}

    monkeypatch.setattr(production, "run_production", fake_run)
    assert production.main(["--fields-only", "--output-dir", str(tmp_path)]) == 0
    assert seen["root"] == tmp_path


def test_checkout_output_root_is_repository_root():
    from m2 import production

    repo = Path(__file__).resolve().parents[1]
    assert production.default_output_root() == repo
    assert production.frame_directory(1024, "D0", "cheap") == (
        repo / "renders" / "m2" / "1024" / "D0_cheap"
    )
