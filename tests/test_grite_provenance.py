import json
from types import SimpleNamespace

import pytest

from simularity.ks import backend


def test_compiled_engine_matches_installed_pin(monkeypatch, tmp_path):
    revision = "a" * 40
    module = SimpleNamespace(grite_version="0.1.0", grite_revision=revision,
                             __file__=str(tmp_path / "ks" / "_native.pyd"))
    (tmp_path / "ks").mkdir()
    (tmp_path / "grite").mkdir()
    manifest = tmp_path / "grite" / "PIN.json"
    manifest.write_text(json.dumps({"schema_version": 1,
                                    "upstream": "https://github.com/AllHailSeizure/grite",
                                    "commit": revision}), encoding="utf-8")
    monkeypatch.setattr(backend, "native_module", lambda: module)
    assert backend.native_engine_provenance() == {
        "name": "GRITE", "version": "0.1.0", "revision": revision}
    module.grite_revision = "b" * 40
    with pytest.raises(RuntimeError, match="does not match"):
        backend.native_engine_provenance()
    module.grite_revision = "unknown"
    with pytest.raises(RuntimeError, match="no pinned"):
        backend.native_engine_provenance()
    module.grite_revision = revision
    manifest.unlink()
    with pytest.raises(RuntimeError, match="missing or invalid"):
        backend.native_engine_provenance()


def test_retrace_requires_exact_compiled_engine_identity():
    from simularity.manifest import retrace_verification

    old = {"backend": "cpp", "rtol": 1e-10, "atol": 1e-12,
           "provenance": {"package": "simularity", "version": "0.3.0",
                          "commit": "app-commit"}}
    assert retrace_verification(old, old) == "unverified"
    config = {**old, "provenance": {**old["provenance"],
                                   "grite": {"name": "GRITE", "version": "0.1.0",
                                             "revision": "a" * 40},
                                   "native": "1" * 64}}
    assert retrace_verification(config, config) == "verified"
    changed = {**config, "provenance": {**config["provenance"], "native": "2" * 64}}
    assert retrace_verification(config, changed) == "unverified"
    changed = {**config, "provenance": {**config["provenance"],
                                      "grite": {**config["provenance"]["grite"],
                                                "revision": "b" * 40}}}
    assert retrace_verification(config, changed) == "unverified"


@pytest.mark.parametrize("disc", [False, True])
def test_native_pixel_inspector_does_not_call_reference_history(tmp_path, monkeypatch, disc):
    pytest.importorskip("simularity.ks._native")
    import numpy as np
    from simularity.cli import main
    from simularity.manifest import load_archive
    from simularity.viewer import inspector

    output = tmp_path / "native"
    args = ["run", "--backend", "cpp", "--size", "4", "--workers", "1",
            "--output-dir", str(output)]
    if disc:
        args += ["--disc", "--theta", "60"]
    assert main(args) == 0
    archive = load_archive(output)
    target = archive.arrays["hit"] if disc else archive.arrays["ray_class"] == "escaped"
    assert np.any(target)
    row, column = np.argwhere(target)[0]

    def forbid(*args, **kwargs):
        raise AssertionError("native inspector must not re-solve with SciPy")

    monkeypatch.setattr(inspector, "_trace_history", forbid, raising=False)
    monkeypatch.setattr(inspector, "solve_ivp", forbid, raising=False)
    inspection = inspector.inspect_pixel(archive, (int(column), int(row)))
    assert inspection.metadata["ray_history"]["source"] == "GRITE"
    assert len(inspection.history.lam) > 1
    assert np.all(np.diff(inspection.history.lam) > 0)
    assert inspection.verification != "mismatch"
    if disc:
        assert inspection.hit
        assert inspection.history.r[-1] == pytest.approx(inspection.hit_r, abs=1e-7)
    else:
        assert inspection.metadata["ray_history"]["asymptotic_tail_not_sampled"]


def test_application_default_does_not_fall_back_to_reference(monkeypatch):
    from simularity.transfer import backend as transfer
    from simularity.sky import backend as sky
    monkeypatch.setattr(transfer, "native_available", lambda: False)
    monkeypatch.setattr(transfer, "native_grmhd_available", lambda: False)
    monkeypatch.setattr(sky, "native_available", lambda: False)
    for fn in (transfer.require_backend, transfer.resolve_grmhd_backend, sky.require_backend):
        with pytest.raises(ImportError):
            fn(None)


def test_native_backend_does_not_silently_dispatch_bl_reference():
    from simularity.ks.backend import trace_observer
    from simularity.ks.render import trace
    for fn in (trace_observer, trace):
        with pytest.raises(ValueError, match="Kerr-Schild"):
            fn(None, None, chart="boyer-lindquist", backend="cpp")


def test_public_solver_rejects_retired_reference_backend():
    from simularity.ks.backend import require_backend
    from simularity.transfer.backend import require_backend as transfer_backend
    from simularity.sky.backend import require_backend as sky_backend
    for fn in (require_backend, transfer_backend, sky_backend):
        with pytest.raises(ValueError, match="GRITE"):
            fn("python")
