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
