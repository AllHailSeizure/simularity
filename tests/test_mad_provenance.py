"""Offline checks for pinned MAD fetch/provenance and the real FMKS header layout."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import pytest

from simularity.transfer.grmhd import mad_provenance as provenance
from simularity.transfer.grmhd.hdf5 import read_dump
from simularity.transfer.grmhd.mad import mad_jet_sheath_medium

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_mad_grmhd_sample.py"
SPEC = importlib.util.spec_from_file_location("fetch_mad_grmhd_sample", SCRIPT)
fetcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetcher)


def test_pinned_metadata_contract():
    meta = provenance.metadata()
    assert provenance.DOWNLOAD_URL == (
        "https://thz.astro.illinois.edu/v3_grmhd/MAD/a+0.94/288x128x128/torus.out0.05000.h5"
    )
    assert provenance.FILESIZE == 151038200
    assert provenance.SHA256 == "e0b94f018994edd884550cb92d45a9949b3fdeac333af87c2c8c070073df9be7"
    assert meta["sha256"] == provenance.SHA256
    assert meta["license"] == "CC BY 4.0"
    assert meta["doi"] == "10.3847/1538-4365/adaea6"
    assert "Dhruv" in meta["citation"]
    assert meta["grid"] == [288, 128, 128]
    assert meta["r_out_gm_c2"] == 1000.0
    assert meta["spin"] == 0.9375
    assert meta["coordinates"] == "FMKS"
    assert meta["time_gm_c3"] == pytest.approx(25000.0, abs=0.001)
    json.dumps(meta)


def test_fetcher_verifies_digest_and_does_not_trust_mutable_sidecar(tmp_path, monkeypatch):
    payload = b"offline verified file"
    sha = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(provenance, "FILESIZE", len(payload))
    monkeypatch.setattr(provenance, "SHA256", sha)
    calls = []

    def download(path):
        calls.append(path)
        path.write_bytes(payload)

    monkeypatch.setattr(fetcher, "_download", download)
    target = fetcher.fetch_sample(tmp_path)
    assert provenance.verify_sample(target)
    assert target.read_bytes() == payload
    assert len(calls) == 1
    sidecar = tmp_path / (provenance.FILENAME + ".provenance.json")
    assert json.loads(sidecar.read_text())["sha256"] == sha

    # A stale/forged sidecar cannot replace the authoritative source pin.
    bad = b"x" * len(payload)
    target.write_bytes(bad)
    sidecar.write_text(json.dumps({"sha256": hashlib.sha256(bad).hexdigest()}))
    assert not provenance.verify_sample(target)
    assert fetcher.fetch_sample(tmp_path) == target
    assert target.read_bytes() == payload
    assert len(calls) == 2
    assert fetcher.fetch_sample(tmp_path) == target
    assert len(calls) == 2

    # Interrupted or incorrect replacement must not destroy a valid cached copy.
    def tamper(path):
        path.write_bytes(bad)

    monkeypatch.setattr(fetcher, "_download", tamper)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        fetcher.fetch_sample(tmp_path, force=True)
    assert provenance.verify_sample(target)
    assert not list(tmp_path.glob("*.tmp"))


def _write_fmks_fixture(path, n=(4, 8, 4), *, r_out=1000.0, radial_edge=1000.0, spin=0.9375,
                        time=25000.000153341778):
    h5py = pytest.importorskip("h5py")
    start = (0.16993748338110734, 0.0, 0.0)
    dx = ((math.log(radial_edge) - start[0]) / n[0], 1.0 / n[1], 2.0 * math.pi / n[2])
    with h5py.File(path, "w") as h:
        header = h.create_group("header")
        header["n1"], header["n2"], header["n3"] = n
        header["gam"] = 1.333333
        header["metric"] = np.bytes_("FMKS")
        header["coordinates"] = np.bytes_("FMKS")
        header["type"] = np.bytes_("MAD")
        header["rho_min_geom"], header["u_min_geom"] = np.bytes_("1E-5"), np.bytes_("1E-7")
        header["bsq_over_rho_max"] = 100
        header["prim_names"] = np.array(["RHO", "UU", "U1", "U2", "U3", "B1", "B2", "B3"], dtype="S20")
        geom = header.create_group("geom")
        geom["startx1"], geom["startx2"], geom["startx3"] = start
        geom["dx1"], geom["dx2"], geom["dx3"] = dx
        for group_name in ("fmks", "mmks"):
            group = geom.create_group(group_name)
            group["a"] = spin
            group["hslope"] = 0.3
            group["mks_smooth"] = 0.5
            group["poly_alpha"] = 14.0
            group["poly_xt"] = 0.82
            group["r_in"] = 1.1852307523849355
            group["r_out"] = r_out
        header["t"] = time
        h["t"] = time
        primitive = np.array([1, 0.1, 0.2, 0, 0, 0.2, 0, 0], dtype=np.float32)
        h["prims"] = np.broadcast_to(primitive, n + (8,))
    return path


def test_kharma_fmks_layout_and_verified_grid_round_trip(tmp_path, monkeypatch):
    # Same fields, dtypes, chart parameters and radial edges as the real
    # KHARMA v3 snapshot, with a deliberately small offline primitive grid.
    n = (4, 8, 4)
    path = _write_fmks_fixture(tmp_path / "mad.h5", n)
    monkeypatch.setattr(provenance, "GRID", n)
    monkeypatch.setattr(provenance, "FILESIZE", path.stat().st_size)
    monkeypatch.setattr(provenance, "SHA256", provenance.sha256_file(path))
    dump = provenance.read_verified_sample(path)
    assert dump.primitives.shape == n + (8,)
    assert dump.coords.system == "fmks"
    assert dump.coords.a == 0.9375
    assert dump.r_out == 1000.0
    assert dump.time == pytest.approx(25000.0, abs=0.001)
    assert dump.primitives[1, 1, 1, 0] == 1.0
    medium = mad_jet_sheath_medium(path)
    assert medium.plasma.dump.r_out == 1000.0
    assert medium.plasma.dump.coords.system == "fmks"

    altered = tmp_path / "bad.h5"
    altered.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="SHA-256"):
        provenance.read_verified_sample(altered)
    with pytest.raises(ValueError, match="SHA-256"):
        mad_jet_sheath_medium(altered)


@pytest.mark.parametrize("change,match", [
    ({"r_out": 999.0}, "outer radius"),
    ({"radial_edge": 999.0}, "outer radius"),
    ({"spin": 0.5}, "spin"),
    ({"time": 20.0}, "time"),
])
def test_grid_validation_rejects_mislabelled_header(tmp_path, monkeypatch, change, match):
    n = (4, 8, 4)
    monkeypatch.setattr(provenance, "GRID", n)
    dump = read_dump(_write_fmks_fixture(tmp_path / "wrong.h5", n, **change))
    with pytest.raises(ValueError, match=match):
        provenance.validate_sample_grid(dump)
