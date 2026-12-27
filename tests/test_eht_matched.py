"""Offline matched-observable controls, without claiming snapshot verification."""

import json
from pathlib import Path

import numpy as np
import pytest

from simularity.instruments.eht import matched
from simularity.instruments.eht.data import read_visibility_csv
from simularity.transfer.camera import TransferImage, calibrate_transfer_image


def _fake_raw(spec, size, amplitude):
    # Deliberately lopsided map to expose orientation / normalization errors.
    intensity = np.zeros((size, size))
    intensity[0, -1] = amplitude
    intensity[-1, 0] = amplitude * 0.4
    omega = np.full_like(intensity, (spec.fov_m() / size / spec.rcam_m)**2)
    return TransferImage(intensity, np.zeros_like(intensity), omega, 0, 0,
                         spec.rcam_m, spec.fov_m(), spec.freq_hz)


def test_matched_workflow(monkeypatch, tmp_path):
    spec = matched.sample_dump_mks_benchmark()
    dump = tmp_path / "fixture.h5"
    dump.write_bytes(b"synthetic test, not the pinned snapshot")
    digest = matched.provenance.sha256_file(dump)
    snapshot = {"sha256": digest, "header_spin": spec.spin}
    monkeypatch.setattr(matched, "_snapshot", lambda path: snapshot)
    fixture = Path(__file__).parent / "fixtures" / "eht" / "april11_lo_scan.csv"
    monkeypatch.setattr(matched, "load_observed", lambda directory: read_visibility_csv(fixture))
    monkeypatch.setattr(matched, "hardware_record", lambda *args: {})
    calls = {}
    def grmhd(path, **kwargs):
        calls["grmhd"] = kwargs
        return _fake_raw(spec, kwargs["size"], 1e-4)
    def riaf(**kwargs):
        calls["riaf"] = kwargs
        return calibrate_transfer_image(
            _fake_raw(spec, kwargs["size"], 2e-4), r_g_cm=spec.r_g_cm,
            distance_cm=spec.distance_cm, geometric_mass=1.0, mass_msun=spec.mass_msun,
        )
    monkeypatch.setattr(matched, "render_grmhd_230ghz", grmhd)
    monkeypatch.setattr(matched, "render_riaf_230ghz", riaf)
    out = tmp_path / "run"
    args = ["--dump", str(dump), "--eht-dir", str(tmp_path), "--output-dir",
            str(out), "--size", "8", "--backend", "python", "--workers", "1",
            "--rtol", "1e-7", "--atol", "1e-9"]
    assert matched.main(args) == 0
    for field in ("size", "workers", "rtol", "atol", "tau_cut", "backend"):
        assert calls["grmhd"][field] == calls["riaf"][field]
    assert calls["riaf"]["spin"] == spec.spin
    assert calls["riaf"]["fov_m"] == spec.fov_m()
    assert calls["riaf"]["camera_radius"] == spec.rcam_m
    assert calls["riaf"]["inclination_deg"] == spec.thetacam_deg
    assert calls["riaf"]["distance_cm"] == spec.distance_cm
    assert calls["riaf"]["mass_msun"] == spec.mass_msun
    assert calls["riaf"]["nu_obs_hz"] == spec.freq_hz
    result = json.loads((out / "comparison.json").read_text())
    assert result["status"] == "measured_not_validated"
    assert result["riaf"]["raw_flux_jy"] == pytest.approx(2*result["grmhd"]["raw_flux_jy"])
    for model in ("grmhd", "riaf"):
        assert result[model]["compact_flux_jy"] == pytest.approx(0.5)
        assert result[model]["diagnostics"]["amplitude"]["inter_site"]["count"] > 0
        assert (out / model / "raw_brightness_temperature.png").exists()
        assert (out / model / "compact_flux_beam_preview.png").exists()
    with np.load(out / "grmhd/fields.npz") as g, np.load(out / "riaf/fields.npz") as r:
        assert r["raw_jy_per_pixel"] == pytest.approx(2*g["raw_jy_per_pixel"])
        assert r["compact_jy_per_pixel"] == pytest.approx(g["compact_jy_per_pixel"])
        assert r["visibility_jy"] == pytest.approx(g["visibility_jy"])
        assert g["raw_jy_per_pixel"][0, -1] > g["raw_jy_per_pixel"][-1, 0]
        # Beam preview must differ from the Fourier source samples.
        assert not np.array_equal(g["compact_beam_temperature_rj"],
                                  g["raw_brightness_temperature_rj"])
    with pytest.raises(SystemExit):
        matched.main(args)  # no reuse of an existing directory


def test_wrong_dump_fails_before_render(tmp_path):
    path = tmp_path / "bad.h5"
    path.write_bytes(b"not the pinned file")
    with pytest.raises(ValueError, match="pinned SANE"):
        matched.main(["--dump", str(path), "--eht-dir", str(tmp_path),
                      "--output-dir", str(tmp_path / "run"), "--size", "8",
                      "--backend", "python"])
    assert not (tmp_path / "run").exists()
