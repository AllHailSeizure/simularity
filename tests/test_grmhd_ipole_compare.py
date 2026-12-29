"""Offline fixtures for the external scalar radiative-transfer benchmark."""

from __future__ import annotations

import json

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from simularity.transfer.camera import TransferImage, impact_parameter_grid
from simularity.transfer.grmhd import ipole_compare as benchmark
from simularity.transfer.grmhd.benchmark import sample_dump_mks_benchmark


def _snapshot():
    return {"grid": [288, 128, 128], "metric": "mks", "time": 4501.677840911209,
            "spin": 0.9375}


def _ipole_fixture(path, *, expected_jy, snapshot=None):
    """An asymmetric, synthetic producer following the documented HDF layout."""
    spec = sample_dump_mks_benchmark()
    snapshot = _snapshot() if snapshot is None else snapshot
    size = expected_jy.shape[0]
    # Use known pinned-source constants, not the module's calibration routine.
    scale = (160.0 / (size*2.06265e11))**2 / 1e-23
    l_unit = (6.6742e-8 * 1.989e33 * 6.2e9) / 2.99792458e10**2
    distance = 3.085678e18 * 16.9e6
    with h5py.File(path, "w") as f:
        for key, val in {
            "header/githash": np.bytes_("v1.5-1-g7f7a482"),
            "header/freqcgs": 230e9, "header/dsource": distance,
            "header/units/L_unit": l_unit, "header/units/M_unit": 1.672e26,
            "header/t": snapshot["time"], "header/sigma_cut": 1.0,
            "header/camera/rcam": 1e4, "header/camera/thetacam": 163.0,
            "header/camera/phicam": 0.0, "header/camera/fovx_dsource": 160.0,
            "header/camera/fovy_dsource": 160.0, "header/camera/rotcam": 0.0,
            "header/camera/xoff": 0.01, "header/camera/yoff": 0.0,
            "header/electrons/type": 2, "header/electrons/rlow": 3.0,
            "header/electrons/rhigh": 3.0,
            "fluid_header/n1": snapshot["grid"][0],
            "fluid_header/n2": snapshot["grid"][1],
            "fluid_header/n3": snapshot["grid"][2],
            "fluid_header/metric": np.bytes_(snapshot["metric"]),
            "fluid_header/geom/mks/a": snapshot["spin"],
            "header/scale": scale, "Ftot_unpol": float(expected_jy.sum()),
        }.items():
            f[key] = val
        raw = np.empty((size, size), dtype=float)
        for i in range(size):
            for j in range(size):
                raw[i, j] = expected_jy[size - 1 - j, i] / scale
        f["unpol"] = raw


def test_command_pins_full_grid_and_cell_centers(tmp_path):
    cmd = benchmark.ipole_command(tmp_path/"ipole", tmp_path/"sample.h5",
                                  tmp_path/"ref.h5", size=160, eps=0.005)
    for option in ("-unpol", "--nx=160", "--ny=160", "--nx_min=160",
                   "--ny_min=160", "--xoff=0.01", "--yoff=0", "--eps=0.005",
                   "--sigma_cut=1.0", "--M_unit=1.672e+26",
                   "--dsource=16900000.0"):
        assert option in cmd
    with pytest.raises(ValueError, match="size"):
        benchmark.ipole_command("ipole", "dump.h5", "ref.h5", size=0, eps=0.01)


def test_reference_orientation_and_independent_flux_check(tmp_path):
    expected = np.array([[0.03, 0.01, 0.05], [0.02, 0.04, 0.06], [0.07, 0.09, 0.08]])
    path = tmp_path/"ref.h5"
    _ipole_fixture(path, expected_jy=expected)
    jy, metadata = benchmark.read_ipole_reference(path, size=3, snapshot=_snapshot())
    np.testing.assert_allclose(jy, expected, rtol=1e-15)
    assert metadata["flux_jy"] == pytest.approx(0.45)
    assert metadata["sha256"] == benchmark.provenance.sha256_file(path)


@pytest.mark.parametrize("key,bad", [
    ("header/githash", np.bytes_("v1.5-1-gdeadbee")),
    ("header/githash", np.bytes_("v1.5-1-g7f7a482-dirty")),
    ("header/t", 4505.0),
    ("header/camera/xoff", 0.0),
    ("header/camera/fovx_dsource", 159.0),
    ("header/units/M_unit", 1.6e26),
    ("header/scale", 2.0),
    ("fluid_header/geom/mks/a", 0.94),
    ("Ftot_unpol", 99.0),
])
def test_reference_rejects_mismatched_metadata(tmp_path,key,bad):
    path = tmp_path/"ref.h5"
    _ipole_fixture(path, expected_jy=np.ones((3,3)))
    with h5py.File(path,"r+") as f:
        del f[key]
        f[key] = bad
    with pytest.raises(ValueError):
        benchmark.read_ipole_reference(path,size=3,snapshot=_snapshot())


def test_reference_rejects_polarized_or_wrong_resolution(tmp_path):
    path = tmp_path/"ref.h5"
    _ipole_fixture(path, expected_jy=np.ones((3,3)))
    with pytest.raises(ValueError,match="resolution"):
        benchmark.read_ipole_reference(path,size=2,snapshot=_snapshot())
    with h5py.File(path,"r+") as f:
        f["pol"] = np.zeros((3,3,5))
    with pytest.raises(ValueError,match="-unpol"):
        benchmark.read_ipole_reference(path,size=3,snapshot=_snapshot())


def test_compare_preserves_flux_difference_not_only_morphology():
    ref = np.array([[1.0,2.0],[3.0,4.0]])
    metrics = benchmark.compare_images(2*ref,ref,fov_uas=160)
    assert metrics["relative_flux_error"] == pytest.approx(1.0)
    assert metrics["raw_nmse"] == pytest.approx(1.0)
    assert metrics["flux_normalized_morphology_nmse"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        benchmark.compare_images(np.zeros_like(ref),ref,fov_uas=160)


def test_invalid_dump_stops_preflight_before_external_run(tmp_path):
    dump = tmp_path/"wrong.h5"
    dump.write_bytes(b"not the published snapshot")
    with pytest.raises(ValueError,match="pinned archive"):
        benchmark.verify_snapshot(dump)


def test_cli_integration_with_synthetic_external_image(tmp_path,monkeypatch,capsys):
    """Mock the expensive traces only; exercise the actual CLI and HDF reader."""
    dump = tmp_path/"sample.h5"
    dump.write_bytes(b"fixture")
    binary = tmp_path/"ipole"
    binary.write_bytes(b"fixture executable")
    out = tmp_path/"run"
    snapshot = {**_snapshot(),"sha256":benchmark.provenance.sha256_file(dump)}
    monkeypatch.setattr(benchmark,"verify_snapshot",lambda path: snapshot)
    spec = sample_dump_mks_benchmark()
    ref = np.array([[0.03,0.01],[0.02,0.04]])

    def producer(command, **kwargs):
        assert "-unpol" in command
        assert "--xoff=0.01" in command
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        _ipole_fixture(out/"ipole.h5",expected_jy=ref)

    def renderer(path, **kwargs):
        assert kwargs["backend"] == "native" and kwargs["size"] == 2
        _,_,omega,_,_ = impact_parameter_grid(2,spec.fov_m(),spec.rcam_m)
        conversion = omega * (spec.rcam_m*spec.r_g_cm/spec.distance_cm)**2 / 1e-23
        intensity = ref/conversion
        return TransferImage(intensity,np.zeros_like(ref),omega,
                             ref.sum()*1e-23,ref.sum(),spec.rcam_m,
                             spec.fov_m(),spec.freq_hz)

    monkeypatch.setattr(benchmark.subprocess,"run",producer)
    monkeypatch.setattr(benchmark,"render_grmhd_230ghz",renderer)
    args=["--dump",str(dump),"--ipole",str(binary),"--output-dir",str(out),
          "--size","2","--ipole-eps","0.01","--backend","native"]
    assert benchmark.main([*args,"--prepare-only"]) == 0
    assert not out.exists()
    assert json.loads(capsys.readouterr().out)["status"] == "preflight_only"
    assert benchmark.main(args) == 0
    report=json.loads((out/"comparison.json").read_text())
    assert report["status"] == "measured_not_validated"
    assert report["comparison"]["relative_flux_error"] == pytest.approx(0,abs=1e-14)
    with np.load(out/"fields.npz") as fields:
        np.testing.assert_allclose(fields["simularity_jy"],ref,rtol=1e-14)
        np.testing.assert_allclose(fields["ipole_jy"],ref,rtol=1e-14)


def test_exact_archive_header_time_is_not_rounded_paper_time(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from simularity.instruments.eht import matched

    path = tmp_path / "header-fixture.h5"
    path.write_bytes(b"synthetic header fixture")
    monkeypatch.setattr(benchmark.provenance, "verify_sample", lambda p: True)
    dump = SimpleNamespace(
        n1=288, n2=128, n3=128,
        coords=SimpleNamespace(system="mks", a=0.9375, hslope=0.3),
        time=4501.677840911209, r_in=1.177705962309646, r_out=1000.0,
        gamma=1.444444, startx=(0.16356844652525657, 0.0, 0.0),
        dx=(0.023417315390475278, 0.0078125, 0.04908738521234052),
    )
    monkeypatch.setattr(benchmark, "read_dump", lambda p: dump)
    monkeypatch.setattr(matched, "read_dump", lambda p: dump)
    assert benchmark.verify_snapshot(path)["time"] == dump.time
    assert matched._snapshot(path)["header_time"] == dump.time
    # Do not relax the tolerance to encompass the paper's rounded number.
    dump.time = 4500.0
    with pytest.raises(ValueError, match="snapshot time"):
        benchmark.verify_snapshot(path)
    with pytest.raises(ValueError, match="snapshot header"):
        matched._snapshot(path)
