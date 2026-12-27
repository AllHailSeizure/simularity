"""Analytic Fourier visibilities, closure phases and the EHT fixture."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.special import jn_zeros

from simularity.instruments.eht.beam import convolve_circular_gaussian, uas_to_radians
from simularity.instruments.eht.closure import (
    apply_station_phases,
    closure_phase,
    triangle_closure_phases,
    wrap_phase,
)
from simularity.instruments.eht.data import read_visibility_csv
from simularity.instruments.eht import provenance
from simularity.instruments.eht.visibility import (
    analytic_ring_visibility,
    image_grid_from_arrays,
    ring_null_baselines_lambda,
    sample_visibility,
    sample_visibility_glambda,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "eht"
FIXTURE_CSV = FIXTURE_DIR / provenance.FIXTURE_FILENAME
FIXTURE_META = FIXTURE_DIR / "fixture_provenance.json"

RING_SIZE = 129
RING_PIXEL_UAS = 0.5
RING_RADIUS_UAS = 20.0
RING_FLUX_JY = 0.6


def _uas_grid(size: int, pixel_uas: float):
    return image_grid_from_arrays(
        np.zeros((size, size), dtype=float),
        pixel_rad=uas_to_radians(pixel_uas),
    )


def _thin_ring(size: int = RING_SIZE, radius_uas: float = RING_RADIUS_UAS, flux_jy: float = RING_FLUX_JY):
    pixel_rad = uas_to_radians(RING_PIXEL_UAS)
    radius_rad = uas_to_radians(radius_uas)
    grid = image_grid_from_arrays(np.zeros((size, size)), pixel_rad=pixel_rad)
    xx, yy = np.meshgrid(grid.x_rad, grid.y_rad)
    radius = np.hypot(xx, yy)
    mask = np.abs(radius - radius_rad) <= 0.5 * pixel_rad
    flux = np.zeros((size, size), dtype=float)
    flux[mask] = flux_jy / float(np.count_nonzero(mask))
    return image_grid_from_arrays(flux, pixel_rad=pixel_rad), radius_rad


def _doppler_crescent(size: int = RING_SIZE):
    grid, radius_rad = _thin_ring(size=size)
    xx, yy = np.meshgrid(grid.x_rad, grid.y_rad)
    # Approaching side brighter on +x; receding side suppressed.
    weight = 1.0 + 0.65 * (xx / max(radius_rad, 1.0e-30))
    flux = np.clip(grid.flux_jy * weight, 0.0, None)
    flux *= RING_FLUX_JY / float(np.sum(flux))
    return image_grid_from_arrays(flux, pixel_rad=grid.pixel_rad)


def test_zero_spacing_equals_total_flux():
    rng = np.random.default_rng(20261225)
    flux = rng.random((17, 17))
    grid = image_grid_from_arrays(flux, pixel_rad=uas_to_radians(1.0))
    visibility = sample_visibility(grid, 0.0, 0.0)
    assert visibility.shape == (1,)
    assert visibility[0].real == pytest.approx(grid.total_flux_jy, abs=1.0e-14)
    assert visibility[0].imag == pytest.approx(0.0, abs=1.0e-14)


def test_thin_ring_follows_bessel_j0_and_nulls():
    grid, radius_rad = _thin_ring()
    nulls = ring_null_baselines_lambda(radius_rad, n_nulls=2)
    zeros = jn_zeros(0, 2)
    assert zeros[0] == pytest.approx(2.4048255577, rel=1.0e-10)
    uv = np.linspace(0.0, 1.15 * nulls[1], 80)
    sampled = np.abs(sample_visibility(grid, uv, np.zeros_like(uv)))
    analytic = np.abs(analytic_ring_visibility(grid.total_flux_jy, radius_rad, uv))
    # Discrete rings recover the Bessel envelope away from the pixel Nyquist.
    assert sampled[0] == pytest.approx(grid.total_flux_jy, rel=1.0e-12)
    corr = np.corrcoef(sampled, analytic)[0, 1]
    assert corr > 0.98
    # First and second nulls: amplitude minima near the analytic baselines.
    def _nearest_minimum(target):
        window = (uv > 0.75 * target) & (uv < 1.25 * target)
        index = np.argmin(sampled[window])
        return float(uv[window][index])

    first = _nearest_minimum(nulls[0])
    second = _nearest_minimum(nulls[1])
    assert first == pytest.approx(nulls[0], rel=0.08)
    assert second == pytest.approx(nulls[1], rel=0.08)
    assert sampled[np.argmin(np.abs(uv - first))] < 0.15 * grid.total_flux_jy
    assert sampled[np.argmin(np.abs(uv - second))] < 0.15 * grid.total_flux_jy


def test_point_symmetric_ring_has_vanishing_closure_phases():
    grid, _radius = _thin_ring()
    stations = {
        "AA": (1.2e9, 0.4e9),
        "AZ": (-0.8e9, 1.5e9),
        "LM": (2.1e9, -1.1e9),
    }
    vis = {}
    names = list(stations)
    for i, station_i in enumerate(names):
        for station_j in names[i + 1 :]:
            u = stations[station_j][0] - stations[station_i][0]
            v = stations[station_j][1] - stations[station_i][1]
            vis[(station_i, station_j)] = complex(sample_visibility(grid, u, v)[0])
            vis[(station_j, station_i)] = np.conjugate(vis[(station_i, station_j)])
    phase = closure_phase(vis[("AA", "AZ")], vis[("AZ", "LM")], vis[("LM", "AA")])
    wrapped = wrap_phase(phase)
    assert min(abs(wrapped), abs(abs(wrapped) - math.pi)) < 1.0e-8


def test_doppler_crescent_has_nonzero_closure_phase():
    grid = _doppler_crescent()
    stations = {
        "AA": (1.2e9, 0.4e9),
        "AZ": (-0.8e9, 1.5e9),
        "LM": (2.1e9, -1.1e9),
    }
    vis = {}
    names = list(stations)
    for i, station_i in enumerate(names):
        for station_j in names[i + 1 :]:
            u = stations[station_j][0] - stations[station_i][0]
            v = stations[station_j][1] - stations[station_i][1]
            vis[(station_i, station_j)] = complex(sample_visibility(grid, u, v)[0])
            vis[(station_j, station_i)] = np.conjugate(vis[(station_i, station_j)])
    phase = closure_phase(vis[("AA", "AZ")], vis[("AZ", "LM")], vis[("LM", "AA")])
    assert abs(wrap_phase(phase)) > 0.05


def test_closure_phase_invariant_under_station_phase_errors():
    rng = np.random.default_rng(7)
    vis = {
        ("AA", "AZ"): 0.3 * np.exp(1j * 0.4),
        ("AZ", "LM"): 0.2 * np.exp(-1j * 1.1),
        ("LM", "AA"): 0.25 * np.exp(1j * 0.7),
    }
    vis[("AZ", "AA")] = np.conjugate(vis[("AA", "AZ")])
    vis[("LM", "AZ")] = np.conjugate(vis[("AZ", "LM")])
    vis[("AA", "LM")] = np.conjugate(vis[("LM", "AA")])
    original = closure_phase(vis[("AA", "AZ")], vis[("AZ", "LM")], vis[("LM", "AA")])
    phases = {station: float(rng.uniform(-math.pi, math.pi)) for station in ("AA", "AZ", "LM")}
    corrupted = apply_station_phases(vis, phases)
    recovered = closure_phase(
        corrupted[("AA", "AZ")], corrupted[("AZ", "LM")], corrupted[("LM", "AA")]
    )
    assert wrap_phase(recovered) == pytest.approx(wrap_phase(original), abs=1.0e-14)


def test_glambda_sampler_matches_wavelength_baselines():
    grid, _ = _thin_ring(size=65)
    vis_lambda = sample_visibility(grid, 3.4e9, -1.1e9)
    vis_g = sample_visibility_glambda(grid, 3.4, -1.1)
    assert vis_g[0] == pytest.approx(vis_lambda[0], rel=1.0e-12, abs=1.0e-14)


def test_nominal_beam_preserves_flux_and_smooths_peak():
    grid, _ = _thin_ring()
    pixel = grid.pixel_rad
    blurred = convolve_circular_gaussian(
        grid.flux_jy, fwhm_rad=uas_to_radians(20.0), pixel_rad=pixel
    )
    assert blurred.shape == grid.flux_jy.shape
    assert np.all(np.isfinite(blurred))
    assert float(np.max(blurred)) < float(np.max(grid.flux_jy))
    assert float(np.sum(blurred)) > 0.5 * grid.total_flux_jy


def test_pinned_products_complete():
    for band in ("lo", "hi"):
        filename = provenance.product_filename(band)
        assert filename.startswith("SR1_M87_2017_101_")
        checksum = provenance.product_sha256(band)
        assert len(checksum) == 64
        int(checksum, 16)
        url = provenance.product_url(band)
        assert provenance.RELEASE_COMMIT in url
        assert filename in url


def test_unknown_band_rejected():
    with pytest.raises(ValueError, match="unknown EHT band"):
        provenance.product_url("mid")


def test_fixture_is_real_verified_scan():
    meta = json.loads(FIXTURE_META.read_text(encoding="utf-8"))
    payload = FIXTURE_CSV.read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    assert digest == meta["fixture_sha256"]
    assert digest == provenance.FIXTURE_SHA256
    assert meta["source_sha256"] == provenance.product_sha256("lo")
    table = read_visibility_csv(FIXTURE_CSV)
    assert table.source == "M87"
    assert table.mjd == provenance.MJD
    assert table.frequency_ghz == pytest.approx(227.0707)
    assert set(table.stations) <= set(provenance.STATIONS)
    assert len(table) == 21
    assert all(record.time_utc == provenance.FIXTURE_SCAN_UTC for record in table.records)
    assert all(record.amplitude_jy > 0.0 for record in table.records)
    triangles = triangle_closure_phases(table.records)
    assert triangles
    phases = [row["closure_phase_rad"] for row in triangles]
    assert all(-math.pi < phase <= math.pi or phase == pytest.approx(-math.pi) for phase in phases)
    # Intra-site ALMA-APEX amplitude is the compact+large-scale ~1.2 Jy point.
    intra = [record for record in table.records if {record.station_1, record.station_2} == {"AA", "AP"}]
    assert intra
    assert intra[0].amplitude_jy == pytest.approx(1.2, abs=0.05)


def test_amplitude_populations_preserve_rows_and_sse():
    from simularity.instruments.eht.data import VisibilityRecord
    from simularity.instruments.eht.diagnostics import amplitude_diagnostics

    records = [
        VisibilityRecord("0", "AP", "AA", 0, 0, 1.3, 0, 0.01),
        VisibilityRecord("1", "JC", "SM", 0, 0, 1.1, 0, 0.01),
        VisibilityRecord("1", "AA", "LM", 1e9, 0, 0.1, 0, 0.01),
        VisibilityRecord("2", "LM", "AA", -1e9, 0, 0.3, 0, 0.01),
    ]
    residuals = amplitude_diagnostics(records, [0.5, 0.5, 0.2j, 0.2j])
    assert residuals["intra_site"]["count"] == 2
    assert residuals["inter_site"]["count"] == 2
    assert residuals["intra_site"]["sse_jy2"] == pytest.approx(1.0)
    assert residuals["inter_site"]["sse_jy2"] == pytest.approx(0.02)
    assert residuals["all"]["sse_jy2"] == pytest.approx(1.02)
    assert residuals["all"]["rms_jy"] == pytest.approx(math.sqrt(1.02 / 4))
    assert residuals["baselines"]["AA-LM"]["count"] == 2
    assert set(residuals["baselines"]) == {"AA-AP", "AA-LM", "JC-SM"}
    only_intra = amplitude_diagnostics(records[:2], [0.5, 0.5])
    assert only_intra["inter_site"]["rms_jy"] is None
    with pytest.raises(ValueError, match="per observed row"):
        amplitude_diagnostics(records, [0.5])


def test_closure_flags_thermal_errors_and_undefined_phase():
    from simularity.instruments.eht.data import VisibilityRecord
    from simularity.instruments.eht.diagnostics import closure_diagnostics

    records = [
        VisibilityRecord("1", "AA", "AP", 0, 0, 1.0, 0, 0.1),
        VisibilityRecord("1", "AP", "LM", 2e9, 0, 0.1, 0, 0.1),
        VisibilityRecord("1", "LM", "AA", -2e9, 0, 1.0, 0, 0.1),
        VisibilityRecord("2", "AA", "AZ", 1e9, 0, 1.0, -170, 0.1),
        VisibilityRecord("2", "AZ", "LM", 1e9, 0, 1.0, 0, 0.1),
        VisibilityRecord("2", "LM", "AA", -2e9, 0, 1.0, 0, 0.1),
    ]
    model = [1, 1, 1, np.exp(1j * math.radians(170)), 1, 1]
    result = closure_diagnostics(records, model)
    assert result["n_timestamps"] == 2
    assert result["populations"]["all"]["triangle_count"] == 2
    assert result["populations"]["both_flags"]["triangle_count"] == 1
    assert result["populations"]["neither_flag"]["triangle_count"] == 1
    weak, good = result["rows"]
    assert weak["contains_weak_baseline"]
    assert weak["thermal_sigma_deg_approx"] is None
    assert good["thermal_sigma_deg_approx"] == pytest.approx(math.degrees(math.sqrt(0.03)))
    assert good["residual_deg"] == pytest.approx(-20.0)
    assert result["nontrivial_triangles"]["AA-AZ-LM"]["count"] == 1
    zero = closure_diagnostics(records, [1, 1, 1, 0, 1, 1])
    assert zero["populations"]["all"]["triangle_count"] == 2
    assert zero["populations"]["all"]["count"] == 1
    assert zero["rows"][1]["residual_deg"] is None
    with pytest.raises(ValueError, match="duplicate"):
        closure_diagnostics(records + records[:1], model + model[:1])


def test_eht_diagnostic_bundle_keeps_exact_model_samples(tmp_path):
    import csv
    from PIL import Image
    from simularity.instruments.eht.diagnostics import write_comparison_bundle

    table = read_visibility_csv(FIXTURE_CSV)
    model = np.asarray([record.visibility * 0.4123456789012 for record in table.records])
    result = write_comparison_bundle(tmp_path, table.records, model)
    amplitude = result["amplitude"]
    assert amplitude["all"]["count"] == len(table)
    assert amplitude["intra_site"]["count"] == 2
    assert amplitude["all"]["sse_jy2"] == pytest.approx(
        amplitude["intra_site"]["sse_jy2"] + amplitude["inter_site"]["sse_jy2"]
    )
    with (tmp_path / "visibility_samples.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    recovered = [complex(float(row["model_real_jy"]), float(row["model_imag_jy"])) for row in rows]
    assert np.array_equal(model, recovered)
    phases = json.loads((tmp_path / "closure_samples.json").read_text())
    assert len(phases) == result["closure"]["populations"]["all"]["triangle_count"]
    assert json.loads((tmp_path / "comparison_summary.json").read_text()) == result
    with Image.open(tmp_path / "visibility_amplitudes.png") as image:
        assert image.size == (1200, 800)
    for name in result["plotted_nontrivial_triangles"]:
        with Image.open(tmp_path / f"closure_{name}.png") as image:
            assert image.size == (1200, 800)


def _calibrated_control(mass, intensity):
    from simularity.transfer.camera import TransferImage, calibrate_transfer_image

    return calibrate_transfer_image(
        TransferImage(intensity, np.zeros_like(intensity), np.ones_like(intensity),
                      0., 0., 1000. * mass, 40. * mass, 230e9),
        r_g_cm=1e15, distance_cm=1e26, geometric_mass=mass, mass_msun=1e9,
    )


def test_calibrated_grid_invariant_under_geometric_mass_scaling():
    from simularity.instruments.eht.visibility import sky_coords_from_calibrated
    from simularity.instruments.eht.beam import gaussian_beam_sigma_pixels

    intensity = np.array([[1., 2.], [3., 10.]]) * 1e-18
    a, b = [sky_coords_from_calibrated(_calibrated_control(m, intensity))
            for m in (1., 2.)]
    assert a.fov_rad == pytest.approx(40. * 1e15 / 1e26, rel=1e-14, abs=0)
    assert b.fov_rad == pytest.approx(a.fov_rad, rel=1e-14, abs=0)
    np.testing.assert_allclose(b.x_rad, a.x_rad, atol=0, rtol=1e-14)
    np.testing.assert_allclose(b.y_rad, a.y_rad, atol=0, rtol=1e-14)
    np.testing.assert_allclose(a.flux_jy, b.flux_jy, atol=0, rtol=1e-14)
    assert gaussian_beam_sigma_pixels(uas_to_radians(20), a.pixel_rad) == pytest.approx(
        gaussian_beam_sigma_pixels(uas_to_radians(20), b.pixel_rad))
    u, v = [1., 1., -2.], [.5, -2., 1.5]
    np.testing.assert_allclose(sample_visibility_glambda(a, u, v),
                               sample_visibility_glambda(b, u, v), atol=0, rtol=1e-13)


def test_inward_camera_sky_handedness_and_asymmetric_visibility():
    from simularity.ks.camera import pinhole_view
    from simularity.ks.geometry import Geometry
    from simularity.transfer.camera import far_field_observer
    from simularity.instruments.eht.visibility import sky_coords_from_calibrated

    camera = far_field_observer(Geometry(1., 0.), 10000., 90.)
    frame = camera.frame[1:, 1:]
    w = pinhole_view(0., 0.) @ frame
    dx = pinhole_view(.01, 0.) @ frame - w
    dy = pinhole_view(0., .01) @ frame - w
    north = np.array([0., 0., 1.])
    east = np.cross(north, w)
    assert np.dot(dx, east) < 0 and np.dot(dy, north) > 0
    intensity = np.array([[1., 2.], [3., 10.]]) * 1e-18
    grid = sky_coords_from_calibrated(_calibrated_control(1., intensity))
    # East positive on camera left; north positive on the upper row.
    assert grid.x_rad[0] > 0 > grid.x_rad[-1]
    assert grid.y_rad[0] > 0 > grid.y_rad[-1]
    xy = np.array([[1, 1], [-1, 1], [1, -1], [-1, -1]]) * 1e-10
    u, v = np.array([1., 1., -2.]), np.array([.5, -2., 1.5])
    expected = np.exp(-2j * np.pi * 1e9 * (u[:, None] * xy[:, 0] + v[:, None] * xy[:, 1])) @ grid.flux_jy.ravel()
    actual = sample_visibility_glambda(grid, u, v)
    np.testing.assert_allclose(actual, expected, atol=0, rtol=1e-13)
    assert np.angle(np.prod(actual)) == pytest.approx(np.angle(np.prod(expected)))
    # A generic east-positive array still has increasing East with columns.
    generic = image_grid_from_arrays(grid.flux_jy, pixel_rad=grid.pixel_rad)
    assert generic.x_rad[0] < generic.x_rad[-1]
    assert not np.isclose(np.angle(np.prod(actual)), np.angle(np.prod(sample_visibility_glambda(generic, u, v))))
