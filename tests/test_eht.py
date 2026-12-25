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
