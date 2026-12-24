"""M6.4 attribution-map and degeneracy-comparison tests."""

from math import radians

import numpy as np
import pytest

from simularity.bl.observer.observer import Event
from simularity.ks.backend import BACKEND_CPP
from simularity.ks.camera import CartesianObserver
from simularity.disc.disc import ThinDisc
from simularity.disc.observables import trace_disc_image
from simularity.xmm.attribution import (
    BLUE_HORN_BAND_KEV,
    DELTA_W_BOUND,
    RED_WING_BAND_KEV,
    band_attribution_map,
    band_channel_mask,
    compare_fits,
    folded_line_band_counts,
)
from simularity.xmm.fit import FitResult
from simularity.xmm.ogip import read_arf, read_pha, read_rmf
from simularity.xmm.response import EpicPn
from simularity.xmm.source import SourceModel, SourceParameters
from simularity.xmm.units import PhysicalBridge

FIXTURE_DIR = __file__.rsplit("/", 1)[0] + "/fixtures/m6"


@pytest.fixture(scope="module")
def epic():
    from pathlib import Path

    fixture = Path(FIXTURE_DIR)
    return EpicPn(
        source=read_pha(fixture / "fixture_src.pha"),
        background=read_pha(fixture / "fixture_bkg.pha"),
        arf=read_arf(fixture / "fixture_arf.fits"),
        rmf=read_rmf(fixture / "fixture_rmf.fits"),
    )


@pytest.fixture(scope="module")
def model():
    camera = CartesianObserver.from_bl(Event(1.0, 0.9, 100.0, radians(60.0), 0.0), "static")
    hit_map = trace_disc_image(
        camera,
        ThinDisc(1.0, 0.9, 20.0),
        16,
        16,
        2.0 * np.arctan(15.0 / 100.0),
        rtol=1e-10,
        atol=1e-12,
        backend=BACKEND_CPP,
    )
    return SourceModel(
        bridge=PhysicalBridge(3.0e6, 33.0, 0.00775),
        hit_map=hit_map,
        a_star=0.9,
        theta_o_deg=60.0,
    )


def test_band_channel_mask_inside_band(epic):
    mask = band_channel_mask(epic, RED_WING_BAND_KEV)
    assert np.all(epic.rmf.ebounds_e_min[mask] >= 4.0)
    assert np.all(epic.rmf.ebounds_e_max[mask] <= 5.5)
    assert not np.any(mask & ~epic.source.good)
    with pytest.raises(ValueError, match="E_min < E_max"):
        band_channel_mask(epic, (5.5, 4.0))


def test_attribution_sums_to_folded_band_counts(epic, model):
    """Per-pixel attribution sums to the folded line counts exactly."""
    params = SourceParameters(q=3.0, k_line=2.0e-4, n_h=4.0e20)
    matrix = epic.response_matrix()
    for band in (RED_WING_BAND_KEV, BLUE_HORN_BAND_KEV):
        counts_map, channels = band_attribution_map(
            model, epic, band, params, response_matrix=matrix
        )
        assert counts_map.shape == model.hit_map.shape
        assert np.all(counts_map[~model.hit_map.hit] == 0.0)
        total = folded_line_band_counts(model, epic, band, params, response_matrix=matrix)
        assert total > 0.0
        assert np.sum(counts_map) == pytest.approx(total, rel=1e-12)


def test_blue_horn_weights_blueshifted_disc_side(epic, model):
    """Blue-horn attribution sits at higher g_inf than the red wing."""
    params = SourceParameters(q=3.0, k_line=2.0e-4, n_h=0.0)
    matrix = epic.response_matrix()
    red_map, _ = band_attribution_map(model, epic, RED_WING_BAND_KEV, params, response_matrix=matrix)
    blue_map, _ = band_attribution_map(model, epic, BLUE_HORN_BAND_KEV, params, response_matrix=matrix)
    hit = model.hit_map.hit
    g_inf = model.hit_map.g_inf[hit]
    red_centroid = np.sum(red_map[hit] * g_inf) / np.sum(red_map[hit])
    blue_centroid = np.sum(blue_map[hit] * g_inf) / np.sum(blue_map[hit])
    assert blue_centroid > red_centroid
    # And the red wing extends to genuinely redshifted gas.
    assert red_centroid < 1.0


def _fit_result(wstat, n_free, checksum, n_channels=23):
    return FitResult(
        params=SourceParameters(),
        wstat=wstat,
        n_channels=n_channels,
        n_free=n_free,
        errors={},
        success=True,
        n_eval=0,
        mask_checksum=checksum,
    )


def test_compare_fits_delta_w_and_aic():
    fit_a = _fit_result(100.0, 5, "abc")
    fit_b = _fit_result(101.5, 7, "abc")
    result = compare_fits(fit_a, fit_b)
    assert result["delta_w"] == pytest.approx(-1.5)
    assert result["aic_a"] == pytest.approx(110.0)
    assert result["aic_b"] == pytest.approx(115.5)
    assert result["delta_aic"] == pytest.approx(-5.5)
    assert result["similarly_good"] is True
    assert result["masks_identical"] is True


def test_compare_fits_bound():
    fit_a = _fit_result(100.0, 5, "abc")
    fit_b = _fit_result(100.0 + DELTA_W_BOUND + 0.5, 5, "abc")
    assert compare_fits(fit_a, fit_b)["similarly_good"] is False
    fit_c = _fit_result(100.0 + DELTA_W_BOUND - 0.5, 5, "abc")
    assert compare_fits(fit_a, fit_c)["similarly_good"] is True


def test_compare_fits_requires_identical_masks():
    fit_a = _fit_result(100.0, 5, "abc")
    fit_b = _fit_result(100.0, 5, "def")
    with pytest.raises(ValueError, match="identical channel masks"):
        compare_fits(fit_a, fit_b)
    fit_c = _fit_result(100.0, 5, "abc", n_channels=24)
    with pytest.raises(ValueError, match="masked channel count"):
        compare_fits(fit_a, fit_c)


def test_attribution_conservation_with_channel_varying_areascal(epic, model):
    """Non-unit, channel-varying AREASCAL must conserve the attribution sum.

    ``fold_counts`` scales each detector channel by the source AREASCAL;
    the attribution response must apply the same per-channel factor or
    the per-pixel sum no longer reproduces the folded band counts.
    """
    from dataclasses import replace

    n_channels = epic.source.channel.size
    areascal = 0.6 + 0.8 * np.linspace(0.0, 1.0, n_channels)
    assert not np.allclose(areascal, 1.0)
    scaled = EpicPn(
        source=replace(epic.source, areascal=areascal),
        background=epic.background,
        arf=epic.arf,
        rmf=epic.rmf,
    )
    params = SourceParameters(q=3.0, k_line=2.0e-4, n_h=4.0e20)
    matrix = scaled.response_matrix()
    for band in (RED_WING_BAND_KEV, BLUE_HORN_BAND_KEV):
        counts_map, _ = band_attribution_map(model, scaled, band, params, response_matrix=matrix)
        total = folded_line_band_counts(model, scaled, band, params, response_matrix=matrix)
        assert total > 0.0
        assert np.sum(counts_map) == pytest.approx(total, rel=1e-12)
        # The scaling genuinely bit: unit-AREASCAL folding differs.
        unit_total = folded_line_band_counts(model, epic, band, params, response_matrix=matrix)
        assert abs(total - unit_total) / unit_total > 1e-3


def test_attribution_conservation_with_model_rest_energy(epic, model):
    """A non-default ``model.rest_energy`` must attribute what folding counts.

    ``band_attribution_map`` resolves ``rest_energy=None`` to
    ``model.rest_energy``, so a 6.97 keV Fe XXVI Ly-alpha model conserves
    the attribution sum exactly against ``folded_line_band_counts``.
    """
    from dataclasses import replace

    fe26 = replace(model, rest_energy=6.97)
    params = SourceParameters(q=3.0, k_line=2.0e-4, n_h=4.0e20)
    matrix = epic.response_matrix()
    for band in (RED_WING_BAND_KEV, BLUE_HORN_BAND_KEV):
        counts_map, _ = band_attribution_map(fe26, epic, band, params, response_matrix=matrix)
        total = folded_line_band_counts(fe26, epic, band, params, response_matrix=matrix)
        assert total > 0.0
        assert np.sum(counts_map) == pytest.approx(total, rel=1e-12)
