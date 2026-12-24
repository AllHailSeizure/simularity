"""M6.2 forward-folding conservation and Poisson statistics tests."""

import json
from pathlib import Path

import numpy as np
import pytest

from simularity.xmm.ogip import Arf, PhaSpectrum, read_arf, read_pha, read_rmf
from simularity.xmm.response import (
    EpicPn,
    background_ratio,
    chi2_grouped,
    energy_band_mask,
    fold_counts,
    wstat,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "m6"


@pytest.fixture(scope="module")
def epic():
    return EpicPn(
        source=read_pha(FIXTURE_DIR / "fixture_src.pha"),
        background=read_pha(FIXTURE_DIR / "fixture_bkg.pha"),
        arf=read_arf(FIXTURE_DIR / "fixture_arf.fits"),
        rmf=read_rmf(FIXTURE_DIR / "fixture_rmf.fits"),
    )


def _pha(counts, *, exposure=100.0, backscal=1.0, quality=None, n=None):
    n = len(counts) if n is None else n
    return PhaSpectrum(
        channel=np.arange(1, n + 1),
        counts=np.asarray(counts, dtype=np.int64),
        quality=np.zeros(n, dtype=np.int64) if quality is None else np.asarray(quality),
        grouping=np.zeros(n, dtype=np.int64),
        backscal=np.full(n, float(backscal)),
        areascal=np.ones(n),
        exposure=float(exposure),
        poisson=True,
        backfile=None,
        ancrfile=None,
        respfile=None,
    )


def _diagonal_rmf(n_channels=8, e_min=1.0, e_max=9.0):
    """Identity response on a linear grid via the Rmf dataclass directly."""
    from simularity.xmm.ogip import Rmf

    edges = np.linspace(e_min, e_max, n_channels + 1)
    lo, hi = edges[:-1], edges[1:]
    n = n_channels
    return Rmf(
        energ_lo=lo,
        energ_hi=hi,
        n_grp=np.ones(n, dtype=np.int64),
        f_chan=np.array([np.array([i], dtype=np.int64) for i in range(n)], dtype=object),
        n_chan=np.array([np.array([1], dtype=np.int64) for _ in range(n)], dtype=object),
        matrix=np.array([np.array([1.0]) for _ in range(n)], dtype=object),
        ebounds_channel=np.arange(1, n + 1),
        ebounds_e_min=lo,
        ebounds_e_max=hi,
        f_chan_offset=0,
    )


def test_energy_band_mask_fully_contained(epic):
    mask = energy_band_mask(epic.rmf, epic.source.quality, 3.0, 10.0)
    assert np.all(epic.rmf.ebounds_e_min[mask] >= 3.0)
    assert np.all(epic.rmf.ebounds_e_max[mask] <= 10.0)
    # Edge channels straddling the band boundaries stay out.
    straddle_lo = (epic.rmf.ebounds_e_min < 3.0) & (epic.rmf.ebounds_e_max > 3.0)
    assert not np.any(mask & straddle_lo)
    # Bad-quality channels stay out even inside the band.
    assert not mask[2] and not mask[76]
    assert np.count_nonzero(mask) == 23


def test_fold_conserves_counts_for_delta_rows(epic):
    """A delta line in row j folds to exactly T_exp x ARF_j counts."""
    matrix = epic.response_matrix()
    for row in (0, 30, 59):
        flux = np.zeros(epic.arf.specresp.size)
        flux[row] = 1.7e-3
        folded = epic.fold(flux, matrix)
        expected = epic.source.exposure * epic.arf.specresp[row] * 1.7e-3
        assert np.sum(folded) == pytest.approx(expected, rel=1e-5)


def test_fold_diagonal_rmf_is_exact():
    rmf = _diagonal_rmf()
    arf = Arf(
        energ_lo=rmf.energ_lo,
        energ_hi=rmf.energ_hi,
        specresp=np.linspace(100.0, 400.0, 8),
    )
    flux = np.array([1.0, 2.0, 0.5, 0.0, 3.0, 1.5, 0.25, 0.75])
    folded = fold_counts(flux, arf, rmf.to_dense(), exposure=10.0)
    assert np.allclose(folded, 10.0 * arf.specresp * flux, rtol=1e-14, atol=0.0)


def test_fold_areascal_and_validation(epic):
    matrix = epic.response_matrix()
    flux = np.full(epic.arf.specresp.size, 1e-3)
    scaled = fold_counts(flux, epic.arf, matrix, 100.0, areascal=2.0)
    plain = fold_counts(flux, epic.arf, matrix, 100.0)
    assert np.allclose(scaled, 2.0 * plain)
    with pytest.raises(ValueError, match="positive"):
        fold_counts(flux, epic.arf, matrix, 0.0)
    with pytest.raises(ValueError, match="energy grid"):
        fold_counts(flux[:-1], epic.arf, matrix, 100.0)
    with pytest.raises(ValueError, match="n_channels"):
        epic.fold(flux, matrix[:-1, :])


def test_background_ratio(epic):
    ratio = epic.ratio
    assert np.allclose(ratio, 0.25)
    source = _pha([1, 2], exposure=200.0, backscal=4.0)
    background = _pha([1, 2], exposure=100.0, backscal=2.0)
    assert np.allclose(background_ratio(source, background), 4.0)


def test_wstat_hand_check_single_channel():
    """One channel: solve the beta quadratic and W by hand."""
    s, b, m, r = 12.0, 4.0, 8.0, 0.5
    mask = np.array([True])
    # r(r+1) b^2 + [(r+1)m - r(s+b)] b - b m = 0
    a_q = r * (r + 1.0)
    b_q = (r + 1.0) * m - r * (s + b)
    c_q = -b * m
    beta = (-b_q + np.sqrt(b_q**2 - 4.0 * a_q * c_q)) / (2.0 * a_q)
    expected = 2.0 * (
        m + (1.0 + r) * beta - s - b + s * np.log(s / (m + r * beta)) + b * np.log(b / beta)
    )
    got = wstat([s], [b], [m], [r], mask)
    assert got == pytest.approx(expected, rel=1e-12)
    assert got > 0.0


def test_wstat_zero_at_perfect_model():
    """Model equal to the data's expectation gives W ~ 0."""
    mask = np.array([True, True])
    # r = 0: m = s exactly -> Cash statistic is 0.
    assert wstat([5.0, 7.0], [0.0, 0.0], [5.0, 7.0], [0.0, 0.0], mask) == pytest.approx(
        0.0, abs=1e-12
    )


def test_wstat_r_zero_is_cash():
    s = np.array([5.0, 0.0, 9.0])
    m = np.array([4.0, 1.0, 9.0])
    mask = np.array([True, True, True])
    got = wstat(s, [3.0, 3.0, 3.0], m, [0.0, 0.0, 0.0], mask)
    log_term = np.zeros_like(s)
    positive = s > 0.0
    log_term[positive] = s[positive] * np.log(s[positive] / m[positive])
    cash = 2.0 * np.sum(m - s + log_term)
    assert got == pytest.approx(cash, rel=1e-12)


def test_wstat_increases_away_from_truth(epic):
    truth = json.loads((FIXTURE_DIR / "fixture_truth.json").read_text())
    from simularity.xmm import source as source_module

    edges = epic.energy_edges

    def model_flux(gamma, k_cont):
        transmission = lambda e: source_module.neutral_transmission(e, truth["n_h"])
        continuum = source_module._absorbed_power_law_binned(edges, gamma, k_cont, transmission)
        narrow = source_module.gaussian_line_binned(
            edges, truth["line_energy_kev"], truth["line_sigma_kev"], truth["k_narrow"]
        ) * source_module.neutral_transmission(truth["line_energy_kev"], truth["n_h"])
        return continuum + narrow

    matrix = epic.response_matrix()
    w_truth = epic.wstat(epic.fold(model_flux(truth["gamma"], truth["k_cont"]), matrix))
    w_wrong = epic.wstat(epic.fold(model_flux(1.2, truth["k_cont"]), matrix))
    assert w_wrong > w_truth
    # At the truth, W ~ masked channels (Poisson fluctuation level).
    assert w_truth == pytest.approx(np.count_nonzero(epic.mask), rel=0.5)


def test_chi2_grouped(epic):
    matrix = epic.response_matrix()
    flux = np.full(epic.arf.specresp.size, 1e-4)
    folded = epic.fold(flux, matrix)
    chi2, groups = chi2_grouped(
        epic.source.counts, epic.background.counts, folded, epic.ratio, epic.mask
    )
    assert groups >= 1
    assert np.isfinite(chi2) and chi2 >= 0.0


def test_epicpn_grid_validation(epic):
    with pytest.raises(ValueError, match="channel grid"):
        EpicPn(
            source=_pha([1, 2, 3], exposure=10.0),
            background=epic.background,
            arf=epic.arf,
            rmf=epic.rmf,
        )


def _toy_arf(rmf, n=8):
    return Arf(
        energ_lo=rmf.energ_lo.copy(),
        energ_hi=rmf.energ_hi.copy(),
        specresp=np.full(n, 100.0),
    )


def test_epicpn_accepts_matching_grid_values():
    rmf = _diagonal_rmf(8)
    epic = EpicPn(
        source=_pha(np.full(8, 5), exposure=10.0),
        background=_pha(np.full(8, 1), exposure=10.0),
        arf=_toy_arf(rmf),
        rmf=rmf,
    )
    assert epic.source.channel.size == 8


def test_epicpn_rejects_mismatched_arf_energy_grid():
    """Equal-length but shifted ARF energy boundaries must raise."""
    from dataclasses import replace

    rmf = _diagonal_rmf(8)
    source = _pha(np.full(8, 5), exposure=10.0)
    background = _pha(np.full(8, 1), exposure=10.0)
    arf = _toy_arf(rmf)
    shifted_lo = arf.energ_lo.copy()
    shifted_lo[3] += 0.05
    with pytest.raises(ValueError, match="energy bin boundaries"):
        EpicPn(
            source=source,
            background=background,
            arf=replace(arf, energ_lo=shifted_lo),
            rmf=rmf,
        )
    shifted_hi = arf.energ_hi.copy()
    shifted_hi[5] -= 0.05
    with pytest.raises(ValueError, match="energy bin boundaries"):
        EpicPn(
            source=source,
            background=background,
            arf=replace(arf, energ_hi=shifted_hi),
            rmf=rmf,
        )


def test_epicpn_rejects_mismatched_channel_identifiers():
    """Equal-length but different PHA channel identifiers must raise."""
    from dataclasses import replace

    rmf = _diagonal_rmf(8)
    arf = _toy_arf(rmf)
    source = _pha(np.full(8, 5), exposure=10.0)
    background = _pha(np.full(8, 1), exposure=10.0)
    # Source channels 2..9 against RMF ebounds 1..8.
    with pytest.raises(ValueError, match="channel identifiers"):
        EpicPn(
            source=replace(source, channel=source.channel + 1),
            background=background,
            arf=arf,
            rmf=rmf,
        )
    # Background channels 0..7 against source 1..8.
    with pytest.raises(ValueError, match="channel identifiers"):
        EpicPn(
            source=source,
            background=replace(background, channel=background.channel - 1),
            arf=arf,
            rmf=rmf,
        )
