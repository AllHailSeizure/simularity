"""Report-rendering and selection tests (offline; no real data needed)."""

import math

import numpy as np

from simularity.disc.observables import DiscHitMap
from simularity.xmm.fit import LOG10_PARAMS, FitResult
from simularity.xmm.production import (
    FAMILY_BASELINE,
    NUMERICAL_DELTA_W_BUDGET,
    _fmt_error,
    sampling_error_controlled,
    sampling_sizes_for,
    select_family_rival,
    select_family_winner,
)
from simularity.xmm.source import SourceParameters


def test_log_space_errors_labelled_in_dex():
    """Log10-fitted parameters must not read as linear uncertainties."""
    for name in LOG10_PARAMS:
        rendered = _fmt_error(name, 0.03241)
        assert rendered.endswith(" dex"), name
        assert "0.03241" in rendered


def test_linear_errors_have_no_dex_label():
    rendered = _fmt_error("q", 0.2341)
    assert "dex" not in rendered
    assert "0.2341" in rendered
    assert rendered.startswith("±")


def test_fixed_and_unavailable_errors():
    assert _fmt_error("n_h", None) == "fixed"
    assert _fmt_error("k_line", float("nan")) == "n/a"


def _fit(wstat, *, success=True, n_free=5):
    return FitResult(
        params=SourceParameters(),
        wstat=wstat,
        n_channels=20,
        n_free=n_free,
        errors={},
        success=success,
        n_eval=3,
        mask_checksum="abcd",
    )


def test_failed_low_w_fit_is_excluded_from_winner_and_rival():
    failed = {
        "a_star": 0.0,
        "theta_o_deg": 30.0,
        FAMILY_BASELINE: {"fit": _fit(1.0, success=False)},
    }
    good = {
        "a_star": 0.9,
        "theta_o_deg": 30.0,
        FAMILY_BASELINE: {"fit": _fit(10.0, success=True)},
    }
    next_best = {
        "a_star": 0.998,
        "theta_o_deg": 30.0,
        FAMILY_BASELINE: {"fit": _fit(12.0, success=True)},
    }
    entries = [failed, good, next_best]
    winner = select_family_winner(entries, FAMILY_BASELINE)
    assert winner is good
    rival = select_family_rival(entries, winner, FAMILY_BASELINE)
    assert rival is next_best
    nonfinite = {
        "a_star": 0.7,
        "theta_o_deg": 45.0,
        FAMILY_BASELINE: {"fit": _fit(float("nan"), success=True)},
    }
    winner = select_family_winner(entries + [nonfinite], FAMILY_BASELINE)
    assert winner is good


def _sampling_row(*, usable=True):
    return {
        "spins": {
            "0.9": {"usable": usable, "wstat": 10.0},
            "0.998": {"usable": usable, "wstat": 10.1},
        }
    }


def test_sampling_sizes_include_requested_production_size():
    assert 80 in sampling_sizes_for(80)
    assert sampling_sizes_for(80) == tuple(sorted(sampling_sizes_for(80)))
    assert 240 in sampling_sizes_for(240)


def test_sampling_convergence_requires_usable_comparison_fits():
    production = _sampling_row()
    finer = _sampling_row()
    shifted = _sampling_row()
    assert sampling_error_controlled(production, finer, shifted, 0.1, 0.05)
    failed = _sampling_row(usable=False)
    assert not sampling_error_controlled(failed, finer, shifted, 0.1, 0.05)
    assert not sampling_error_controlled(production, failed, shifted, 0.1, 0.05)
    assert not sampling_error_controlled(production, finer, failed, 0.1, 0.05)
    assert not sampling_error_controlled(
        production, finer, shifted, NUMERICAL_DELTA_W_BUDGET + 0.01, 0.05
    )


def test_sampling_shift_changes_pinhole_centres():
    from simularity.disc.observables import pinhole_grid, pinhole_spacing

    fov = 0.2
    xs, ys, _ = pinhole_grid(8, 8, fov)
    shifted_x, shifted_y, _ = pinhole_grid(8, 8, fov, pixel_shift=(0.5, 0.5))
    dx, dy = pinhole_spacing(8, fov)
    assert np.allclose(shifted_x, xs + 0.5 * dx)
    assert np.allclose(shifted_y, ys + 0.5 * dy)


def test_offline_sampling_sensitivity_changes_hit_counts():
    """Small maps must respond to resolution and a half-pixel shift."""
    from math import radians

    from simularity.bl.observer.observer import Event
    from simularity.disc.disc import ThinDisc
    from simularity.disc.observables import trace_disc_image
    from simularity.ks.backend import BACKEND_CPP
    from simularity.ks.camera import CartesianObserver
    from simularity.xmm.units import PhysicalBridge

    camera = CartesianObserver.from_bl(Event(1.0, 0.9, 40.0, radians(30.0), 0.0), "static")
    disc = ThinDisc(1.0, 0.9, 20.0)
    fov = 2.0 * np.arctan(15.0 / 40.0)
    coarse = trace_disc_image(camera, disc, 8, 8, fov, backend=BACKEND_CPP, workers=1)
    fine = trace_disc_image(camera, disc, 12, 12, fov, backend=BACKEND_CPP, workers=1)
    shifted = trace_disc_image(
        camera, disc, 8, 8, fov, backend=BACKEND_CPP, workers=1, pixel_shift=(0.5, 0.5)
    )
    assert np.count_nonzero(coarse.hit) != np.count_nonzero(fine.hit) or not np.array_equal(
        coarse.hit, fine.hit[:8, :8]
    )
    assert not np.array_equal(coarse.x, shifted.x)
    bridge = PhysicalBridge(3.0e6, 33.0, 0.00775)
    rate_coarse = bridge.total_line_photon_rate(coarse, q=3.0)
    rate_shifted = bridge.total_line_photon_rate(shifted, q=3.0)
    assert math.isfinite(rate_coarse) and math.isfinite(rate_shifted)
    assert rate_coarse > 0.0 and rate_shifted > 0.0
    # Identical sampling is deterministic.
    again = trace_disc_image(camera, disc, 8, 8, fov, backend=BACKEND_CPP, workers=1)
    assert np.array_equal(coarse.hit, again.hit)
