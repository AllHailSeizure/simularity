"""M6.3 fitter tests: hit-map cache and injection-recovery on the fixture."""

import json
from pathlib import Path

import numpy as np
import pytest

from simularity.ks.backend import BACKEND_CPP
from simularity.disc.observables import DiscHitMap
from simularity.xmm.fit import FitResult, HitMapCache, fit_source
from simularity.xmm.ogip import read_arf, read_pha, read_rmf
from simularity.xmm.response import EpicPn
from simularity.xmm.source import SourceModel, SourceParameters
from simularity.xmm.units import PhysicalBridge

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "m6"


@pytest.fixture(scope="module")
def epic():
    return EpicPn(
        source=read_pha(FIXTURE_DIR / "fixture_src.pha"),
        background=read_pha(FIXTURE_DIR / "fixture_bkg.pha"),
        arf=read_arf(FIXTURE_DIR / "fixture_arf.fits"),
        rmf=read_rmf(FIXTURE_DIR / "fixture_rmf.fits"),
    )


@pytest.fixture(scope="module")
def truth():
    return json.loads((FIXTURE_DIR / "fixture_truth.json").read_text())


def test_hitmap_cache_traces_stores_and_reloads(tmp_path):
    cache_dir = tmp_path / "hitmaps"
    cache = HitMapCache(cache_dir, r_o=100.0, size=8, half_width=15.0, backend=BACKEND_CPP)
    first = cache.get(0.5, 45.0)
    assert first.g_inf is not None
    assert first.camera_radius == pytest.approx(100.0)
    assert np.count_nonzero(first.hit) > 0
    assert first.fov == pytest.approx(2.0 * np.arctan(15.0 / 100.0))
    archives = list(cache_dir.glob("*.npz"))
    assert len(archives) == 1

    # A fresh instance reloads the archive instead of re-tracing.
    reloaded = HitMapCache(cache_dir, r_o=100.0, size=8, half_width=15.0, backend=BACKEND_CPP)
    second = reloaded.get(0.5, 45.0)
    assert np.array_equal(first.hit, second.hit)
    assert np.allclose(first.g_inf[first.hit], second.g_inf[second.hit], rtol=0.0, atol=0.0)
    assert second.camera_radius == first.camera_radius

    # A different grid point traces a different map and archive.
    other = reloaded.get(0.9, 45.0)
    assert len(list(cache_dir.glob("*.npz"))) == 2
    assert not np.array_equal(first.r, other.r)


def test_hitmap_cache_validation(tmp_path):
    with pytest.raises(ValueError, match="size"):
        HitMapCache(tmp_path, size=0)
    with pytest.raises(ValueError, match="finite"):
        HitMapCache(tmp_path, r_o=float("nan"))


def _toy_hit_map(shape=(4, 4), camera_radius=100.0):
    hit = np.ones(shape, dtype=bool)
    return DiscHitMap(
        hit=hit,
        r=np.full(shape, 8.0),
        phi=np.zeros(shape),
        g=np.full(shape, 0.8),
        mu_em=np.ones(shape),
        order=np.zeros(shape, dtype=np.int64),
        x=np.zeros(shape),
        y=np.zeros(shape),
        delta_omega=np.full(shape, 1.0e-6),
        fov=0.1,
        g_inf=np.full(shape, 0.8),
        camera_radius=camera_radius,
    )


def test_injection_recovery_on_fixture(epic, truth):
    """Fit the fixture spectrum; recover the injected continuum + narrow core.

    The relativistic line is switched off (``k_line = 0`` fixed), so the
    fit targets the injected absorbed power law plus narrow Fe K-alpha
    core. The fixture counts are a fixed-seed Poisson draw, making the
    recovery deterministic.
    """
    model = SourceModel(
        bridge=PhysicalBridge(3.0e6, 33.0, 0.00775),
        hit_map=_toy_hit_map(),
        use_narrow=True,
    )
    initial = SourceParameters(
        q=3.0,
        k_line=0.0,
        gamma=1.6,
        k_cont=5.0e-4,
        n_h=1.0e21,
        k_narrow=5.0e-5,
        sigma_narrow=truth["line_sigma_kev"],
    )
    result = fit_source(
        model,
        epic,
        initial,
        free=("gamma", "k_cont", "k_narrow", "n_h"),
        response_matrix=epic.response_matrix(),
    )
    assert isinstance(result, FitResult)
    assert result.success
    assert result.n_channels == np.count_nonzero(epic.mask)
    assert result.dof == result.n_channels - 4
    # W at the best fit sits at the Poisson fluctuation level.
    assert result.wstat == pytest.approx(result.n_channels, rel=0.6)
    # Parameters recover the injected truth within 4 sigma.
    for name, expected in (
        ("gamma", truth["gamma"]),
        ("k_cont", truth["k_cont"]),
        ("k_narrow", truth["k_narrow"]),
        ("n_h", truth["n_h"]),
    ):
        got = getattr(result.params, name)
        error = result.errors[name]
        assert np.isfinite(error) and error > 0.0
        scale = 10.0 ** error if name != "gamma" else None
        if name == "gamma":
            assert abs(got - expected) < 4.0 * error
        else:
            # Log-parameter errors: factor-of-10^error interval.
            assert np.log10(got / expected) < 4.0 * error


def test_fit_requires_initial_inside_bounds(epic):
    model = SourceModel(
        bridge=PhysicalBridge(3.0e6, 33.0, 0.00775),
        hit_map=_toy_hit_map(),
    )
    initial = SourceParameters(gamma=5.0)  # outside DEFAULT_BOUNDS (1, 3)
    with pytest.raises(ValueError, match="bounds"):
        fit_source(model, epic, initial, free=("gamma",))


def test_fit_rejects_unknown_free_parameter(epic):
    model = SourceModel(
        bridge=PhysicalBridge(3.0e6, 33.0, 0.00775),
        hit_map=_toy_hit_map(),
    )
    with pytest.raises(ValueError, match="no default bounds"):
        fit_source(model, epic, SourceParameters(), free=("sigma_narrow",))
