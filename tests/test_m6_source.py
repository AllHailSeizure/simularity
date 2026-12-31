"""M6.3 source-model component tests (absorption, continuum, lines)."""

import numpy as np
import pytest
from scipy.integrate import quad

from simularity.disc.observables import DiscHitMap
from simularity.xmm.source import (
    SourceModel,
    SourceParameters,
    _absorbed_power_law_binned,
    gaussian_line_binned,
    neutral_transmission,
    partial_covering_transmission,
    photoelectric_sigma_cm2,
    power_law_binned,
)
from simularity.xmm.units import FE_KA_REST_KEV, PhysicalBridge


def test_mm83_cross_section_table_values():
    # sigma(E) = (c0 + c1 E + c2 E^2) E^-3 x 1e-24 per range.
    # Cross sections are ~1e-24 cm^2, so the comparison must not use the
    # default absolute tolerance.
    sigma_1 = (120.6 + 169.3 - 47.7) * 1e-24
    sigma_5 = (433.9 - 2.4 * 5.0 + 0.75 * 25.0) / 125.0 * 1e-24
    sigma_10 = (701.2 + 25.2 * 10.0) / 1000.0 * 1e-24
    assert photoelectric_sigma_cm2(np.array([1.0]))[0] == pytest.approx(
        sigma_1, rel=1e-12, abs=1e-36
    )
    assert photoelectric_sigma_cm2(np.array([5.0]))[0] == pytest.approx(
        sigma_5, rel=1e-12, abs=1e-36
    )
    assert photoelectric_sigma_cm2(np.array([10.0]))[0] == pytest.approx(
        sigma_10, rel=1e-12, abs=1e-36
    )
    # High-energy continuation of the last MM83 polynomial, matched at 10 keV.
    sigma_16 = (701.2 + 25.2 * 16.0) / (16.0**3) * 1e-24
    assert photoelectric_sigma_cm2(np.array([16.0]))[0] == pytest.approx(
        sigma_16, rel=1e-12, abs=1e-36
    )
    assert photoelectric_sigma_cm2(np.array([16.0]))[0] > 0.0
    with pytest.raises(ValueError, match="positive"):
        photoelectric_sigma_cm2(np.array([0.0]))
    with pytest.raises(ValueError, match="table minimum"):
        photoelectric_sigma_cm2(np.array([0.01]))
    with pytest.raises(ValueError, match="finite"):
        photoelectric_sigma_cm2(np.array([np.nan]))


def test_neutral_transmission_limits():
    energy = np.array([0.5, 1.0, 5.0])
    assert np.allclose(neutral_transmission(energy, 0.0), 1.0)
    low = neutral_transmission(energy, 1.0e22)
    high = neutral_transmission(energy, 1.0e24)
    assert np.all(low <= 1.0) and np.all(low >= 0.0)
    assert np.all(high <= low)
    # Absorption falls with energy.
    assert low[0] < low[1] < low[2]
    with pytest.raises(ValueError, match="N_H"):
        neutral_transmission(energy, -1.0)


def test_partial_covering_stays_attenuated_across_10_kev():
    n_h, covering = 2.28e23, 0.497
    below, at, above = partial_covering_transmission([9.999, 10.0, 12.0], n_h, covering)
    assert below < 1.0
    assert at < 1.0
    assert above < 1.0
    assert at == pytest.approx(below, rel=1e-3, abs=1e-6)
    assert partial_covering_transmission([12.0], 0.0, covering)[0] == pytest.approx(1.0)


def test_partial_covering_transmission():
    energy = np.array([1.0, 5.0])
    assert np.allclose(partial_covering_transmission(energy, 1.0e24, 0.0), 1.0)
    assert np.allclose(
        partial_covering_transmission(energy, 1.0e24, 1.0),
        neutral_transmission(energy, 1.0e24),
    )
    half = partial_covering_transmission(energy, 1.0e23, 0.5)
    full = neutral_transmission(energy, 1.0e23)
    assert np.allclose(half, 0.5 + 0.5 * full)
    with pytest.raises(ValueError, match="0 <= f <= 1"):
        partial_covering_transmission(energy, 1.0e20, 1.5)


def test_power_law_binned_exact():
    edges = np.array([1.0, 2.0, 4.0, 8.0])
    gamma, k_cont = 1.9, 3.0e-3
    binned = power_law_binned(edges, gamma, k_cont)
    for index, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        expected, _ = quad(lambda e: k_cont * e**-gamma, lo, hi, epsabs=0.0, epsrel=1e-13)
        assert binned[index] == pytest.approx(expected, rel=1e-12)
    # gamma = 1 logarithmic case.
    log_bins = power_law_binned(edges, 1.0, k_cont)
    assert log_bins[0] == pytest.approx(k_cont * np.log(2.0), rel=1e-14)
    with pytest.raises(ValueError, match="non-negative"):
        power_law_binned(edges, gamma, -1.0)


def test_gaussian_line_binned_conserves_norm():
    edges = np.linspace(4.0, 9.0, 501)
    norm = 2.0e-4
    binned = gaussian_line_binned(edges, 6.4, 0.05, norm)
    # norm is the integrated line photon flux; the grid covers +/-25 sigma.
    assert np.sum(binned) == pytest.approx(norm, rel=1e-10)
    peak = np.argmax(binned)
    centre = 0.5 * (edges[peak] + edges[peak + 1])
    assert centre == pytest.approx(6.4, abs=0.01)


def test_absorbed_power_law_matches_quadrature():
    edges = np.linspace(2.0, 10.0, 33)
    gamma, k_cont, n_h = 1.9, 1.0e-3, 5.0e21
    binned = _absorbed_power_law_binned(
        edges, gamma, k_cont, lambda e: neutral_transmission(e, n_h)
    )
    for index in (0, 10, 31):
        expected, _ = quad(
            lambda e: k_cont * e**-gamma * neutral_transmission(e, n_h),
            edges[index],
            edges[index + 1],
            epsabs=0.0,
            epsrel=1e-10,
        )
        assert binned[index] == pytest.approx(expected, rel=1e-6)


def _toy_hit_map(shape=(4, 4), camera_radius=100.0):
    """Small hand-built map with a g_inf gradient for line-profile checks."""
    hit = np.ones(shape, dtype=bool)
    g_inf = np.linspace(0.6, 1.0, shape[0] * shape[1]).reshape(shape)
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
        g_inf=g_inf,
        camera_radius=camera_radius,
    )


def _toy_model(**overrides):
    bridge = PhysicalBridge(3.0e6, 33.0, 0.00775)
    options = {"bridge": bridge, "hit_map": _toy_hit_map()}
    options.update(overrides)
    return SourceModel(**options)


def test_line_profile_normalized_to_k_line():
    model = _toy_model()
    edges = np.linspace(0.5, 10.0, 400)
    params = SourceParameters(k_line=3.0e-4, n_h=0.0)
    line = model.line_profile_binned(edges, params)
    # n_h = 0: absorbed total equals k_line exactly.
    assert np.sum(line) == pytest.approx(3.0e-4, rel=1e-12)
    # Finite n_h reduces the total below k_line.
    absorbed = model.line_profile_binned(edges, SourceParameters(k_line=3.0e-4, n_h=1.0e22))
    assert 0.0 < np.sum(absorbed) < 3.0e-4


def test_line_profile_scales_linearly_with_k_line():
    model = _toy_model()
    edges = np.linspace(0.5, 10.0, 400)
    params = SourceParameters(k_line=1.0e-4, n_h=1.0e21)
    doubled = model.line_profile_binned(edges, SourceParameters(k_line=2.0e-4, n_h=1.0e21))
    base = model.line_profile_binned(edges, params)
    assert np.allclose(doubled, 2.0 * base, rtol=1e-14)


def test_line_profile_zero_when_no_flux():
    model = _toy_model()
    edges = np.linspace(0.5, 10.0, 400)
    assert np.allclose(
        model.line_profile_binned(edges, SourceParameters(k_line=0.0)), 0.0
    )


def test_narrow_core_at_host_redshift():
    model = _toy_model()
    z = model.bridge.redshift
    edges = np.linspace(5.5, 7.0, 601)
    params = SourceParameters(k_line=0.0, k_cont=0.0, k_narrow=1.0e-4, sigma_narrow=0.02)
    components = model.components_binned(edges, params)
    narrow = components["narrow"]
    assert np.sum(narrow) > 0.0
    peak = np.argmax(narrow)
    centre = 0.5 * (edges[peak] + edges[peak + 1])
    assert centre == pytest.approx(FE_KA_REST_KEV / (1.0 + z), abs=0.005)
    # No GR broadening: essentially all flux within +/- 3 sigma.
    mu = FE_KA_REST_KEV / (1.0 + z)
    window = (edges[:-1] >= mu - 0.06) & (edges[1:] <= mu + 0.06)
    assert np.sum(narrow[window]) / np.sum(narrow) > 0.99


def test_components_sum_and_absorption_order():
    model = _toy_model(use_partial_covering=True)
    edges = np.linspace(2.0, 10.0, 200)
    params = SourceParameters(
        k_line=1.0e-4, k_cont=1.0e-3, k_narrow=5.0e-5, n_h=4.0e20,
        n_h_pc=1.0e23, f_cover=0.4,
    )
    components = model.components_binned(edges, params)
    total = model.binned_photon_flux(edges, params)
    assert np.allclose(
        total, components["line"] + components["continuum"] + components["narrow"]
    )
    # Partial covering suppresses the soft continuum more than the hard.
    soft = edges[:-1] < 3.0
    hard = edges[:-1] > 8.0
    plain = _toy_model(use_partial_covering=False).components_binned(
        edges, SourceParameters(k_cont=1.0e-3, n_h=4.0e20)
    )["continuum"]
    ratio_covered = components["continuum"] / plain
    assert np.max(ratio_covered[soft]) < np.min(ratio_covered[hard])
    assert np.all(ratio_covered >= 0.6 - 1e-12)  # 1 - f_cover floor


def _redistributing_epic():
    """Synthetic EPIC-pn whose >10 keV rows land in the 3-10 keV mask."""
    from simularity.xmm.ogip import Arf, PhaSpectrum, Rmf
    from simularity.xmm.response import EpicPn

    # Incident rows: one inside the fitted band and two above 10 keV.
    energ_lo = np.array([4.0, 11.0, 14.0])
    energ_hi = np.array([11.0, 14.0, 15.0])
    # Detector channels covering 3-10 keV.
    n_channels = 7
    chan_lo = np.linspace(3.0, 10.0, n_channels + 1)[:-1]
    chan_hi = np.linspace(3.0, 10.0, n_channels + 1)[1:]
    # Every incident row redistributes uniformly into the masked channels.
    matrix = [np.full(n_channels, 1.0 / n_channels) for _ in range(3)]
    rmf = Rmf(
        energ_lo=energ_lo,
        energ_hi=energ_hi,
        n_grp=np.ones(3, dtype=np.int64),
        f_chan=np.array([np.array([1], dtype=np.int64) for _ in range(3)], dtype=object),
        n_chan=np.array([np.array([n_channels], dtype=np.int64) for _ in range(3)], dtype=object),
        matrix=np.array(matrix, dtype=object),
        ebounds_channel=np.arange(1, n_channels + 1),
        ebounds_e_min=chan_lo,
        ebounds_e_max=chan_hi,
        f_chan_offset=1,
    )
    pha = PhaSpectrum(
        channel=np.arange(1, n_channels + 1),
        counts=np.full(n_channels, 20, dtype=np.int64),
        quality=np.zeros(n_channels, dtype=np.int64),
        grouping=np.zeros(n_channels, dtype=np.int64),
        backscal=np.ones(n_channels),
        areascal=np.ones(n_channels),
        exposure=1000.0,
        poisson=True,
        backfile=None,
        ancrfile=None,
        respfile=None,
    )
    background = PhaSpectrum(
        channel=pha.channel,
        counts=np.full(n_channels, 2, dtype=np.int64),
        quality=pha.quality,
        grouping=pha.grouping,
        backscal=np.ones(n_channels),
        areascal=np.ones(n_channels),
        exposure=1000.0,
        poisson=True,
        backfile=None,
        ancrfile=None,
        respfile=None,
    )
    arf = Arf(energ_lo=energ_lo, energ_hi=energ_hi, specresp=np.full(3, 100.0))
    return EpicPn(source=pha, background=background, arf=arf, rmf=rmf)


def test_absorption_survives_redistribution_from_above_10_kev():
    """Photons above 10 keV that land in the fitted mask stay attenuated."""
    epic = _redistributing_epic()
    matrix = epic.response_matrix()
    model = _toy_model(use_partial_covering=True)
    n_h_pc, f_cover = 2.0e23, 0.6
    absorbed = SourceParameters(
        k_line=0.0,
        k_cont=1.0e-2,
        k_narrow=0.0,
        n_h=0.0,
        n_h_pc=n_h_pc,
        f_cover=f_cover,
        gamma=1.9,
    )
    uncovered = SourceParameters(
        k_line=0.0,
        k_cont=1.0e-2,
        k_narrow=0.0,
        n_h=0.0,
        n_h_pc=0.0,
        f_cover=0.0,
        gamma=1.9,
    )
    absorbed_counts = epic.fold(model.binned_photon_flux(epic.energy_edges, absorbed), matrix)
    open_counts = epic.fold(model.binned_photon_flux(epic.energy_edges, uncovered), matrix)
    assert np.count_nonzero(epic.mask) == epic.source.channel.size
    assert np.sum(open_counts[epic.mask]) > 0.0
    # High-energy rows contribute to the mask, and absorption reduces them.
    assert np.sum(absorbed_counts[epic.mask]) < np.sum(open_counts[epic.mask])
    # Zero-column / zero-covering limit recovers the unabsorbed fold.
    zero_column = SourceParameters(
        k_line=0.0,
        k_cont=1.0e-2,
        k_narrow=0.0,
        n_h=0.0,
        n_h_pc=0.0,
        f_cover=f_cover,
        gamma=1.9,
    )
    zero_counts = epic.fold(model.binned_photon_flux(epic.energy_edges, zero_column), matrix)
    assert np.allclose(zero_counts, open_counts, rtol=1e-12, atol=0.0)
    # Transmission above 10 keV is strictly below 1 for this column.
    assert partial_covering_transmission([12.0, 14.5], n_h_pc, f_cover).max() < 1.0


def test_source_model_requires_g_inf():
    hit_map = _toy_hit_map()
    hit_map = DiscHitMap(**{**hit_map.__dict__, "g_inf": None})
    model = SourceModel(bridge=PhysicalBridge(3.0e6, 33.0, 0.00775), hit_map=hit_map)
    with pytest.raises(ValueError, match="g_inf"):
        model.binned_photon_flux(np.linspace(1.0, 10.0, 50), SourceParameters())


@pytest.mark.parametrize("edge", [0.100, 0.284, 0.400, 0.532, 0.707, 0.867,
                                  1.303, 1.840, 2.471, 3.210, 4.038, 7.111, 8.331, 10.000])
def test_absorbed_continuum_bins_additive_at_mm83_boundaries(edge):
    # Deliberately asymmetric intervals, so quadrature nodes on the whole
    # interval do not integrate the jump in the correct proportions.
    lo, hi = edge * 0.999, edge * 1.003
    # At low energies use an appreciable optical depth without underflow.
    n_h = 1.0 / float(photoelectric_sigma_cm2(edge))
    for covering in (1.0, 0.39):
        trans = lambda e: partial_covering_transmission(e, n_h, covering)
        whole = _absorbed_power_law_binned([lo, hi], 2.0, 1.0, trans)[0]
        split = _absorbed_power_law_binned([lo, edge, hi], 2.0, 1.0, trans)
        expected = quad(lambda e: e**-2 * trans(e), lo, hi, points=[edge],
                        epsabs=0, epsrel=1e-11)[0]
        assert whole == pytest.approx(expected, rel=1e-11, abs=0)
        assert whole == pytest.approx(sum(split), rel=1e-13, abs=0)


@pytest.mark.parametrize("column,covering", [(1.779e23, .3901), (1e24, 1.0)])
def test_absorbed_narrow_core_resolved_shape(column, covering):
    model = _toy_model(use_partial_covering=True)
    mu = model.rest_energy / (1 + model.bridge.redshift)
    sigma = .05
    edges = mu + sigma * np.arange(-3, 4)
    p = SourceParameters(k_line=0, k_cont=0, k_narrow=1, sigma_narrow=sigma,
                         n_h=4.06e20, n_h_pc=column, f_cover=covering)
    actual = model.components_binned(edges, p)["narrow"]
    def f(z):
        e = mu + sigma * z
        return (np.exp(-z*z/2) / np.sqrt(2*np.pi)
                * neutral_transmission(e, p.n_h)
                * partial_covering_transmission(e, column, covering))
    expected = [quad(f, l, h, epsabs=0, epsrel=1e-11)[0]
                for l, h in zip(range(-3, 3), range(-2, 4))]
    assert np.allclose(actual, expected, rtol=1e-11, atol=0)
    assert actual[0] < actual[-1]
    assert sum(actual) == pytest.approx(
        model.components_binned([edges[0], edges[-1]], p)["narrow"][0],
        rel=1e-12,
    )


@pytest.mark.parametrize("sigma", [0.05, 1e-7])
def test_absorbed_narrow_core_wide_bin_and_edge(sigma):
    # Place the centroid on an absorption edge, including an effectively
    # unresolved line. Its finite width sees both sides of the edge.
    edge = 7.111
    model = _toy_model(rest_energy=edge * (1 + _toy_model().bridge.redshift))
    mu = model.rest_energy / (1 + model.bridge.redshift)
    p = SourceParameters(k_line=0, k_cont=0, k_narrow=1, sigma_narrow=sigma,
                         n_h=1e24)
    edges = [2., 10.]
    actual = model.components_binned(edges, p)["narrow"][0]
    z_edge = (edge-mu)/sigma
    def f(z):
        return (np.exp(-z*z/2) / np.sqrt(2*np.pi)
                * neutral_transmission(mu + sigma*z, p.n_h))
    expected = quad(f, -12., 12., points=[z_edge], epsabs=0, epsrel=1e-11)[0]
    assert actual == pytest.approx(expected, rel=1e-10, abs=0)
    split = model.components_binned([2., edge, 10.], p)["narrow"]
    assert sum(split) == pytest.approx(actual, rel=1e-12)


def test_absorbed_narrow_core_centroid_limit_and_exact_unabsorbed():
    model = _toy_model(use_partial_covering=True)
    mu = model.rest_energy / (1 + model.bridge.redshift)
    edges = [2., 10.]
    params = dict(k_line=0, k_cont=0, k_narrow=1, sigma_narrow=1e-7)
    absorbed = SourceParameters(**params, n_h=1e24)
    actual = model.components_binned(edges, absorbed)["narrow"][0]
    assert actual == pytest.approx(float(neutral_transmission(mu, 1e24)), rel=1e-12)
    unabsorbed = SourceParameters(**params, n_h=0, n_h_pc=1e24, f_cover=0)
    assert np.array_equal(model.components_binned(edges, unabsorbed)["narrow"],
                          gaussian_line_binned(edges, mu, 1e-7, 1))
    zero = SourceParameters(k_line=0, k_cont=0, k_narrow=0, n_h=1e24)
    assert np.array_equal(model.components_binned(edges, zero)["narrow"], [0.])
