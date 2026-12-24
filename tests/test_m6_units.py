"""M6.1 physical-units bridge: g_inf, (M, D_L, z) scaling, exact binning."""

from math import radians

import numpy as np
import pytest

from simularity.bl.observer.observer import Event
from simularity.ks.backend import BACKEND_CPP, BACKEND_PYTHON
from simularity.ks.camera import CartesianObserver
from simularity.disc.disc import ThinDisc
from simularity.disc.observables import DiscHitMap, trace_disc_image
from simularity.xmm.units import (
    C_CM_S,
    FE_KA_REST_KEV,
    PhysicalBridge,
    _bin_delta_weights,
    distant_camera_impact_ratio,
    gravitational_radius_cm,
    luminosity_distance_mpc,
    pinhole_impact_parameter,
    static_schwarzschild_impact_parameter,
)

RTOL = 1e-10
ATOL = 1e-12


def _camera(a_star, theta_deg, r_o, model="static"):
    return CartesianObserver.from_bl(Event(1.0, a_star, r_o, radians(theta_deg), 0.0), model)


def _synthetic_hit_map(g_inf_value=1.0, shape=(3, 4), camera_radius=100.0):
    """Hand-built hit map with uniform fields for analytic checks."""
    height, width = shape
    hit = np.ones(shape, dtype=bool)
    return DiscHitMap(
        hit=hit,
        r=np.full(shape, 6.0),
        phi=np.zeros(shape),
        g=np.full(shape, 0.7),
        mu_em=np.ones(shape),
        order=np.zeros(shape, dtype=np.int64),
        x=np.zeros(shape),
        y=np.zeros(shape),
        delta_omega=np.full(shape, 1.0e-6),
        fov=0.1,
        g_inf=np.full(shape, g_inf_value),
        camera_radius=camera_radius,
        geometric_mass=1.0,
    )


def test_gravitational_radius_solar_mass():
    # r_g = GM/c^2 for 1 M_sun with CODATA G x M_sun = 1.47667 km.
    assert gravitational_radius_cm(1.0) == pytest.approx(1.4766696910e5, rel=1e-10)


def test_luminosity_distance_hubble_law_and_monotonic():
    assert luminosity_distance_mpc(0.0) == 0.0
    z = 0.00775  # MCG-6-30-15: Hubble-law regime (q0 correction ~0.6%)
    hubble = (C_CM_S / 1.0e5) / 70.0 * z
    assert luminosity_distance_mpc(z) == pytest.approx(hubble, rel=1e-2)
    grid = [luminosity_distance_mpc(z_) for z_ in (0.01, 0.1, 0.5, 1.0, 2.0)]
    assert np.all(np.diff(grid) > 0.0)
    # Flat LambdaCDM (H0=70, Om=0.3): D_L(1) = 6607 Mpc to ~0.1%.
    assert luminosity_distance_mpc(1.0) == pytest.approx(6607.0, rel=2e-3)


def test_bridge_validation():
    with pytest.raises(ValueError, match="mass"):
        PhysicalBridge(0.0, 33.0, 0.00775)
    with pytest.raises(ValueError, match="distance"):
        PhysicalBridge(3.0e6, -1.0, 0.00775)
    with pytest.raises(ValueError, match="distance"):
        PhysicalBridge(3.0e6, 0.0, 0.5)
    with pytest.raises(ValueError, match="redshift"):
        PhysicalBridge(3.0e6, 33.0, -0.1)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            PhysicalBridge(bad, 33.0, 0.00775)


def test_bridge_distances_and_shift():
    z = 0.5
    d_l = luminosity_distance_mpc(z)
    bridge = PhysicalBridge(3.0e6, d_l, z)
    assert bridge.distance_a_cm == pytest.approx(bridge.distance_l_cm / (1.0 + z) ** 2)
    assert bridge.solid_angle_scale(100.0) == pytest.approx(
        (100.0 * bridge.r_g_cm / bridge.distance_a_cm) ** 2
    )
    with pytest.raises(ValueError, match="camera radius"):
        bridge.solid_angle_scale(0.0)
    g_inf = np.array([0.5, 1.0, 1.5])
    assert np.allclose(bridge.total_shift(g_inf), g_inf / (1.0 + z))
    assert np.allclose(
        bridge.observed_line_energy(g_inf), g_inf * FE_KA_REST_KEV / (1.0 + z)
    )


@pytest.mark.parametrize("redshift", [0.0, 0.00775, 0.5, 2.0])
def test_bolometric_energy_flux_cancels_to_inverse_square(redshift):
    """F_bolo x D_L^2 is exactly invariant for fixed emitted quantities."""
    d_l = 10.0 if redshift == 0.0 else luminosity_distance_mpc(redshift)
    bridge = PhysicalBridge(3.0e6, d_l, redshift)
    hit_map = _synthetic_hit_map()
    flux = bridge.bolometric_line_energy_flux(hit_map, q=3.0, emitted_norm=2.5)
    reference = PhysicalBridge(3.0e6, 10.0, 0.0).bolometric_line_energy_flux(
        hit_map, q=3.0, emitted_norm=2.5
    )
    assert flux > 0.0
    assert reference > 0.0
    assert flux * d_l**2 == pytest.approx(reference * 10.0**2, rel=1e-14, abs=0.0)


@pytest.mark.parametrize("redshift", [0.0, 0.00775, 0.5, 2.0])
def test_photon_rate_cancels_to_one_plus_z_over_d_l_squared(redshift):
    """N_rate x D_L^2 / (1 + z) is exactly invariant."""
    d_l = 10.0 if redshift == 0.0 else luminosity_distance_mpc(redshift)
    bridge = PhysicalBridge(3.0e6, d_l, redshift)
    hit_map = _synthetic_hit_map()
    rate = bridge.total_line_photon_rate(hit_map, q=3.0, emitted_norm=2.5)
    reference = PhysicalBridge(3.0e6, 10.0, 0.0).total_line_photon_rate(
        hit_map, q=3.0, emitted_norm=2.5
    )
    assert rate > 0.0
    assert reference > 0.0
    assert rate * d_l**2 / (1.0 + redshift) == pytest.approx(
        reference * 10.0**2, rel=1e-14, abs=0.0
    )


def test_photon_and_energy_weights_differ_by_one_g_tot():
    z = 0.3
    bridge = PhysicalBridge(3.0e6, luminosity_distance_mpc(z), z)
    hit_map = _synthetic_hit_map(g_inf_value=0.8)
    centres_p, photon = bridge.line_photon_weights(hit_map, q=3.0)
    centres_e, energy = bridge.line_energy_weights(hit_map, q=3.0)
    assert np.allclose(centres_p, centres_e)
    g_tot = 0.8 / (1.0 + z)
    assert np.all(photon > 0.0)
    assert np.all(energy > 0.0)
    assert np.allclose(energy, photon * g_tot, rtol=1e-14, atol=0.0)
    assert np.allclose(centres_p, g_tot * FE_KA_REST_KEV)


def test_bin_delta_weights_exact_and_out_of_range():
    edges = np.array([1.0, 2.0, 3.0, 4.0])
    centres = np.array([0.5, 1.5, 2.0, 3.999, 4.0, 9.0])
    weights = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    binned = _bin_delta_weights(edges, centres, weights)
    # Edge centres fall in the bin they open; out-of-range centres drop.
    assert np.allclose(binned, [2.0, 3.0, 4.0])
    assert np.sum(binned) == pytest.approx(2.0 + 3.0 + 4.0)


def test_binned_line_flux_conserves_total():
    bridge = PhysicalBridge(3.0e6, 33.0, 0.00775)
    hit_map = _synthetic_hit_map(g_inf_value=1.0)
    edges = np.linspace(0.5, 10.0, 200)
    binned = bridge.binned_line_photon_flux(hit_map, edges, q=3.0, emitted_norm=4.0)
    total = bridge.total_line_photon_rate(hit_map, q=3.0, emitted_norm=4.0)
    assert total > 0.0
    assert np.sum(binned) == pytest.approx(total, rel=1e-14, abs=0.0)


def test_missing_g_inf_or_camera_radius_is_rejected():
    bridge = PhysicalBridge(3.0e6, 33.0, 0.00775)
    hit_map = _synthetic_hit_map()
    hit_map = DiscHitMap(**{**hit_map.__dict__, "g_inf": None})
    with pytest.raises(ValueError, match="g_inf"):
        bridge.line_photon_weights(hit_map)
    hit_map = _synthetic_hit_map()
    hit_map = DiscHitMap(**{**hit_map.__dict__, "camera_radius": None})
    with pytest.raises(ValueError, match="camera_radius"):
        bridge.line_photon_weights(hit_map)


def _trace(a_star, theta_deg, r_o, size, half_width, backend):
    fov = 2.0 * np.arctan(half_width / r_o)
    camera = _camera(a_star, theta_deg, r_o)
    disc = ThinDisc(1.0, a_star, 20.0)
    return trace_disc_image(
        camera, disc, size, size, fov, rtol=RTOL, atol=ATOL, backend=backend
    )


def test_g_inf_filled_and_matches_between_backends():
    python_map = _trace(0.9, 45.0, 40.0, 8, 15.0, BACKEND_PYTHON)
    cpp_map = _trace(0.9, 45.0, 40.0, 8, 15.0, BACKEND_CPP)
    assert python_map.g_inf is not None and cpp_map.g_inf is not None
    both = python_map.hit & cpp_map.hit
    assert np.count_nonzero(both) > 0
    assert np.allclose(python_map.g_inf[both], cpp_map.g_inf[both], rtol=0.0, atol=1e-12)


def test_g_inf_is_finite_observer_g_times_lapse():
    """Schwarzschild: g_inf = sqrt(1 - 2/r_o) x g for a static observer."""
    r_o = 40.0
    hit_map = _trace(0.0, 30.0, r_o, 8, 15.0, BACKEND_CPP)
    lapse = np.sqrt(1.0 - 2.0 / r_o)
    hit = hit_map.hit
    assert np.count_nonzero(hit) > 0
    assert np.allclose(hit_map.g_inf[hit], lapse * hit_map.g[hit], rtol=1e-12, atol=1e-14)


def test_g_inf_face_on_schwarzschild_analytic():
    """Face-on Schwarzschild: g_inf = sqrt(1 - 3/r) exactly."""
    hit_map = _trace(0.0, 0.0, 60.0, 10, 15.0, BACKEND_CPP)
    hit = hit_map.hit
    assert np.count_nonzero(hit) > 0
    analytic = np.sqrt(1.0 - 3.0 / hit_map.r[hit])
    assert np.allclose(hit_map.g_inf[hit], analytic, rtol=1e-9, atol=1e-11)


@pytest.fixture(scope="module")
def camera_radius_pair():
    """r_o = 500 / 1000 M hit maps on the same impact-parameter window."""
    a_star, theta = 0.9, 60.0
    size, half_width = 48, 20.0
    return (
        _trace(a_star, theta, 500.0, size, half_width, BACKEND_CPP),
        _trace(a_star, theta, 1000.0, size, half_width, BACKEND_CPP),
    )


def test_physical_flux_is_independent_of_camera_radius(camera_radius_pair):
    """Absolute line fluxes at r_o = 500 vs 1000 M agree (M6.1 gate).

    With ``ΔΩ_phys = ΔΩ (r_o r_g / D_A)^2`` the camera radius cancels the
    ``1 / r_o^2`` of the disc's angular area on the simulation sky, so
    the absolute photon rate and energy flux must match to the pixel
    sampling of the disc edge.
    """
    map_500, map_1000 = camera_radius_pair
    bridge = PhysicalBridge(3.0e6, 33.0, 0.00775)
    rate_500 = bridge.total_line_photon_rate(map_500, q=3.0)
    rate_1000 = bridge.total_line_photon_rate(map_1000, q=3.0)
    flux_500 = bridge.bolometric_line_energy_flux(map_500, q=3.0)
    flux_1000 = bridge.bolometric_line_energy_flux(map_1000, q=3.0)
    assert rate_500 > 0.0 and rate_1000 > 0.0
    assert flux_500 > 0.0 and flux_1000 > 0.0
    assert rate_500 / rate_1000 == pytest.approx(1.0, rel=1e-3, abs=0.0)
    assert flux_500 / flux_1000 == pytest.approx(1.0, rel=1e-3, abs=0.0)


def test_line_profile_shape_converges_with_camera_radius(camera_radius_pair):
    """Profile moments at r_o = 500 vs 1000 M agree below 1e-3.

    The binned delta-line profile is a Monte-Carlo estimate of the smooth
    profile, so per-bin values carry a pixel-sampling floor of a few
    1e-3; the convergent shape observables are the flux-weighted energy
    moments, which must (and do) converge below 1e-3.
    """
    map_500, map_1000 = camera_radius_pair
    bridge = PhysicalBridge(3.0e6, 33.0, 0.00775)

    def moments(hit_map):
        centres, weights = bridge.line_photon_weights(hit_map, q=3.0)
        mean = np.sum(centres * weights) / np.sum(weights)
        sigma = np.sqrt(np.sum((centres - mean) ** 2 * weights) / np.sum(weights))
        return mean, sigma

    mean_500, sigma_500 = moments(map_500)
    mean_1000, sigma_1000 = moments(map_1000)
    assert mean_500 / mean_1000 == pytest.approx(1.0, rel=5e-4)
    assert sigma_500 / sigma_1000 == pytest.approx(1.0, rel=1e-3)


def test_legacy_hit_map_without_geometric_mass_defaults_to_unit_mass():
    bridge = PhysicalBridge(3.0e6, 33.0, 0.00775)
    legacy = _synthetic_hit_map()
    legacy = DiscHitMap(**{**legacy.__dict__, "geometric_mass": None})
    unit = _synthetic_hit_map()
    assert bridge.total_line_photon_rate(legacy, q=3.0) == pytest.approx(
        bridge.total_line_photon_rate(unit, q=3.0), rel=1e-14, abs=0.0
    )
    bad = DiscHitMap(**{**unit.__dict__, "geometric_mass": 0.0})
    with pytest.raises(ValueError, match="geometric mass"):
        bridge.total_line_photon_rate(bad, q=3.0)


def test_dimensionless_geometry_is_invariant_under_length_rescaling():
    """Raw radii scale with M; conversion uses r/M and r_o/M."""
    bridge = PhysicalBridge(3.0e6, 33.0, 0.00775)
    unit = _synthetic_hit_map(camera_radius=100.0)
    scaled = DiscHitMap(
        **{
            **unit.__dict__,
            "r": unit.r * 4.0,
            "camera_radius": 400.0,
            "geometric_mass": 4.0,
        }
    )
    for q in (0.0, 3.0):
        assert bridge.total_line_photon_rate(scaled, q=q) == pytest.approx(
            bridge.total_line_photon_rate(unit, q=q), rel=1e-14, abs=0.0
        )
        assert bridge.bolometric_line_energy_flux(scaled, q=q) == pytest.approx(
            bridge.bolometric_line_energy_flux(unit, q=q), rel=1e-14, abs=0.0
        )


def test_physical_mass_still_scales_through_gravitational_radius():
    hit_map = _synthetic_hit_map()
    light = PhysicalBridge(3.0e6, 33.0, 0.00775)
    heavy = PhysicalBridge(6.0e6, 33.0, 0.00775)
    scale = (heavy.r_g_cm / light.r_g_cm) ** 2
    assert scale == pytest.approx(4.0, rel=1e-14, abs=0.0)
    assert heavy.total_line_photon_rate(hit_map, q=3.0) == pytest.approx(
        scale * light.total_line_photon_rate(hit_map, q=3.0), rel=1e-14, abs=0.0
    )
    assert heavy.bolometric_line_energy_flux(hit_map, q=0.0) == pytest.approx(
        scale * light.bolometric_line_energy_flux(hit_map, q=0.0), rel=1e-14, abs=0.0
    )


def _scaled_trace(mass, backend):
    fov = 2.0 * np.arctan(15.0 / 40.0)
    camera = CartesianObserver.from_bl(Event(mass, 0.0, 40.0 * mass, np.pi / 4.0), "static")
    disc = ThinDisc(mass, 0.0, 20.0 * mass)
    return trace_disc_image(
        camera, disc, 8, 8, fov, rtol=RTOL, atol=ATOL, backend=backend, workers=1
    )


@pytest.mark.parametrize("backend", [BACKEND_PYTHON, BACKEND_CPP])
@pytest.mark.parametrize("q", [0.0, 3.0])
def test_absolute_line_flux_is_invariant_under_geometric_mass(backend, q):
    """Same dimensionless geometry at M = 1, 2, 10 keeps absolute flux fixed."""
    bridge = PhysicalBridge(3.0e6, 33.390117548548666, 0.00775)
    maps = {mass: _scaled_trace(mass, backend) for mass in (1.0, 2.0, 10.0)}
    reference = maps[1.0]
    assert reference.geometric_mass == pytest.approx(1.0)
    assert np.count_nonzero(reference.hit) > 0
    rate_ref = bridge.total_line_photon_rate(reference, q=q)
    flux_ref = bridge.bolometric_line_energy_flux(reference, q=q)
    assert rate_ref > 0.0
    assert flux_ref > 0.0
    for mass, hit_map in maps.items():
        assert hit_map.geometric_mass == pytest.approx(mass)
        assert hit_map.camera_radius == pytest.approx(40.0 * mass)
        assert np.count_nonzero(hit_map.hit) == np.count_nonzero(reference.hit)
        rate = bridge.total_line_photon_rate(hit_map, q=q)
        flux = bridge.bolometric_line_energy_flux(hit_map, q=q)
        assert rate > 0.0 and flux > 0.0
        assert rate / rate_ref == pytest.approx(1.0, rel=1e-10, abs=0.0)
        assert flux / flux_ref == pytest.approx(1.0, rel=1e-10, abs=0.0)


def test_finite_camera_impact_parameter_differs_from_pinhole_radius():
    """Static Schwarzschild b uses sin α / lapse; the pinhole radius is tan α."""
    r_o = 40.0
    alpha = np.arctan(15.0 / 40.0)
    true_b = static_schwarzschild_impact_parameter(r_o, alpha)
    pinhole_b = pinhole_impact_parameter(r_o, alpha)
    lapse = np.sqrt(1.0 - 2.0 / r_o)
    assert true_b == pytest.approx(r_o * np.sin(alpha) / lapse, rel=1e-14, abs=0.0)
    assert pinhole_b == pytest.approx(r_o * np.tan(alpha), rel=1e-14, abs=0.0)
    ratio = distant_camera_impact_ratio(r_o, alpha)
    assert ratio == pytest.approx(np.cos(alpha) / lapse, rel=1e-14, abs=0.0)
    assert ratio == pytest.approx(0.961, abs=5e-4)
    distant_alpha = np.arctan(15.0 / 1000.0)
    distant = distant_camera_impact_ratio(1000.0, distant_alpha)
    assert abs(distant - 1.0) < abs(ratio - 1.0)
    assert abs(distant - 1.0) < 0.01
