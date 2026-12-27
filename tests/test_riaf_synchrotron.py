"""RIAF fluid normalisation, thermal synchrotron limits and 230 GHz maps."""

import inspect
from math import exp, isfinite, pi, sqrt

import numpy as np
import pytest
from scipy.special import kn

from simularity.ks.geometry import Geometry, metric
from simularity.ks.trace import bl_colatitude
from simularity.transfer.camera import (
    far_field_observer,
    render_riaf_230ghz,
)
from simularity.transfer.integrator import integrate_constant_slab
from simularity.transfer.riaf import (
    B_FIELD_GEOMETRIES,
    RiafPlasma,
    riaf_four_velocity_ks,
)
from simularity.transfer.synchrotron import (
    ThermalSynchrotronEmission,
    cyclotron_frequency_hz,
    electron_temperature_k,
    pitch_angle_sine,
    planck_nu,
    leung_thermal_fit_emissivity,
    leung_thermal_fit_absorptivity,
    thermal_synchrotron_absorptivity,
    thermal_synchrotron_emissivity,
)
from simularity.transfer.units import (
    C_CM_S,
    E_ESU,
    NU_230GHZ_HZ,
    brightness_temperature_planck,
    brightness_temperature_rj,
)

# CI maps use an explicit small grid so the offline suite finishes inside
# the repository time budget. Production renders must pass size themselves.
RIAF_CI_SIZE = 7
RIAF_CI_FOV_M = 18.0
FLUID_NORM_ATOL = 1.0e-8
ORTHO_ATOL = 1.0e-6
B_NORM_RTOL = 1.0e-8


def _sample_events(geometry: Geometry, plasma: RiafPlasma):
    r_stop = plasma.r_stop
    risco = plasma.r_isco
    radii = (
        r_stop + 1.0e-4 * geometry.M,
        0.5 * (r_stop + risco),
        risco,
        6.0 * geometry.M,
        12.0 * geometry.M,
    )
    thetas = (0.35, 0.5 * pi, 2.2)
    phi = 0.4
    events = []
    for radius in radii:
        if radius <= geometry.outer_horizon():
            continue
        for theta in thetas:
            sin_th = np.sin(theta)
            # Cartesian embedding used only as a sampler; the fluid converts back.
            x = (radius * np.cos(phi) - geometry.a * np.sin(phi)) * sin_th
            y = (radius * np.sin(phi) + geometry.a * np.cos(phi)) * sin_th
            z = radius * np.cos(theta)
            events.append((float(x), float(y), float(z), radius, theta))
    return events


@pytest.mark.parametrize("a_star", [0.0, 0.5, 0.94, 0.998])
@pytest.mark.parametrize("b_geometry", list(B_FIELD_GEOMETRIES))
def test_riaf_fluid_normalisation_and_pitch_angle(a_star, b_geometry):
    geometry = Geometry(1.0, a_star, 0.0)
    plasma = RiafPlasma(geometry, b_geometry=b_geometry, b0=25.0)
    k_cov = np.array([-1.0, -0.3, 0.2, 0.4])
    for x, y, z, radius, _theta in _sample_events(geometry, plasma):
        fluid = plasma.fluid_state(x, y, z)
        g = metric(geometry, x, y, z)
        u_norm = float(fluid.u_up @ g @ fluid.u_up)
        assert u_norm == pytest.approx(-1.0, abs=FLUID_NORM_ATOL)
        u_dot_b = float(fluid.u_up @ g @ fluid.b_up)
        assert u_dot_b == pytest.approx(0.0, abs=ORTHO_ATOL)
        b2 = float(fluid.b_up @ g @ fluid.b_up)
        assert b2 >= -1.0e-14
        target_b = plasma.magnetic_strength(radius, bl_colatitude(geometry, x, y, z)[1], fluid.n_e)
        if target_b > 0.0 and b2 > 0.0:
            assert np.sqrt(b2) == pytest.approx(target_b, rel=B_NORM_RTOL)
        sine = pitch_angle_sine(geometry, x, y, z, k_cov, fluid.u_up, fluid.b_up)
        assert 0.0 <= sine <= 1.0
        # Direct four-velocity helper matches the fluid sample.
        velocity = riaf_four_velocity_ks(
            geometry, x, y, z, kappa_k=plasma.kappa_k, kappa_ff=plasma.kappa_ff
        )
        assert float(velocity @ g @ velocity) == pytest.approx(-1.0, abs=FLUID_NORM_ATOL)


def test_plasma_and_synchrotron_are_decoupled():
    """The fluid contract and the emission evaluator can be used separately."""
    geometry = Geometry(1.0, 0.5, 0.0)
    plasma = RiafPlasma(geometry, b_geometry="helical", b0=15.0)
    fluid = plasma.fluid_state(5.0, 1.0, 0.5)
    assert fluid.n_e > 0.0
    assert fluid.theta_e > 0.0
    assert fluid.b_up.shape == (4,)
    emission = ThermalSynchrotronEmission(geometry)
    coeffs = emission.coefficients(fluid, np.array([-1.0, -0.2, 0.1, 0.3]), NU_230GHZ_HZ)
    assert coeffs.j_nu >= 0.0
    assert coeffs.alpha_nu >= 0.0
    # A hand-built sample with the same fields must give the same coefficients.
    clone = type(fluid)(
        fluid.x, fluid.y, fluid.z, fluid.u_up, fluid.n_e, fluid.theta_e, fluid.b_up
    )
    again = emission.coefficients(clone, np.array([-1.0, -0.2, 0.1, 0.3]), NU_230GHZ_HZ)
    assert again.j_nu == pytest.approx(coeffs.j_nu)
    assert again.alpha_nu == pytest.approx(coeffs.alpha_nu)


def test_pitch_angle_handles_zero_field_and_clamps():
    geometry = Geometry(1.0, 0.5, 0.0)
    u_up = np.array([1.2, 0.0, 0.0, 0.0])
    # Renormalise a coordinate-stationary trial vector with the local metric.
    g = metric(geometry, 6.0, 0.0, 0.0)
    u_up = u_up / np.sqrt(-float(u_up @ g @ u_up))
    sine = pitch_angle_sine(
        geometry, 6.0, 0.0, 0.0, np.array([-1.0, 0.0, 0.0, 1.0]), u_up, np.zeros(4)
    )
    assert sine == 0.0
    plasma = RiafPlasma(geometry, b_geometry="vertical", b0=10.0)
    fluid = plasma.fluid_state(6.0, 0.0, 0.0)
    sine = pitch_angle_sine(
        geometry, 6.0, 0.0, 0.0, np.array([-1.0, 0.2, -0.1, 0.3]), fluid.u_up, fluid.b_up
    )
    assert 0.0 <= sine <= 1.0


def test_synchrotron_low_frequency_cube_root_slope():
    n_e, theta_e, b_gauss, sine = 1.0e4, 15.0, 20.0, 0.8
    nu_c = cyclotron_frequency_hz(b_gauss)
    nu_s = (2.0 / 9.0) * nu_c * theta_e * theta_e * sine
    nu_lo = 1.0e-4 * nu_s
    nu_hi = 2.0e-4 * nu_s
    j_lo = thermal_synchrotron_emissivity(nu_lo, n_e, theta_e, b_gauss, sine)
    j_hi = thermal_synchrotron_emissivity(nu_hi, n_e, theta_e, b_gauss, sine)
    assert j_lo > 0.0 and j_hi > 0.0
    slope = np.log(j_hi / j_lo) / np.log(nu_hi / nu_lo)
    assert slope == pytest.approx(1.0 / 3.0, abs=0.05)


def test_synchrotron_high_frequency_exponential_cutoff():
    n_e, theta_e, b_gauss, sine = 1.0e4, 15.0, 20.0, 0.8
    nu_c = cyclotron_frequency_hz(b_gauss)
    nu_s = (2.0 / 9.0) * nu_c * theta_e * theta_e * sine
    # The thermal peak sits near a few tens of ν_s; the cutoff is the
    # stretched exponential exp(−X^{1/3}) of the Leung fitting formula.
    x_mid, x_hi, x_ext = 80.0, 2.0e4, 2.0e5
    j_mid = thermal_synchrotron_emissivity(x_mid * nu_s, n_e, theta_e, b_gauss, sine)
    j_hi = thermal_synchrotron_emissivity(x_hi * nu_s, n_e, theta_e, b_gauss, sine)
    j_ext = thermal_synchrotron_emissivity(x_ext * nu_s, n_e, theta_e, b_gauss, sine)
    assert j_mid > j_hi > j_ext >= 0.0
    # After dividing out the high-X shape ∝ X, the residual follows exp(−X^{1/3}).
    def _cutoff_residual(j_nu, x_ratio):
        shape = (x_ratio ** 0.5 + (2.0 ** (11.0 / 12.0)) * x_ratio ** (1.0 / 6.0)) ** 2
        return j_nu / shape

    r_mid = _cutoff_residual(j_mid, x_mid)
    r_hi = _cutoff_residual(j_hi, x_hi)
    predicted = exp(-(x_hi ** (1.0 / 3.0)) + (x_mid ** (1.0 / 3.0)))
    assert r_hi / r_mid == pytest.approx(predicted, rel=0.05)
    # A power-law decline cannot match that cutoff.
    assert j_hi < 1.0e-6 * j_mid
    assert j_ext < 1.0e-12 * j_mid
    # Extreme frequencies stay finite.
    assert thermal_synchrotron_emissivity(1.0e30, n_e, theta_e, b_gauss, sine) == 0.0
    assert isfinite(leung_thermal_fit_emissivity(1.0e-20, n_e, theta_e, b_gauss, sine))


def test_synchrotron_vanishes_when_pitch_sine_vanishes():
    j_small = thermal_synchrotron_emissivity(NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, 1.0e-8)
    j_zero = thermal_synchrotron_emissivity(NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, 0.0)
    j_open = thermal_synchrotron_emissivity(NU_230GHZ_HZ, 1.0e5, 20.0, 30.0, 0.7)
    assert j_zero == 0.0
    assert j_small < 1.0e-6 * j_open
    assert thermal_synchrotron_emissivity(NU_230GHZ_HZ, 1.0e5, 0.0, 30.0, 0.7) == 0.0
    assert thermal_synchrotron_absorptivity(NU_230GHZ_HZ, 1.0e5, 20.0, 0.0, 0.7) == 0.0


def _direct_leung_emissivity(nu_hz, n_e, theta_e, b_gauss, sine):
    """Independent Leung / Pandya j_ν using ``scipy.special.kn`` for K₂."""
    nu_c = cyclotron_frequency_hz(b_gauss)
    nu_s = (2.0 / 9.0) * nu_c * theta_e * theta_e * sine
    x_ratio = nu_hz / nu_s
    k2 = float(kn(2, 1.0 / theta_e))
    shape = sqrt(x_ratio) + (2.0 ** (11.0 / 12.0)) * x_ratio ** (1.0 / 6.0)
    return (
        n_e
        * sqrt(2.0)
        * pi
        * E_ESU
        * E_ESU
        * nu_s
        / (3.0 * k2 * C_CM_S)
        * (shape * shape)
        * exp(-(x_ratio ** (1.0 / 3.0)))
    )


@pytest.mark.parametrize("theta_e", [1.0, 5.0, 10.0, 20.0])
def test_synchrotron_absolute_emissivity_matches_direct_bessel(theta_e):
    """Absolute j_ν and α_ν must match K₂ from kn, not a cancelled ratio."""
    n_e, b_gauss, sine = 1.0e5, 30.0, 0.7
    nu = NU_230GHZ_HZ
    expected_j = _direct_leung_emissivity(nu, n_e, theta_e, b_gauss, sine)
    j_nu = thermal_synchrotron_emissivity(nu, n_e, theta_e, b_gauss, sine)
    alpha = thermal_synchrotron_absorptivity(nu, n_e, theta_e, b_gauss, sine)
    brightness = planck_nu(nu, electron_temperature_k(theta_e))
    assert expected_j > 0.0
    assert j_nu == pytest.approx(expected_j, rel=1.0e-10)
    assert alpha == pytest.approx(expected_j / brightness, rel=1.0e-10)
    # The inverted kve scaling would suppress both coefficients by exp(−2/Θ_e).
    inverted = expected_j * exp(-2.0 / theta_e)
    assert abs(j_nu - expected_j) < abs(j_nu - inverted)


def test_synchrotron_cold_maxwellian_stays_finite():
    """Explicit legacy fit stress: small Θ_e makes 1/K₂ huge; log-space assembly must stay finite."""
    n_e, theta_e, b_gauss, sine = 1.0e4, 0.05, 20.0, 0.8
    nu_c = cyclotron_frequency_hz(b_gauss)
    nu_s = (2.0 / 9.0) * nu_c * theta_e * theta_e * sine
    nu = 20.0 * nu_s
    expected = _direct_leung_emissivity(nu, n_e, theta_e, b_gauss, sine)
    j_nu = leung_thermal_fit_emissivity(nu, n_e, theta_e, b_gauss, sine)
    alpha = leung_thermal_fit_absorptivity(nu, n_e, theta_e, b_gauss, sine)
    brightness = planck_nu(nu, electron_temperature_k(theta_e))
    assert expected > 0.0
    assert isfinite(j_nu) and j_nu > 0.0
    assert j_nu == pytest.approx(expected, rel=1.0e-8)
    assert alpha == pytest.approx(expected / brightness, rel=1.0e-8)
    # Colder still: kn(2, 1/Θ_e) underflows, but j_ν must remain finite.
    cold_theta = 0.002
    cold_nu = 20.0 * (2.0 / 9.0) * nu_c * cold_theta * cold_theta * sine
    cold_j = leung_thermal_fit_emissivity(cold_nu, n_e, cold_theta, b_gauss, sine)
    assert isfinite(cold_j) and cold_j > 0.0


def test_kirchhoff_optically_thick_core_relaxes_to_planck():
    n_e, theta_e, b_gauss, sine = 5.0e8, 12.0, 40.0, 0.9
    nu = NU_230GHZ_HZ
    j_nu = thermal_synchrotron_emissivity(nu, n_e, theta_e, b_gauss, sine)
    alpha = thermal_synchrotron_absorptivity(nu, n_e, theta_e, b_gauss, sine)
    brightness = planck_nu(nu, electron_temperature_k(theta_e))
    assert alpha == pytest.approx(j_nu / brightness, rel=1.0e-12)
    intensity_inv, tau = integrate_constant_slab(
        j_nu=j_nu, alpha_nu=alpha, nu_hz=nu, path_cm=1.0e18, tau_cut=40.0, n_steps=64
    )
    intensity_nu = intensity_inv * nu ** 3
    assert tau > 20.0
    assert intensity_nu == pytest.approx(brightness * (1.0 - exp(-tau)), rel=1.0e-10)
    assert intensity_nu == pytest.approx(brightness, rel=1.0e-8)


def test_planck_and_brightness_temperature_limits():
    nu = NU_230GHZ_HZ
    hot = 1.0e11
    cold = 5.0
    b_hot = planck_nu(nu, hot)
    b_cold = planck_nu(nu, cold)
    assert b_hot > 0.0
    assert b_cold >= 0.0
    assert brightness_temperature_rj(b_hot, nu) == pytest.approx(hot, rel=1.0e-4)
    assert brightness_temperature_planck(b_hot, nu) == pytest.approx(hot, rel=1.0e-8)
    recovered = brightness_temperature_planck(b_cold if b_cold > 0.0 else 1.0e-40, nu)
    if b_cold > 0.0:
        assert recovered == pytest.approx(cold, rel=1.0e-6)
    assert brightness_temperature_planck(0.0, nu) == 0.0


def test_riaf_render_requires_explicit_resolution():
    size_param = inspect.signature(render_riaf_230ghz).parameters["size"]
    assert size_param.default is inspect.Parameter.empty
    with pytest.raises(TypeError):
        render_riaf_230ghz()
    with pytest.raises(ValueError, match="positive integer"):
        render_riaf_230ghz(size=0, workers=1)
    with pytest.raises(ValueError, match="positive integer"):
        render_riaf_230ghz(size=None, workers=1)


@pytest.fixture(scope="module")
def m87_ci_map():
    return render_riaf_230ghz(
        size=RIAF_CI_SIZE,
        camera_radius=1000.0,
        fov_m=RIAF_CI_FOV_M,
        spin=0.94,
        inclination_deg=60.0,
        workers=1,
        plasma_kwargs={
            "n_e0": 3.0e5,
            "theta_e0": 25.0,
            "b0": 40.0,
            "scale_height": 0.45,
            "kappa_k": 0.85,
            "kappa_ff": 0.25,
            "b_geometry": "toroidal",
        },
    )


def test_m87_230ghz_crescent_shadow_and_photon_ring(m87_ci_map):
    image = m87_ci_map.image
    tb = m87_ci_map.brightness_temperature_rj
    assert image.intensity_nu.shape == (RIAF_CI_SIZE, RIAF_CI_SIZE)
    assert np.all(np.isfinite(tb))
    assert np.all(np.isfinite(m87_ci_map.jy_per_pixel))
    assert np.all(m87_ci_map.brightness_temperature_planck >= 0.0)
    assert tb.max() > 0.0
    assert m87_ci_map.jy_per_pixel.max() > 0.0
    # Brightness temperatures of a 230 GHz RIAF sit well above the CMB and
    # below the electron temperature scale.
    assert 1.0e7 < tb.max() < 5.0e12

    centre = RIAF_CI_SIZE // 2
    shadow = float(tb[centre, centre])
    assert shadow < 0.5 * float(tb.max())

    # Approaching and receding sides of the Doppler-beamed crescent.
    left = float(np.max(tb[:, :centre]))
    right = float(np.max(tb[:, centre + 1 :]))
    assert left != pytest.approx(right, rel=0.02)
    brighter, fainter = (left, right) if left > right else (right, left)
    assert brighter > 1.15 * fainter

    # The n=1 photon ring is a bright ridge around the shadow: the brightest
    # pixel is off-centre, and a mid-radius ring exceeds the shadow pixel.
    peak = np.unravel_index(int(np.argmax(tb)), tb.shape)
    assert peak != (centre, centre)
    ring = []
    for j in range(RIAF_CI_SIZE):
        for i in range(RIAF_CI_SIZE):
            radius = np.hypot(j - centre, i - centre)
            if 1.0 <= radius <= 2.5:
                ring.append(tb[j, i])
    assert ring
    assert max(ring) > 2.0 * max(shadow, 1.0)
    # Exact Planck and Rayleigh–Jeans temperatures agree in this hot, radio limit.
    assert m87_ci_map.brightness_temperature_planck.max() == pytest.approx(
        tb.max(), rel=1.0e-4
    )


def test_far_field_riaf_camera_accepts_gold_scale_radii():
    geometry = Geometry(1.0, 0.94, 0.0)
    near = far_field_observer(geometry, 1000.0, 60.0)
    far = far_field_observer(geometry, 1.0e4, 60.0)
    assert near.r == pytest.approx(1000.0)
    assert far.r == pytest.approx(1.0e4)
