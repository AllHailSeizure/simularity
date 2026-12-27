"""Pandya/symphony kappa synchrotron coefficients and thermal limit."""

from math import inf, isfinite

import mpmath as mp
import numpy as np
import pytest

from simularity.ks.geometry import Geometry
from simularity.transfer.fluid import FluidState
from simularity.transfer.integrator import integrate_constant_slab
from simularity.transfer.riaf import RiafMedium, RiafPlasma
from simularity.transfer.synchrotron import (
    KappaSynchrotronEmission,
    ThermalSynchrotronEmission,
    kappa_synchrotron_absorptivity,
    kappa_synchrotron_emissivity,
    planck_nu,
    electron_temperature_k,
    thermal_synchrotron_absorptivity,
    thermal_synchrotron_emissivity,
)
from simularity.transfer.units import NU_230GHZ_HZ

NU_43GHZ_HZ = 4.3e10
NU_86GHZ_HZ = 8.6e10
KAPPA_VALUES = (3.5, 4.0, 5.0, 7.0)
PITCH_SINES = (0.2, 0.5, 0.9)
FREQUENCIES_HZ = (NU_43GHZ_HZ, NU_86GHZ_HZ, NU_230GHZ_HZ)
N_E = 1.0e5
THETA_E = 20.0
B_GAUSS = 30.0


@pytest.mark.parametrize("nu_hz", FREQUENCIES_HZ)
@pytest.mark.parametrize("sine", PITCH_SINES)
def test_infinite_kappa_matches_thermal_maxwell_juettner(nu_hz, sine):
    j_thermal = thermal_synchrotron_emissivity(nu_hz, N_E, THETA_E, B_GAUSS, sine)
    a_thermal = thermal_synchrotron_absorptivity(nu_hz, N_E, THETA_E, B_GAUSS, sine)
    assert kappa_synchrotron_emissivity(nu_hz, N_E, THETA_E, B_GAUSS, sine, inf) == j_thermal
    assert kappa_synchrotron_absorptivity(nu_hz, N_E, THETA_E, B_GAUSS, sine, inf) == a_thermal


def test_kappa_hypergeometric_matches_high_precision_reference():
    mp.mp.dps = 40
    kappa = 20.0
    width = 0.0445
    reference = float(
        mp.hyp2f1(kappa - mp.mpf(1) / 3, kappa + 1, kappa + mp.mpf(2) / 3, -kappa * width)
    )
    from simularity.transfer.synchrotron import _kappa_hypergeometric

    assert reference == pytest.approx(2.9977507672251627e-6, rel=1.0e-12)
    assert _kappa_hypergeometric(kappa, width) == pytest.approx(reference, rel=1.0e-12)
    alpha = kappa_synchrotron_absorptivity(
        NU_230GHZ_HZ, N_E, THETA_E, B_GAUSS, 0.7, kappa, width
    )
    assert isfinite(alpha) and alpha > 0.0


def test_kappa_hundred_wide_width_keeps_finite_absorption():
    """log ₂F₁ ≈ −759 underflows if exponentiated before the compensating power."""
    kappa = 100.0
    kappa_width = 20.0
    alpha = kappa_synchrotron_absorptivity(
        NU_230GHZ_HZ, N_E, THETA_E, B_GAUSS, 0.7, kappa, kappa_width
    )
    assert isfinite(alpha) and alpha > 0.0
    assert alpha == pytest.approx(4.194073129919411e-14, rel=1.0e-10)


@pytest.mark.parametrize(
    "kappa,nu_hz,expected_j,expected_alpha",
    [
        (150.0, NU_43GHZ_HZ, 1.814851781245665e-65, 7.709428198668819e-13),
        (150.0, NU_86GHZ_HZ, 3.149118718203671e-69, 2.401905737849711e-13),
        (150.0, NU_230GHZ_HZ, 4.821383276008397e-75, 4.534396385678486e-14),
        (200.0, NU_43GHZ_HZ, 1.510948521128809e-100, 7.816087242470415e-13),
        (200.0, NU_230GHZ_HZ, 1.181087148668738e-114, 4.679499298301270e-14),
    ],
)
def test_kappa_overflowing_asymptotes_preserve_finite_bridge(
    kappa, nu_hz, expected_j, expected_alpha
):
    # Independent 100-digit mpmath evaluation of the original asymptotic
    # formulae (including Gamma and 2F1). Their high-frequency terms exceed
    # float64 at these inputs, although both final coefficients are finite.
    args = (nu_hz, N_E, THETA_E, B_GAUSS, 0.7, kappa, 20.0)
    j = kappa_synchrotron_emissivity(*args)
    alpha = kappa_synchrotron_absorptivity(*args)
    assert j == pytest.approx(expected_j, rel=1.0e-10, abs=0.0)
    assert alpha == pytest.approx(expected_alpha, rel=1.0e-10, abs=0.0)


@pytest.mark.parametrize(
    "kappa,width,expected_log_hyp,expected_alpha",
    [
        (500.0, 0.02, -1198.941085798718, 1.314695193793486e-76),
        (1000.0, 0.01, -2397.891968960857, 9.389075616004727e-97),
        (10000.0, 0.1, -69087.51687015976, 3.852192104331334e-14),
        (20.0, 1.0e16, -784.5801526574592, 1.362828148171339e-38),
        (3.5, 1.0e160, -1171.172130685952, 5.169065679424731e-279),
    ],
)
def test_kappa_incomplete_beta_is_stable_near_one(
    kappa, width, expected_log_hyp, expected_alpha
):
    # Independent 90+ digit mpmath evaluation of the original 2F1 and fit.
    # The first two cases expose near-one connection-formula cancellation;
    # the last two exercise accepted numerical widths rather than a claim
    # of fit accuracy for such plasmas.
    from simularity.transfer.synchrotron import _kappa_log_hypergeometric

    log_hyp = _kappa_log_hypergeometric(kappa, width)
    alpha = kappa_synchrotron_absorptivity(
        NU_230GHZ_HZ, N_E, THETA_E, B_GAUSS, 0.7, kappa, width
    )
    assert log_hyp == pytest.approx(expected_log_hyp, rel=0.0, abs=1.0e-9)
    assert alpha == pytest.approx(expected_alpha, rel=1.0e-10, abs=0.0)


@pytest.mark.parametrize("kappa", KAPPA_VALUES)
@pytest.mark.parametrize("nu_hz", FREQUENCIES_HZ)
@pytest.mark.parametrize("sine", PITCH_SINES)
def test_kappa_coefficients_are_positive_and_non_kirchhoff(kappa, nu_hz, sine):
    j_nu = kappa_synchrotron_emissivity(nu_hz, N_E, THETA_E, B_GAUSS, sine, kappa)
    alpha = kappa_synchrotron_absorptivity(nu_hz, N_E, THETA_E, B_GAUSS, sine, kappa)
    assert isfinite(j_nu) and j_nu > 0.0
    assert isfinite(alpha) and alpha > 0.0
    kirchhoff = j_nu / planck_nu(nu_hz, electron_temperature_k(THETA_E))
    scale = max(abs(alpha), abs(kirchhoff), 1.0e-300)
    assert abs(alpha - kirchhoff) / scale > 1.0e-3


@pytest.mark.parametrize("kappa", [3.0, 2.5, 0.0, -1.0, float("nan")])
def test_invalid_kappa_is_rejected(kappa):
    with pytest.raises(ValueError, match="kappa must be greater than 3"):
        kappa_synchrotron_emissivity(NU_230GHZ_HZ, N_E, THETA_E, B_GAUSS, 0.7, kappa)
    with pytest.raises(ValueError, match="kappa must be greater than 3"):
        kappa_synchrotron_absorptivity(NU_230GHZ_HZ, N_E, THETA_E, B_GAUSS, 0.7, kappa)
    with pytest.raises(ValueError, match="kappa must be greater than 3"):
        KappaSynchrotronEmission(Geometry(1.0, 0.0, 0.0), kappa)


def test_kappa_emission_uses_independent_absorptivity():
    geometry = Geometry(1.0, 0.0, 0.0)
    emission = KappaSynchrotronEmission(geometry, 3.5)
    fluid = FluidState(
        6.0,
        0.0,
        0.0,
        np.array([1.0, 0.0, 0.0, 0.0]),
        n_e=N_E,
        theta_e=THETA_E,
        b_up=np.array([0.0, 0.0, 0.0, B_GAUSS]),
    )
    k_cov = np.array([-1.0, 1.0, 0.0, 0.0])
    coeffs = emission.coefficients(fluid, k_cov, NU_230GHZ_HZ)
    assert coeffs.j_nu > 0.0
    assert coeffs.alpha_nu > 0.0
    kirchhoff = coeffs.j_nu / planck_nu(NU_230GHZ_HZ, electron_temperature_k(THETA_E))
    scale = max(abs(coeffs.alpha_nu), abs(kirchhoff), 1.0e-300)
    assert abs(coeffs.alpha_nu - kirchhoff) / scale > 1.0e-3


def test_infinite_kappa_emission_matches_thermal_evaluator():
    geometry = Geometry(1.0, 0.94, 0.0)
    plasma = RiafPlasma(geometry, n_e0=3.0e5, theta_e0=25.0, b0=40.0, scale_height=0.45)
    fluid = plasma.fluid_state(6.0, 0.0, 0.0)
    k_cov = np.array([-1.0, 0.2, 0.1, 0.3])
    thermal = ThermalSynchrotronEmission(geometry).coefficients(fluid, k_cov, NU_230GHZ_HZ)
    kappa = KappaSynchrotronEmission(geometry, inf).coefficients(fluid, k_cov, NU_230GHZ_HZ)
    assert kappa.j_nu == thermal.j_nu
    assert kappa.alpha_nu == thermal.alpha_nu


def test_thermal_riaf_default_is_unchanged():
    geometry = Geometry(1.0, 0.5, 0.0)
    medium = RiafMedium(RiafPlasma(geometry))
    assert type(medium.emission) is ThermalSynchrotronEmission
    fluid = medium.fluid_state(8.0, 1.0, 0.5)
    coeffs = medium.coefficients(fluid, np.array([-1.0, 0.1, 0.0, 0.2]), NU_230GHZ_HZ)
    thermal = ThermalSynchrotronEmission(geometry).coefficients(
        fluid, np.array([-1.0, 0.1, 0.0, 0.2]), NU_230GHZ_HZ
    )
    assert coeffs.j_nu == thermal.j_nu
    assert coeffs.alpha_nu == thermal.alpha_nu


def test_kappa_slab_uses_independent_source_function():
    j_nu = kappa_synchrotron_emissivity(NU_230GHZ_HZ, N_E, THETA_E, B_GAUSS, 0.7, 3.5)
    alpha = kappa_synchrotron_absorptivity(NU_230GHZ_HZ, N_E, THETA_E, B_GAUSS, 0.7, 3.5)
    intensity, tau = integrate_constant_slab(
        j_nu=j_nu, alpha_nu=alpha, nu_hz=NU_230GHZ_HZ, path_cm=1.0e12, n_steps=32
    )
    kirchhoff_alpha = j_nu / planck_nu(NU_230GHZ_HZ, electron_temperature_k(THETA_E))
    thermal_intensity, _ = integrate_constant_slab(
        j_nu=j_nu,
        alpha_nu=kirchhoff_alpha,
        nu_hz=NU_230GHZ_HZ,
        path_cm=1.0e12,
        n_steps=32,
    )
    assert tau > 0.0
    assert intensity > 0.0
    scale = max(abs(intensity), abs(thermal_intensity), 1.0e-300)
    assert abs(intensity - thermal_intensity) / scale > 1.0e-3


def test_kappa_riaf_medium_emits_on_python_backend():
    geometry = Geometry(1.0, 0.5, 0.0)
    plasma = RiafPlasma(geometry, n_e0=3.0e5, theta_e0=20.0, b0=30.0)
    medium = RiafMedium(plasma, emission=KappaSynchrotronEmission(geometry, 4.0))
    fluid = medium.fluid_state(8.0, 0.0, 0.0)
    coeffs = medium.coefficients(fluid, np.array([-1.0, 0.2, 0.0, 0.4]), NU_86GHZ_HZ)
    assert coeffs.j_nu >= 0.0
    assert coeffs.alpha_nu >= 0.0
