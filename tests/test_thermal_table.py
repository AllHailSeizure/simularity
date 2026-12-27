"""Independent numerical and dimensionless controls for the opt-in table."""
import math
import hashlib
import struct
import pytest

from simularity.ks.backend import native_module
from simularity.transfer.backend import native_available
from simularity.transfer import _thermal_table_data as data
from simularity.transfer.thermal_table import (
    TABLE_CHECKSUM, TABLE_DOMAIN, thermal_fit_status,
    thermal_table_coefficients, thermal_table_log_coefficient,
)
from simularity.transfer.synchrotron import cyclotron_frequency_hz, electron_temperature_k, planck_nu

R_AUDIT = 43e9 / cyclotron_frequency_hz(1000)
SINE = math.sin(math.radians(60))


@pytest.mark.parametrize("theta,expected_j,expected_alpha", [
    (.002, 1.06419125643483e-36, 1.57955162788194e-28),
    (.005, 3.15039792222959e-31, 1.87042164711528e-23),
    (.01, 1.61803597729060e-27, 4.80321778356893e-20),
    (.05, 7.61765467973475e-21, 4.52267495049372e-14),
    (.1, 6.62379644e-19, None),
    (.2, 1.70633578e-17, None),
])
def test_independent_reference(theta, expected_j, expected_alpha):
    j, alpha = thermal_table_coefficients(43e9, 1e5, theta, 1000, SINE)
    assert j == pytest.approx(expected_j, rel=.05, abs=0)
    if expected_alpha is not None:
        assert alpha == pytest.approx(expected_alpha, rel=.05, abs=0)
    assert alpha == pytest.approx(j / planck_nu(43e9, electron_temperature_k(theta)), rel=1e-12, abs=0)


def test_provenance_checksum():
    digest = hashlib.sha256(struct.pack("<" + "i" * len(data.LOG_VALUES), *data.LOG_VALUES)).hexdigest()
    assert digest == TABLE_CHECKSUM
    assert len(data.LOG_VALUES) == data.FINE_COUNT*math.prod(data.FINE_SHAPE)+(data.T_COUNT-data.FINE_COUNT)*math.prod(data.COARSE_SHAPE)


def test_dimensionless_scaling():
    a, _ = thermal_table_coefficients(43e9, 1e5, .05, 1000, SINE)
    b, _ = thermal_table_coefficients(86e9, 3e5, .05, 2000, SINE)
    assert b == pytest.approx(6*a, rel=1e-12, abs=0)


@pytest.mark.parametrize("theta,ratio,angle", [
    (.0019, 15, 60), (.201, 15, 60), (.05, 12.9, 60), (.05, 20.1, 60),
    (.05, 15, 44.9), (.05, 15, 62.6), (.05, 15, 90), (.05, 15, 0),
])
def test_no_extrapolation(theta, ratio, angle):
    with pytest.raises(ValueError, match="outside validated"):
        thermal_table_log_coefficient(theta, ratio, math.sin(math.radians(angle)))


def test_explicit_diagnostic():
    assert thermal_fit_status(.05, 15, SINE) == "table"
    assert thermal_fit_status(.002, 100, SINE) == "cold_risk"
    assert thermal_fit_status(2, 100, SINE) == "approximate_fit"
    assert thermal_fit_status(.05, 15, 0) == "unsupported_angle"


@pytest.mark.skipif(not native_available(), reason="native extension is required")
def test_native_parity():
    native = native_module()
    for theta in (.002, .005, .01, .031, .075, .2):
        for ratio in (13, 13.125, 15.36126, 19.875, 20):
            for angle in (45, 47.6, 60, 61.1, 62.5):
                sine = math.sin(math.radians(angle))
                assert native.thermal_fit_status(theta, ratio, sine) == "table"
                py = thermal_table_log_coefficient(theta, ratio, sine)
                assert native.thermal_table_log_coefficient(theta, ratio, sine) == pytest.approx(py, abs=1e-10)
                args = (ratio * cyclotron_frequency_hz(1000), 1e5, theta, 1000., sine)
                assert native.thermal_table_coefficients(*args) == pytest.approx(thermal_table_coefficients(*args), rel=1e-10, abs=0)
    for theta, ratio, sine in ((.0019,15,SINE),(.1,20.1,SINE),(.2,15,1.0)):
        with pytest.raises(ValueError,match="outside validated"):
            native.thermal_table_log_coefficient(theta, ratio, sine)
        assert native.thermal_fit_status(theta, ratio, sine) == thermal_fit_status(theta, ratio, sine)


@pytest.mark.parametrize("theta,ratio,angle,reference_log", [
    # Converged, held-out reference coordinates including the worst measured
    # cold-interior interpolation errors and cross-resolution stencil points.
    (0.0023095639693789167, 13.5625, 58.4375, -43.178511338623643),
    (0.0022714456520971692, 13.551734776634408, 58.900132104664578, -43.305578279598322),
    (0.0027976671945046353, 13.442824694528321, 62.017776900510356, -39.931326435866659),
    (0.0023095639693789167, 13.4375, 60.9375, -42.50581853133329),
    (0.016825816489570083, 17.374994005480239, 58.883724483346697, -24.278467265959055),
    (0.013206976266787997, 19.94016151610958, 60.494649285782629, -29.533461049643531),
    (0.015709736305098091, 15.684685777541604, 51.936838609650479, -24.376605392081011),
    (0.021827041172255503, 15.727259488319772, 54.891391301753458, -20.503992010354231),
    (0.0034718040323382759, 17.074063506287771, 56.09544853512282, -45.567442265288484),
    (0.0083144164302682757, 13.203980207045676, 60.614904932216803, -26.887936389265512),
    (0.0060434218132784275, 17.171384661673429, 60.78421314599003, -36.75697783431319),
    (0.0038258614200307804, 15.65815352476406, 50.701629443875625, -42.623553018095656),
])
def test_independent_heldout(theta, ratio, angle, reference_log):
    sine = math.sin(math.radians(angle))
    measured = thermal_table_log_coefficient(theta, ratio, sine)
    assert abs(math.expm1(measured - reference_log)) < .05
    if native_available():
        measured_native = native_module().thermal_table_log_coefficient(theta, ratio, sine)
        assert abs(math.expm1(measured_native - reference_log)) < .05


def test_interpolation_continuity_at_resolution_transition():
    theta_knot = .002 * 100 ** (7/16)
    args = (17.3, math.sin(math.radians(58.3)))
    below = thermal_table_log_coefficient(theta_knot * (1-1e-9), *args)
    above = thermal_table_log_coefficient(theta_knot * (1+1e-9), *args)
    assert abs(below-above) < 1e-6
