"""Offline sample-level checks for the opt-in MAD jet-sheath mask."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from simularity.ks.geometry import Geometry, metric
from simularity.transfer.backend import native_grmhd_available, native_grmhd_medium, native_medium, resolve_grmhd_backend
from simularity.transfer.fluid import TransferCoefficients
from simularity.transfer.grmhd.coords import CoordinateMap, native_to_cartesian
from simularity.transfer.grmhd.hdf5 import GrmhdDump
from simularity.transfer.grmhd.mad import (
    MadJetSheathMedium,
    MadJetSheathPlasma,
    V3_DENSITY_FLOOR,
    V3_ENERGY_FLOOR,
)
from simularity.transfer.grmhd.medium import GrmhdPlasma, GrmhdMedium

SPIN = 0.9375
GAMMA = 4.0 / 3.0
GEOMETRY = Geometry(1.0, SPIN)
RADIUS = 10.0
NATIVE_POINT = (math.log(RADIUS), 0.1, 0.7)
N = (4, 8, 4)
START = (math.log(1.5), 0.0, 0.0)
DX = ((math.log(1000.0) - START[0]) / N[0], 1.0 / N[1], 2.0 * math.pi / N[2])


def make_dump(*, rho=1.0, uu=0.1, radial_u=0.2, radial_b=0.2, system="mks"):
    coords = CoordinateMap(system, SPIN, 0.3, startx1=START[0])
    sample = np.array([rho, uu, radial_u, 0.0, 0.0, radial_b, 0.0, 0.0])
    primitives = np.broadcast_to(sample, N + (8,)).copy()
    return GrmhdDump(primitives, coords, *N, START, DX, 1.5, 1000.0, GAMMA)


def sample(plasma, native=NATIVE_POINT):
    return plasma.fluid_state(*native_to_cartesian(plasma.dump.coords, plasma.geometry, *native))


def assert_dark(fluid):
    assert fluid.n_e == 0.0
    assert fluid.theta_e == 0.0
    np.testing.assert_array_equal(fluid.b_up, np.zeros(4))


def test_accepts_unbound_magnetized_nonfloor_cell_and_heats_electrons():
    dump = make_dump()
    plasma = MadJetSheathPlasma(dump, GEOMETRY, m_unit_g=1.0e24)
    fluid = sample(plasma)
    assert fluid.n_e > 0.0 and fluid.theta_e > 0.0
    gcov = metric(GEOMETRY, fluid.x, fluid.y, fluid.z)
    assert float(fluid.u_up @ gcov @ fluid.u_up) == pytest.approx(-1.0, abs=1e-12)
    assert float(fluid.u_up @ gcov @ fluid.b_up) == pytest.approx(0.0, abs=1e-12)
    sigma = float(fluid.b_up @ gcov @ fluid.b_up) / plasma.units.b_unit**2
    assert sigma == pytest.approx(4.0)
    h = 1.0 + GAMMA * 0.1
    assert -h * float(gcov[0] @ fluid.u_up) > 1.0
    warmer = sample(MadJetSheathPlasma(dump, GEOMETRY, r_high=1.0, r_low=1.0))
    assert warmer.theta_e > fluid.theta_e

    # The ordinary disc/funnel adapter retains its default sigma_cut=1.
    assert_dark(sample(GrmhdPlasma(dump, GEOMETRY)))
    assert json.loads(json.dumps(plasma.sheath_metadata()))["sigma_max"] == 10.0


@pytest.mark.parametrize(
    "fields,cuts",
    [
        ({"uu": 0.001, "radial_u": 0.0}, {}),  # bound despite finite B and density
        ({"radial_b": 0.005}, {}),  # below sigma_min
        ({"radial_b": 1.0}, {}),  # high-sigma numerical funnel
        ({}, {"sigma_max": 2.0}),  # configurable upper cut
        ({}, {"sigma_min": 5.0}),  # configurable lower cut
        ({"rho": 0.5 * V3_DENSITY_FLOOR * RADIUS**(-1.5),
          "uu": 0.1 * V3_DENSITY_FLOOR * RADIUS**(-1.5),
          "radial_b": 0.1 * math.sqrt(V3_DENSITY_FLOOR * RADIUS**(-1.5))}, {}),
        ({"uu": 0.5 * V3_ENERGY_FLOOR * RADIUS**(-2.5)}, {}),
    ],
)
def test_rejects_bound_low_high_sigma_and_geometric_floors(fields, cuts):
    assert_dark(sample(MadJetSheathPlasma(make_dump(**fields), GEOMETRY, **cuts)))


@pytest.mark.parametrize("system", ["mks", "fmks"])
@pytest.mark.parametrize("theta_native", [0.0, 0.0001, 0.9999, 1.0])
def test_physical_axis_exclusion_on_both_poles(system, theta_native):
    plasma = MadJetSheathPlasma(make_dump(system=system), GEOMETRY)
    assert_dark(sample(plasma, (math.log(RADIUS), theta_native, 0.7)))


def test_density_floor_cut_uses_code_units_not_physical_scale():
    rho = 1.5 * V3_DENSITY_FLOOR * RADIUS**(-1.5)
    # Keep sigma=1, Bernoulli unbound and the UU floor well below this sample.
    dump = make_dump(rho=rho, uu=0.1 * rho, radial_b=math.sqrt(rho) / RADIUS)
    assert_dark(sample(MadJetSheathPlasma(dump, GEOMETRY, m_unit_g=1e24)))
    tolerant = MadJetSheathPlasma(dump, GEOMETRY, density_floor_factor=1.0, m_unit_g=1e24)
    assert sample(tolerant).n_e > 0.0
    assert_dark(sample(MadJetSheathPlasma(dump, GEOMETRY, m_unit_g=1e26)))


@pytest.mark.parametrize("kwargs", [
    {"sigma_min": 10.0, "sigma_max": 10.0},
    {"sigma_max": 101.0}, {"sigma_min": -1.0},
    {"polar_axis_min_rad": 0.0}, {"polar_axis_min_rad": math.pi / 2},
    {"density_floor_factor": 0.9}, {"energy_floor_factor": float("nan")},
])
def test_invalid_sheath_parameters_raise(kwargs):
    with pytest.raises(ValueError):
        MadJetSheathPlasma(make_dump(), GEOMETRY, **kwargs)


def test_masked_sample_stays_dark_even_with_custom_emission_and_native_requests():
    def always_emit(fluid, k_cov, nu_hz):
        return TransferCoefficients(2.0, 0.3)

    valid = MadJetSheathMedium(MadJetSheathPlasma(make_dump(), GEOMETRY), emission=always_emit)
    funnel = MadJetSheathMedium(
        MadJetSheathPlasma(make_dump(radial_b=1.0), GEOMETRY), emission=always_emit
    )
    k_cov = np.array([-1.0, 0.0, 0.0, 1.0])
    assert valid.coefficients(sample(valid.plasma), k_cov, 230e9).j_nu == 2.0
    assert funnel.coefficients(sample(funnel.plasma), k_cov, 230e9) == TransferCoefficients(0.0, 0.0)
    assert resolve_grmhd_backend("python", valid) == "python"
    if native_grmhd_available():
        for backend in ("auto", "native", "cpp"):
            assert resolve_grmhd_backend(backend, valid) == "cpp"
        assert type(native_medium(valid)).__name__ == "PyTransferMedium"
    else:
        for backend in ("auto", "native", "cpp"):
            with pytest.raises(ImportError):
                resolve_grmhd_backend(backend, valid)
    with pytest.raises(ValueError, match="backend must be"):
        resolve_grmhd_backend("typo", valid)
    with pytest.raises(ValueError, match="requires Python transfer"):
        native_grmhd_medium(valid)
    with pytest.raises(ValueError, match="requires Python transfer"):
        native_grmhd_medium(GrmhdMedium(valid.plasma))
    with pytest.raises(ValueError, match="requires MadJetSheathPlasma"):
        MadJetSheathMedium(GrmhdPlasma(make_dump(), GEOMETRY))


def test_render_and_single_ray_respect_jet_mask_under_native_alias():
    from simularity.ks.camera import pinhole_view
    from simularity.transfer.camera import far_field_observer, render_medium_image
    from simularity.transfer.integrator import integrate_ray, launch_state

    # A custom evaluator which would emit if the fluid mask were bypassed.
    plasma = MadJetSheathPlasma(make_dump(radial_b=20.0), GEOMETRY)
    medium = MadJetSheathMedium(plasma, emission=lambda *args: TransferCoefficients(1e-25, 0.0))
    observer = far_field_observer(GEOMETRY, 100.0, 30.0)
    state = launch_state(observer, pinhole_view(0.0, 0.0))
    ray = integrate_ray(
        GEOMETRY, state, observer.u, medium,
        r_g_cm=plasma.units.r_g_cm, nu_obs_hz=230e9,
        r_obs=100.0, r_stop=GEOMETRY.outer_horizon() + 1e-4,
        r_escape=100.0, r_emit=1000.0, lam_max=300.0,
        observer=observer, backend="native",
    )
    assert ray.intensity_nu == 0.0
    image = render_medium_image(
        observer, medium, size=1, fov_m=2.0,
        r_g_cm=plasma.units.r_g_cm, distance_cm=1e25,
        nu_obs_hz=230e9, backend="native", workers=1,
    )
    np.testing.assert_array_equal(image.intensity_nu, np.zeros((1, 1)))


def test_reference_fluid_state_maps_native_coordinates_once(monkeypatch):
    plasma = MadJetSheathPlasma(make_dump(system="fmks"), GEOMETRY)
    original = plasma.native_coordinates
    position = native_to_cartesian(plasma.dump.coords, plasma.geometry, *NATIVE_POINT)
    expected = plasma.fluid_state(*position)
    calls = []

    def count(*xyz):
        calls.append(xyz)
        return original(*xyz)

    monkeypatch.setattr(plasma, "native_coordinates", count)
    observed = plasma.fluid_state(*position)
    assert len(calls) == 1
    assert observed.n_e == expected.n_e and observed.theta_e == expected.theta_e
    np.testing.assert_array_equal(observed.u_up, expected.u_up)
    np.testing.assert_array_equal(observed.b_up, expected.b_up)

    # Public custom interpolation overrides must still take effect.
    monkeypatch.setattr(plasma, "interpolated_primitives", lambda *xyz: None)
    assert_dark(plasma.fluid_state(*position))


def _native_mad_or_skip():
    from simularity.ks.backend import native_module
    try:
        native = native_module()
    except ImportError:
        pytest.skip("native extension required")
    assert hasattr(native, "GrmhdSheathCuts"), "rebuild the native extension for MAD sheath support"
    return native


@pytest.mark.parametrize("system", ["mks", "fmks"])
@pytest.mark.parametrize("fields,cuts,native_point,selected", [
    ({}, {}, NATIVE_POINT, True),
    ({"uu": .001, "radial_u": 0.0}, {}, NATIVE_POINT, False),
    ({"radial_b": .005}, {}, NATIVE_POINT, False),
    ({"radial_b": 1.0}, {}, NATIVE_POINT, False),
    ({}, {"sigma_max": 2.0}, NATIVE_POINT, False),
    ({}, {"sigma_min": 5.0}, NATIVE_POINT, False),
    ({"rho": .5 * V3_DENSITY_FLOOR * RADIUS**(-1.5)}, {}, NATIVE_POINT, False),
    ({"uu": .5 * V3_ENERGY_FLOOR * RADIUS**(-2.5)}, {}, NATIVE_POINT, False),
    ({}, {}, (math.log(RADIUS), .0001, .7), False),
    ({}, {}, (math.log(RADIUS), .9999, .7), False),
    ({}, {}, (math.log(2000.), .1, .7), False),
])
def test_native_sheath_field_and_mask_parity(system, fields, cuts, native_point, selected):
    _native_mad_or_skip()
    plasma = MadJetSheathPlasma(make_dump(system=system, **fields), GEOMETRY, **cuts)
    medium = MadJetSheathMedium(plasma)
    xyz = native_to_cartesian(plasma.dump.coords, GEOMETRY, *native_point)
    ref = medium.fluid_state(*xyz)
    cpp = native_grmhd_medium(medium).fluid_state(*xyz)
    assert (ref.n_e > 0.0) == selected
    assert (cpp["n_e"] > 0.0) == selected
    if not selected:
        assert cpp["n_e"] == cpp["theta_e"] == 0.0
        np.testing.assert_array_equal(cpp["b_up"], np.zeros(4))
    else:
        assert cpp["n_e"] == pytest.approx(ref.n_e, rel=1e-12, abs=0.)
        assert cpp["theta_e"] == pytest.approx(ref.theta_e, rel=1e-11, abs=0.)
    np.testing.assert_allclose(cpp["u_up"], ref.u_up, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(cpp["b_up"], ref.b_up, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("frequency", [43e9, 86e9, 230e9])
@pytest.mark.parametrize("kappa", [None, 3.5, math.inf])
def test_native_sheath_frequency_image_parity(frequency, kappa):
    _native_mad_or_skip()
    from simularity.transfer.camera import far_field_observer, render_medium_image
    from simularity.transfer.synchrotron import KappaSynchrotronEmission

    plasma = MadJetSheathPlasma(make_dump(), GEOMETRY, m_unit_g=1e24)
    emission = None if kappa is None else KappaSynchrotronEmission(GEOMETRY, kappa)
    medium = MadJetSheathMedium(plasma, emission=emission)
    assert resolve_grmhd_backend("native", medium) == "cpp"
    observer = far_field_observer(GEOMETRY, 100., 30.)
    kwargs = dict(size=2, fov_m=14., r_g_cm=plasma.units.r_g_cm,
                  distance_cm=1e25, nu_obs_hz=frequency, n_sub=2, workers=1)
    ref = render_medium_image(observer, medium, backend="python", **kwargs)
    out = render_medium_image(observer, medium, backend="native", **kwargs)
    assert ref.intensity_nu.max() > 0.0 and ref.optical_depth.max() > 0.0
    np.testing.assert_allclose(out.intensity_nu, ref.intensity_nu, rtol=1e-5, atol=0.)
    np.testing.assert_allclose(out.optical_depth, ref.optical_depth, rtol=1e-5, atol=0.)
    assert out.flux_jy == pytest.approx(ref.flux_jy, rel=1e-5, abs=0.)


def test_native_sheath_kappa_mask_dark_and_does_not_dispatch_subclasses():
    _native_mad_or_skip()
    from simularity.transfer.camera import far_field_observer, render_medium_image
    from simularity.transfer.synchrotron import KappaSynchrotronEmission

    plasma = MadJetSheathPlasma(make_dump(radial_b=20.0), GEOMETRY)
    emission = KappaSynchrotronEmission(GEOMETRY, 3.5, 20.)
    medium = MadJetSheathMedium(plasma, emission=emission)
    observer = far_field_observer(GEOMETRY, 100., 30.)
    image = render_medium_image(observer, medium, size=1, fov_m=2.,
        r_g_cm=plasma.units.r_g_cm, distance_cm=1e25, nu_obs_hz=43e9, backend="native", workers=1)
    np.testing.assert_array_equal(image.intensity_nu, np.zeros((1, 1)))
    np.testing.assert_array_equal(image.optical_depth, np.zeros((1, 1)))

    class CustomMedium(MadJetSheathMedium):
        pass

    class CustomPlasma(MadJetSheathPlasma):
        pass

    for custom in (CustomMedium(plasma, emission=emission),
                   MadJetSheathMedium(CustomPlasma(make_dump(), GEOMETRY), emission=emission),
                   GrmhdMedium(plasma, emission=emission)):
        assert resolve_grmhd_backend("native", custom) == "cpp"
        assert type(native_medium(custom)).__name__ == "PyTransferMedium"
        with pytest.raises(ValueError, match="requires Python transfer"):
            native_grmhd_medium(custom)


def test_native_mad_instance_interpolation_override_keeps_custom_callback(monkeypatch):
    _native_mad_or_skip()
    from simularity.transfer.camera import far_field_observer, render_medium_image
    from simularity.transfer.synchrotron import KappaSynchrotronEmission

    plasma = MadJetSheathPlasma(make_dump(), GEOMETRY, m_unit_g=1e24)
    medium = MadJetSheathMedium(plasma, emission=KappaSynchrotronEmission(GEOMETRY, 3.5))
    observer = far_field_observer(GEOMETRY, 100., 30.)
    kwargs = dict(size=1, fov_m=2., r_g_cm=plasma.units.r_g_cm, distance_cm=1e25,
                  nu_obs_hz=43e9, workers=1)
    emitting = render_medium_image(observer, medium, backend="native", **kwargs)
    assert emitting.intensity_nu[0, 0] > 0.0
    monkeypatch.setattr(plasma, "interpolated_primitives", lambda *xyz: None)
    assert resolve_grmhd_backend("python", medium) == "python"
    for backend in ("auto", "native", "cpp"):
        assert resolve_grmhd_backend(backend, medium) == "cpp"
    assert type(native_medium(medium)).__name__ == "PyTransferMedium"
    with pytest.raises(ValueError, match="requires Python transfer"):
        native_grmhd_medium(medium)
    dark = render_medium_image(observer, medium, backend="native", **kwargs)
    np.testing.assert_array_equal(dark.intensity_nu, np.zeros((1, 1)))
    np.testing.assert_array_equal(dark.optical_depth, np.zeros((1, 1)))
