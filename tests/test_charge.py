"""Black-hole charge is independent of the neutral photon's Carter Q."""

import json
from dataclasses import replace
from math import cos, pi, sin, sqrt

import mpmath as mp
import numpy as np
import pytest

from simularity.bl.geodesic.camera import launch_from_pinhole
from simularity.bl.geodesic.configs import CONFIGS
from simularity.bl.geodesic.critical import (
    capture_mask_curve,
    capture_mask_potential,
    equatorial_photon_radius,
    kerr_curve,
    spherical_photon_orbit,
)
from simularity.bl.geodesic.hamiltonian import backward_field
from simularity.bl.geodesic.metric import metric_at, outer_horizon
from simularity.bl.geodesic.potentials import RayClass, classify_radial, radial_coefficients, radial_value
from simularity.bl.geodesic.render import render_configuration
from simularity.bl.geodesic.render_identity import configuration_parameters
from simularity.bl.geodesic.trace import sky_error, trace_pinhole
from simularity.bl.observer.critical import shell
from simularity.bl.observer.observer import Event, Observer
from simularity.bl.observer.render import export, trace
from simularity.bl.observer.validate import validate_archive
from simularity.reference.kerr import sky, sky_pinhole
from simularity.reference.kerr_ode import _field
from simularity.reference.photon_shell import solve_equatorial_orbit


def test_charge_bound_and_exterior():
    assert outer_horizon(1, 0, charge=-0.8) == pytest.approx(1.6)
    assert outer_horizon(2, 1.2, charge=1.6) == 2
    assert outer_horizon(1, 0.9, charge=0.4) == pytest.approx(1 + sqrt(0.03))
    for q in (0.61, -0.61, np.inf, np.nan):
        with pytest.raises(ValueError):
            Observer(Event(1, 0.8, 10, charge=q))
        with pytest.raises(ValueError):
            trace_pinhole(1, 0.8, 10, pi / 2, 0, 0, 0, charge=q)
    for event in (Event(0, 0, 10, charge=0.1), Event(1, 0, 1.5, charge=0.8)):
        with pytest.raises(ValueError):
            Observer(event)
    # A static camera here is outside the charged horizon, inside the uncharged one.
    Observer(Event(1, 0, 1.8, charge=0.8), "static")


def test_rn_extremal_photon_sphere_and_transition():
    assert spherical_photon_orbit(1, 1) == (2, 4)
    for b, expected in ((3.99, "captured"), (4, "critical"), (4.01, "escaped")):
        kind, _ = classify_radial(1, 0, 10, 1, 1, b, 0, charge=1)
        assert kind.value == expected
    # At b=4 an uncharged Schwarzschild hole captures the same incoming ray.
    assert classify_radial(1, 0, 10, 1, 1, 4, 0)[0] is RayClass.CAPTURED
    assert classify_radial(1, 0, 2, 0, 1, 4, 0, charge=1) == (RayClass.CRITICAL, 2)


@pytest.mark.parametrize("charge", [0, 0.4, 1])
def test_radial_reference_spherical_symmetry(charge):
    with mp.workdps(40):
        args = (1, 0, 5, 1.1, 0.35)
        assert sky(*args, 1, 0, 0, charge=charge)["class"] == "captured"
        ray = sky(*args, -1, 0, 0, charge=charge)
        assert ray["class"] == "escaped" and ray["turn"] is None
        assert float(ray["theta"]) == 1.1 and float(ray["phi"]) == 0.35
        assert mp.almosteq(ray["Mino"] * ray["E"] * 5, 1)


@pytest.mark.parametrize("E", [0, 0.75])
def test_carter_polynomial(E):
    a, L, Q, charge = -0.5, 2.1, 0.13, -0.7
    r = 5.25
    expected = ((r*r + a*a)*E - a*L)**2 - (
        r*r - 2*r + a*a + charge**2
    ) * (Q + (L - a*E)**2)
    coeffs = radial_coefficients(1, a, E, L, Q, charge)
    assert np.polyval(coeffs, r) * (E**2 or 1) == pytest.approx(expected, rel=1e-14)
    assert radial_value(1, a, E, L, Q, r, charge) == pytest.approx(expected, rel=1e-14)


def test_metric_and_hamiltonian_against_high_precision_derivatives():
    a, r, t, q = 0.7, 2.9, 0.9, 0.6
    g = metric_at(1, a, r, sin(t), cos(t), charge=q)
    block = np.array([[g.g_tt, g.g_tphi], [g.g_tphi, g.g_phph]])
    inverse = np.array([[g.gtt, g.gtphi], [g.gtphi, g.gphph]])
    np.testing.assert_allclose(block @ inverse, np.eye(2), rtol=0, atol=1e-14)
    args = (1, a, 0.8, -1.7)
    got = backward_field(*args, r, t, 0.3, -0.4, 1, False, charge=q)
    with mp.workdps(40):
        ref = _field(*map(mp.mpf, args), charge=mp.mpf(q))
        expected = ref(0, list(map(mp.mpf, (r, t, 0, 0.3, -0.4))))
    np.testing.assert_allclose(got, list(map(float, expected)), rtol=0, atol=1e-14)


@pytest.mark.parametrize("a,q", [(0, 0.8), (0.9, 0.4), (-0.6, 0.8)])
def test_sky_to_infinity_against_separated_reference(a, q):
    args = (1, a, 10, 1.1, 0.35, 1.2, 0.5)
    with mp.workdps(30):
        reference = sky_pinhole(*args, charge=q, dps=30)
    assert reference["class"] == "escaped"
    for radius in (13, 200):
        ray = trace_pinhole(*args, charge=q, handoff_r=radius)
        assert ray.ray_class == "escaped" and ray.failure is None
        assert sky_error(ray, float(reference["theta"]), float(reference["phi"])) < 1e-10
        assert ray.turn == pytest.approx(float(reference["turn"]), abs=1e-11, rel=0)
        assert ray.diagnostics.h_max < 1e-10 and ray.w_error < 1e-11


@pytest.mark.parametrize("a,q", [(0, 0.7), (0, 1), (0.8, 0.5), (-0.6, 0.8)])
def test_charged_shadow_and_infall(a, q):
    event = Event(1, a, 6, charge=q)
    falling = Observer(event, "infall")
    np.testing.assert_allclose((falling.metric @ falling.u)[[0, 2, 3]], [-1, 0, 0], atol=1e-13)
    assert falling.u @ falling.metric @ falling.u == pytest.approx(-1, abs=1e-13)
    zamo = Observer(event)
    for direction in shell(zamo, samples=64)[::4]:
        ray, g = trace(zamo, direction)
        assert ray.ray_class == "critical" and np.isnan(g)


@pytest.mark.parametrize("a", [0, 0.6, -0.6])
@pytest.mark.parametrize("model", ["prograde", "retrograde"])
def test_charged_orbits(a, model):
    q = 0.7
    pro = model == "prograde"
    edge = equatorial_photon_radius(1, a, pro, charge=q)
    with mp.workdps(40):
        expected, _ = solve_equatorial_orbit(1, a, pro, charge=q)
    assert edge == pytest.approx(float(expected), abs=1e-13, rel=0)
    with pytest.raises(ValueError):
        Observer(Event(1, a, edge, charge=q), model)
    assert not Observer(Event(1, a, edge + 0.01, charge=q), model).stable
    r = 10
    orbit = Observer(Event(1, a, r, charge=q), model)
    assert orbit.stable
    omega = orbit.u[3] / orbit.u[0]
    assert abs(r**4 * omega**2 - (r - q*q) * (1 - a * omega)**2) < 1e-12


def test_charged_static_mask_matches_spherical_orbits():
    args = (1, -0.6, 8, pi / 3)
    curve = kerr_curve(*args, charge=0.6, n_psi=256)
    analytic = capture_mask_curve(curve, 20, 20, pi / 2)
    traced = capture_mask_potential(*args, pi / 2, 20, 20, charge=0.6)
    np.testing.assert_array_equal(analytic, traced)
    for x, y in zip(curve.x[::32], curve.y[::32]):
        p = launch_from_pinhole(*args, x, y, charge=0.6)
        assert classify_radial(1, -0.6, 8, p.p_r, p.E, p.L, p.Q, charge=0.6)[0] == RayClass.CRITICAL


def test_charge_sign_and_zero_default():
    args = (1, 0.5, 8, 1.23, 0.4, 1, 0.5)
    uncharged = trace_pinhole(*args)
    assert uncharged == trace_pinhole(*args, charge=0)
    charged = trace_pinhole(*args, charge=0.7)
    assert charged == trace_pinhole(*args, charge=-0.7)
    assert sky_error(charged, uncharged.theta, uncharged.phi) > 1e-3


def test_static_render_passes_charge_to_workers(monkeypatch):
    cfg = replace(CONFIGS["C2"], charge=1, spacetime="reissner-nordstrom")
    monkeypatch.setitem(CONFIGS, cfg.name, cfg)
    assert configuration_parameters(cfg.name)["charge"] == 1
    image = render_configuration(cfg, 8, 8, rtol=1e-8, atol=1e-10, workers=1)
    # At r=10, sin(alpha) = 4 * (1 - 1/10) / 10. Only the central four pixels fit.
    assert image["n_captured"] == 4 and image["n_escaped"] == 60


@pytest.mark.parametrize("a", [0, 0.5])
def test_archive_identity_and_frequency(tmp_path, a):
    for charge in (0, 0.8, -0.8):
        observer = Observer(Event(1, a, 5, pi / 3, charge=charge), "static")
        data = export(tmp_path, observer, 3, pi / 2, outward=True)
        with np.load(tmp_path / "fields.npz") as fields:
            identity = json.loads(fields["identity"].item())
            assert identity["event"]["charge"] == charge
        expected = 1 / sqrt(1 - (10 - charge**2) / (25 + a**2 / 4))
        np.testing.assert_allclose(data["g"], expected, rtol=1e-13)
        rows, counts = validate_archive(tmp_path / "fields.npz")
        assert "static frequency" in rows
        assert counts["escaped"] == 9 and all(error <= limit for error, limit in rows.values())
