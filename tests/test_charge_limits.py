"""Numerical limits of charged holes and regressions from the charge review."""

from math import inf, nextafter, pi, sqrt

import mpmath as mp
import numpy as np
import pytest

from simularity.bl.geodesic.camera import PhotonLaunch, launch_from_local
from simularity.bl.geodesic.critical import (
    capture_mask_potential,
    horizontal_image_extents_deg,
    kerr_curve,
    shell_constants,
)
from simularity.bl.geodesic.hamiltonian import backward_field, hamiltonian_contraction
from simularity.bl.geodesic.metric import outer_horizon, sigma_delta
from simularity.bl.geodesic.potentials import RayClass, classify_radial, exterior_roots, radial_value
from simularity.bl.geodesic.trace import sky_error, trace_launch, trace_pinhole
from simularity.bl.observer.critical import shell
from simularity.bl.observer.observer import Event, Observer
from simularity.bl.observer.render import trace
from simularity.reference.kerr import sky
from simularity.reference.kerr_ode import sky_pinhole_ode
from simularity.reference.photon_shell import outer_horizon as reference_horizon
from simularity.reference.photon_shell import solve_equatorial_orbit


@pytest.mark.parametrize("scale", [1.0, 2.0**-28, 2.0**-35])
@pytest.mark.parametrize("sign", [-1, 1])
def test_exact_extremality_and_adjacent_floats(scale, sign):
    k = (2**26 + 7) * scale
    m, a, q = 5*k, 3*k, sign*4*k
    assert outer_horizon(m, a, q) == m
    with mp.workdps(40):
        assert reference_horizon(m, a, charge=q) == m
        assert float(reference_horizon(m, a, charge=nextafter(q, 0))) == outer_horizon(m, a, nextafter(q, 0))
    assert outer_horizon(m, a, nextafter(q, 0)) > m
    with pytest.raises(ValueError):
        outer_horizon(m, a, nextafter(q, sign*inf))
    Observer(Event(m, a, m + 2*scale, charge=q))
    xi, eta = shell_constants(m, a, m, q)
    assert classify_radial(m, a, 10*m, 1, 1, xi, eta, q) == (RayClass.CRITICAL, m)


@pytest.mark.parametrize("m,a,q", [(1, .6, .8), (.7, .42, .56), (1.4, .84, 1.12)])
def test_decimal_extremality_at_different_mass_scales(m, a, q):
    assert outer_horizon(m, a, q) == m
    assert outer_horizon(m, a, nextafter(q, 0)) > m
    with pytest.raises(ValueError):
        outer_horizon(m, a, nextafter(q, inf))


@pytest.mark.parametrize("h", [2.0**-28, 2.0**-27, 3*2.0**-28])
def test_extremal_rn_close_to_horizon(h):
    r = 1 + h
    event = Event(1, 0, r, charge=1)
    lapse = h / r
    assert sigma_delta(1, 0, r, 0, 1)[1] == h**2
    for model in ("static", "zamo"):
        observer = Observer(event, model)
        assert observer.lapse == pytest.approx(lapse, rel=1e-14, abs=0)
        assert observer.launch([1, 0, 0]).E == pytest.approx(lapse, rel=1e-14, abs=0)
        ray, g = trace(observer, [1, 0, 0])
        assert ray.ray_class == "escaped" and g == pytest.approx(1/lapse, rel=1e-14)
    falling = Observer(event, "infall")
    assert falling.launch([1, 0, 0]).E == pytest.approx(2)
    assert falling.launch([-1, 0, 0]).E == pytest.approx(lapse**2/2, rel=1e-14, abs=0)
    p = launch_from_local(1, 0, r, pi/2, 1, 0, 0, charge=1)
    assert abs(hamiltonian_contraction(1, 0, r, 1, 0, p.E, 0, p.p_r, 0, 1)) < 1e-14
    # Radial null motion has p_r = E/f and dr/dλ_back = -E, f = (1-1/r)².
    dr, _, _, dp, _ = backward_field(1, 0, p.E, 0, r, pi/2, p.p_r, 0, 1, True, 1)
    assert dr == pytest.approx(-lapse, rel=1e-14, abs=0)
    assert dp == pytest.approx(2/(r*h), rel=1e-14)


@pytest.mark.parametrize("L,inner,outer,phi", [
    (2.0500001, 1.0000000349334605, 1.0000000963485902, -37593779.53953886),
    (2.0500002, 1.0000000538723317, 1.0000002086917645, -16225630.199284216),
])
def test_distinct_near_extremal_turns(L, inner, outer, phi):
    # Roots bracketed at 72 decimal digits for the exact binary64 inputs.
    a, q = .8, .599999999999999
    horizon = outer_horizon(1, a, q)
    roots = exterior_roots(1, a, 1, L, 0, horizon, q)
    assert roots == pytest.approx([inner, outer], rel=0, abs=1e-15)
    kind, turn = classify_radial(1, a, 10, 1, 1, L, 0, q)
    assert kind is RayClass.ESCAPED
    assert turn == pytest.approx(outer, rel=0, abs=1e-15)
    assert classify_radial(1, a, 10, 1, 1, 2.05, 0, q)[0] is RayClass.CAPTURED
    # Follow the escaping orbit through the turn. The unwrapped azimuth
    # comes from separate 55-digit radial quadrature for the same floats.
    pr = sqrt(radial_value(1, a, 1, L, 0, 10, q)) / sigma_delta(1, a, 10, 0, q)[1]
    launch = PhotonLaunch(-1, pr, 0, L, 1, L, 0, (L-a)**2, L, 0)
    ray = trace_launch(1, a, 10, pi/2, 0, launch, charge=q)
    assert ray.ray_class == "escaped" and ray.failure is None
    assert ray.phi == pytest.approx(phi, rel=0, abs=1e-5)
    assert ray.diagnostics.h_max < 1e-10


@pytest.mark.parametrize("spin", [1e-18, -1e-15])
def test_unresolved_shell_width_has_spherical_limit(spin):
    def outline(a):
        return shell(Observer(Event(1, a, 10, charge=.5)), samples=128)

    points = outline(spin)
    np.testing.assert_allclose(points[:, 0], outline(0)[:, 0], rtol=0, atol=1e-14)
    assert np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).max() < .03
    assert np.ptp(points[:, 1]) > .8 and np.ptp(points[:, 2]) > .8
    curve = kerr_curve(1, spin, 10, pi/2, n_psi=32, charge=.5)
    assert len(curve.psi) == 32 and np.ptp(curve.alpha) < 1e-14
    assert curve.alpha[0] == pytest.approx(np.arccos(-outline(0)[0, 0]))


@pytest.mark.parametrize("spin", [1e-14, -1e-7, .05])
def test_low_spin_inclined_shell_relaunches_as_critical(spin):
    zamo = Observer(Event(1, spin, 10, pi/3, charge=.5))
    for direction in shell(zamo, samples=64):
        p = zamo.launch(direction)
        assert classify_radial(1, spin, 10, p.p_r, p.E, p.L, p.Q, .5)[0] is RayClass.CRITICAL


@pytest.mark.parametrize("a,q,r", [(.8, 0, 2.1), (.8, .5, 2.1), (.6, .8, 2)])
def test_incomplete_shadow_cannot_be_reflected_into_forward_image(a, q, r):
    args = 1, a, r, pi/2
    with pytest.raises(ValueError, match="forward pinhole"):
        kerr_curve(*args, n_psi=64, charge=q)
    with pytest.raises(ValueError, match="forward pinhole"):
        horizontal_image_extents_deg(*args, charge=q)
    # The ray classifier and signed all-sky shell still work here.
    assert capture_mask_potential(*args, np.deg2rad(100), 8, 8, q).all()
    radial = shell(Observer(Event(*args, charge=q)), samples=128)[:, 0]
    assert radial.min() < 0 < radial.max()


def test_reference_distinguishes_critical_rn_orbits():
    with mp.workdps(40):
        for r, kind in [("1.99999", "captured"), ("2", "critical"), ("2.00001", "escaped")]:
            ray = sky(1, 0, r, pi/2, 0, 0, 0, 1, tangential=True, charge=1)
            assert ray["class"] == kind
        # The same critical impact parameter b=4 seen from r=10.
        az = mp.mpf("0.36")
        ray = sky(1, 0, 10, mp.pi/2, 0, mp.sqrt(1-az**2), 0, az, charge=1)
        assert ray["class"] == "critical" and mp.almosteq(ray["turn"], 2)


@pytest.mark.parametrize("a,q", [("0.8", "0.5999999999"), ("1e-18", "0.5")])
def test_reference_equatorial_orbit_near_limits(a, q):
    with mp.workdps(40):
        r, xi = solve_equatorial_orbit(1, a, True, charge=q)
        a, q = mp.mpf(a), mp.mpf(q)
        assert r > 1 + mp.sqrt(1 - a*a - q*q)
        P, K = r*r + a*a - a*xi, (xi - a)**2
        assert abs(P**2 - (r*r - 2*r + a*a + q*q)*K) < mp.mpf("1e-35")
        assert abs(4*r*P - 2*(r-1)*K) < mp.mpf("1e-35")


def test_charged_ray_against_independent_hamiltonian_ode():
    args = (1, .8, 10, 1.1, .35, 1.2, .5)
    with mp.workdps(16):
        ref = sky_pinhole_ode(*args, charge=.5, dps=16)
    ray = trace_pinhole(*args, charge=.5)
    assert ray.ray_class == "escaped" and ray.failure is None
    assert sky_error(ray, float(ref["theta"]), float(ref["phi"])) < 1e-9


@pytest.mark.parametrize("a,theta,phi", [
    (0, 1.9012352029197936, 3.183145566417442),
    (.9, 1.9878589230070325, 3.2649809848806632),
    (-.5, 1.860911389046055, 3.1487389014221576),
])
def test_uncharged_sky_before_charge_support(a, theta, phi):
    # Simularity 6461536, including both spin signs and a radial turn.
    ray = trace_pinhole(1, a, 10, 1.1, .35, 1.2, .5)
    assert ray.ray_class == "escaped" and sky_error(ray, theta, phi) < 1e-11
