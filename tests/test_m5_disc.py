"""Thin-disc kinematics, equatorial crossings and redshift validation."""

from math import cos, isfinite, pi, radians, sin, sqrt

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from simularity.bl.geodesic.critical import equatorial_photon_radius
from simularity.bl.geodesic.hamiltonian import POLE_EPSILON, backward_field
from simularity.bl.geodesic.metric import horizon_discriminant, outer_horizon
from simularity.bl.geodesic.potentials import classify_radial, radial_offset
from simularity.bl.observer.observer import Event, Observer
from simularity.ks.camera import CartesianObserver
from simularity.ks.charts import BLEvent, bl_to_ks
from simularity.ks.geometry import Geometry
from simularity.ks.trace import constants_from_ks
from simularity.disc.disc import (
    ThinDisc,
    circular_equatorial_velocity,
    four_velocity_norm,
    ks_disc_four_velocity,
    r_isco,
)
from simularity.disc.trace import inner_stop_radius, outer_stop_radius, trace_disc_hit

RTOL = 1e-10
ATOL = 1e-12


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def _equatorial_ks(geometry, radius, phi=0.0):
    return bl_to_ks(geometry, BLEvent(0.0, radius, 0.5 * pi, phi))


def _classify(observer, direction):
    camera = observer if isinstance(observer, CartesianObserver) else CartesianObserver.from_bl(
        observer.event, observer.model, observer.beta if observer.model == "boost" else None
    )
    launch = camera.launch(direction)
    constants = constants_from_ks(
        camera.geometry, camera.event.x, camera.event.y, camera.event.z, launch.p_cov
    )
    kind, _turn = classify_radial(
        camera.geometry.M,
        camera.geometry.a,
        constants.r,
        constants.p_r,
        constants.E,
        constants.L,
        constants.Q,
        0.0,
    )
    return kind.value


def _bl_disc_hit(observer, direction, disc, *, rtol=RTOL, atol=ATOL):
    """Independent Boyer–Lindquist equator search for the same camera ray."""
    event = observer.event
    launch = observer.launch(direction)
    mass, spin = event.M, event.a
    freeze = abs(event.theta - 0.5 * pi) <= 1e-14 and abs(launch.p_theta) <= 1e-14
    if freeze:
        raise AssertionError("BL spot check expects a non-equatorial ray")
    hemisphere = 1 if event.theta <= 0.5 * pi else -1
    chi = event.theta if hemisphere == 1 else pi - event.theta
    p_chi = launch.p_theta if hemisphere == 1 else -launch.p_theta
    state = np.array([event.r - mass, chi, event.phi, launch.p_r, p_chi], dtype=float)
    disc_h = horizon_discriminant(mass, spin, 0.0)
    offset = radial_offset(mass, spin, launch.E, launch.L)
    r_inner = inner_stop_radius(disc)
    r_outer = max(200.0, 4.0 * event.r, disc.r_out) + mass
    order = 0
    lam = 0.0
    for _ in range(24):
        def rhs(_t, current, hemisphere=hemisphere):
            return backward_field(
                mass,
                spin,
                launch.E,
                launch.L,
                float(current[0]) + mass,
                float(current[1]),
                float(current[3]),
                float(current[4]),
                hemisphere,
                False,
                0.0,
            )

        def equator(_t, current):
            return float(current[1]) - 0.5 * pi

        equator.terminal = True
        equator.direction = 0.0

        def inner(_t, current):
            return float(current[0]) + mass - r_inner

        inner.terminal = True
        inner.direction = -1.0

        def outer(_t, current):
            return float(current[0]) + mass - r_outer

        outer.terminal = True
        outer.direction = 1.0

        def pole(_t, current):
            return float(current[1]) - POLE_EPSILON

        pole.terminal = True
        pole.direction = -1.0

        solution = solve_ivp(
            rhs,
            (lam, 1.0e6),
            state,
            method="DOP853",
            rtol=rtol,
            atol=atol,
            events=[equator, inner, outer, pole],
            dense_output=False,
            max_step=0.2,
        )
        fired = None
        current = solution.y[:, -1]
        for index, times in enumerate(solution.t_events):
            if len(times):
                fired = index
                current = solution.y_events[index][-1]
                lam = float(times[-1])
                break
        if fired == 3:
            hemisphere *= -1
            state = np.array(current, dtype=float)
            state[1] = POLE_EPSILON
            state[4] *= -1.0
            continue
        if fired != 0:
            return None
        radius = float(current[0]) + mass
        phi = float(current[2])
        if disc.r_isco <= radius <= disc.r_out:
            u_t, u_phi = circular_equatorial_velocity(mass, spin, radius)
            k_u_obs = -1.0
            k_u_disc = -launch.E * u_t + launch.L * u_phi
            return radius, phi, k_u_obs / k_u_disc, order
        order += 1
        hemisphere *= -1
        state = np.array(current, dtype=float)
        state[1] = 0.5 * pi
        state[4] *= -1.0
    return None


@pytest.mark.parametrize("a_star", [0.0, 0.5, 0.9, -0.5, -0.9])
def test_disc_four_velocity_is_timelike_unit(a_star):
    disc = ThinDisc(1.0, a_star, 24.0)
    geometry = disc.geometry()
    radii = [disc.r_isco, disc.r_isco + 0.5, 12.0, 24.0]
    for radius in radii:
        for phi in (0.0, 0.7, 2.4):
            event = _equatorial_ks(geometry, radius, phi)
            velocity = ks_disc_four_velocity(geometry, event.x, event.y)
            norm = four_velocity_norm(geometry, event.x, event.y, velocity)
            assert norm == pytest.approx(-1.0, abs=2e-14)


def test_isco_limits():
    assert r_isco(1.0, 0.0) == pytest.approx(6.0, abs=0.0)
    assert r_isco(2.0, 0.0) == pytest.approx(12.0, abs=0.0)
    prograde = [r_isco(1.0, spin) for spin in (0.9, 0.99, 0.999, 1.0 - 1e-6)]
    retrograde = [r_isco(1.0, spin) for spin in (-0.9, -0.99, -0.999, -1.0 + 1e-6)]
    assert prograde[0] > prograde[1] > prograde[2] > prograde[3]
    assert retrograde[0] < retrograde[1] < retrograde[2] < retrograde[3]
    assert prograde[-1] == pytest.approx(1.0, abs=2e-2)
    assert retrograde[-1] == pytest.approx(9.0, abs=2e-4)
    assert r_isco(1.0, 0.9) < r_isco(1.0, 0.0) < r_isco(1.0, -0.9)


@pytest.mark.parametrize("a_star", [3.746227170463187e-12, -3.746227170463187e-12])
def test_small_spin_isco_roundoff(a_star):
    radius = r_isco(1.0, a_star)
    assert isfinite(radius)
    assert radius == pytest.approx(6.0, abs=1e-12)
    disc = ThinDisc(1.0, a_star, 20.0)
    assert disc.r_isco == pytest.approx(6.0, abs=1e-12)


def test_charge_and_spin_domain():
    with pytest.raises(ValueError, match="charge"):
        ThinDisc(1.0, 0.0, 20.0, charge=0.2)
    with pytest.raises(ValueError, match="charge"):
        ThinDisc(1.0, 0.3, 20.0, charge=-0.1)
    with pytest.raises(ValueError, match="a_star"):
        ThinDisc(1.0, 1.0, 20.0)
    with pytest.raises(ValueError, match="a_star"):
        ThinDisc(1.0, -1.0, 20.0)
    with pytest.raises(ValueError, match="a_star"):
        r_isco(1.0, 1.2)
    camera = CartesianObserver(Geometry(1.0, 0.0, 0.3), 0.0, 0.0, 40.0, model="static")
    with pytest.raises(ValueError, match="charge"):
        trace_disc_hit(camera, camera.pointing(), ThinDisc(1.0, 0.0, 20.0), rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("a_star", [0.0, 0.6, 0.9, -0.9, 0.99, -0.99])
def test_inner_and_outer_stops(a_star):
    disc = ThinDisc(1.0, a_star, 18.0)
    geometry = disc.geometry()
    inner = inner_stop_radius(disc)
    r_photon = min(
        equatorial_photon_radius(disc.M, disc.a, True),
        equatorial_photon_radius(disc.M, disc.a, False),
    )
    assert geometry.outer_horizon() < inner < r_photon
    assert inner < disc.r_isco
    outer = outer_stop_radius(disc, 40.0)
    assert outer > max(200.0, disc.r_out)


def test_face_on_static_schwarzschild_redshift():
    mass = 1.0
    r_o = 50.0
    disc = ThinDisc(mass, 0.0, 20.0)
    camera = CartesianObserver(Geometry(mass, 0.0, 0.0), 0.0, 0.0, r_o, model="static")
    hits = []
    for alpha in (0.15, 0.20, 0.30, 0.40):
        direction = _unit([-cos(alpha), sin(alpha), 0.0])
        hit = trace_disc_hit(camera, direction, disc, rtol=RTOL, atol=ATOL)
        assert hit.hit
        expected = sqrt(1.0 - 3.0 * mass / hit.r) / sqrt(1.0 - 2.0 * mass / r_o)
        assert hit.g == pytest.approx(expected, rel=0.0, abs=2e-12)
        assert 0.0 <= hit.mu_em <= 1.0
        hits.append(hit)
    assert hits[0].r < hits[-1].r


def test_face_on_redshift_approaches_asymptotic_value():
    mass = 1.0
    disc = ThinDisc(mass, 0.0, 20.0)
    residuals = []
    for r_o in (40.0, 120.0, 400.0):
        camera = CartesianObserver(Geometry(mass, 0.0, 0.0), 0.0, 0.0, r_o, model="static")
        hit = None
        for alpha in (8.0 / r_o, 12.0 / r_o, 16.0 / r_o, 20.0 / r_o, 0.15, 0.25):
            direction = _unit([-cos(alpha), sin(alpha), 0.0])
            candidate = trace_disc_hit(camera, direction, disc, rtol=RTOL, atol=ATOL)
            if candidate.hit:
                hit = candidate
                break
        assert hit is not None and hit.hit
        finite = sqrt(1.0 - 3.0 * mass / hit.r) / sqrt(1.0 - 2.0 * mass / r_o)
        asymptotic = sqrt(1.0 - 3.0 * mass / hit.r)
        assert hit.g == pytest.approx(finite, rel=0.0, abs=5e-12)
        residuals.append(abs(hit.g - asymptotic))
    assert residuals[0] > residuals[1] > residuals[2]


@pytest.mark.parametrize(
    "spin, model, theta, direction",
    [
        (0.0, "static", radians(60.0), [-0.97, 0.24, 0.0]),
        (0.7, "zamo", radians(65.0), [-0.95, 0.20, 0.10]),
        (0.0, "infall", radians(60.0), [-0.97, 0.24, 0.0]),
    ],
)
def test_boyer_lindquist_spot_check(spin, model, theta, direction):
    disc = ThinDisc(1.0, spin, 20.0)
    observer = Observer(Event(1.0, spin, 40.0, theta, 0.3), model)
    direction = _unit(direction)
    hit = trace_disc_hit(observer, direction, disc, rtol=RTOL, atol=ATOL)
    independent = _bl_disc_hit(observer, direction, disc)
    assert hit.hit
    assert independent is not None
    radius, phi, g, order = independent
    assert hit.r == pytest.approx(radius, rel=0.0, abs=2e-8)
    assert hit.phi == pytest.approx(phi, rel=0.0, abs=2e-8)
    assert hit.g == pytest.approx(g, rel=0.0, abs=2e-8)
    assert hit.order == order


def test_equatorial_observer_edge_cases():
    disc = ThinDisc(1.0, 0.0, 20.0)
    observer = Observer(Event(1.0, 0.0, 40.0, 0.5 * pi, 0.0), "static")
    camera = CartesianObserver.from_bl(observer.event, "static")
    assert abs(camera.event.z) < 1e-12

    equatorial = _unit([-1.0, 0.0, 0.0])
    launch = camera.launch(equatorial)
    assert abs(launch.p_cov[3]) < 1e-12
    hit = trace_disc_hit(camera, equatorial, disc, rtol=RTOL, atol=ATOL)
    assert hit.hit
    assert hit.r == pytest.approx(disc.r_out, abs=1e-9)
    assert hit.order == 0
    assert hit.mu_em == pytest.approx(0.0, abs=1e-12)

    inclined = _unit([-0.9877, 0.1562, 0.0])
    launch = camera.launch(inclined)
    assert abs(launch.p_cov[3]) > 1e-6
    hit = trace_disc_hit(camera, inclined, disc, rtol=RTOL, atol=ATOL)
    assert hit.hit
    assert disc.r_isco <= hit.r <= disc.r_out
    assert hit.order == 0


@pytest.mark.parametrize("r_out", [13.0, 15.5])
def test_exact_equatorial_outer_edge_roundoff(r_out):
    disc = ThinDisc(1.0, 0.0, r_out)
    observer = Observer(Event(1.0, 0.0, 40.0, 0.5 * pi, 0.0), "static")
    camera = CartesianObserver.from_bl(observer.event, "static")
    direction = _unit([-1.0, 0.0, 0.0])
    launch = camera.launch(direction)
    assert abs(launch.p_cov[3]) < 1e-12
    hit = trace_disc_hit(camera, direction, disc, rtol=RTOL, atol=ATOL)
    assert hit.hit
    assert hit.r == pytest.approx(disc.r_out, abs=1e-12)
    assert hit.order == 0
    assert hit.mu_em == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "a_star, r_obs",
    [
        (0.3, 3.045076371622597),
        (-0.5, 3.325665231466419),
    ],
)
def test_exact_equatorial_inner_edge_roundoff(a_star, r_obs):
    disc = ThinDisc(1.0, a_star, 20.0)
    observer = Observer(Event(1.0, a_star, r_obs, 0.5 * pi, 0.0), "static")
    camera = CartesianObserver.from_bl(observer.event, "static")
    direction = _unit([1.0, 0.0, 0.0])
    launch = camera.launch(direction)
    assert abs(launch.p_cov[3]) < 1e-12
    hit = trace_disc_hit(camera, direction, disc, rtol=RTOL, atol=ATOL)
    assert hit.hit
    assert hit.r == pytest.approx(disc.r_isco, abs=1e-12)
    assert hit.order == 0
    assert hit.mu_em == pytest.approx(0.0, abs=1e-12)


def test_schwarzschild_turning_point_inside_gap_hits_disc():
    disc = ThinDisc(1.0, 0.0, 15.0)
    observer = Observer(Event(1.0, 0.0, 40.0, radians(75.0), 0.0), "static")
    direction = np.array([-cos(0.129), -sin(0.129), 0.0])
    camera = CartesianObserver.from_bl(observer.event, "static")
    launch = camera.launch(direction)
    constants = constants_from_ks(
        camera.geometry, camera.event.x, camera.event.y, camera.event.z, launch.p_cov
    )
    kind, turn = classify_radial(
        1.0, 0.0, constants.r, constants.p_r, constants.E, constants.L, constants.Q, 0.0
    )
    assert kind.value == "escaped"
    assert turn is not None and 3.0 < turn < 4.0
    hit = trace_disc_hit(observer, direction, disc, rtol=RTOL, atol=ATOL)
    assert hit.hit
    assert hit.order == 1
    assert hit.r == pytest.approx(7.51, abs=0.02)


@pytest.mark.parametrize(
    "a_star, direction, r_hit",
    [
        (0.5, [-0.99334238, -0.10303753, -0.05151876], 4.322),
        (-0.9, [-0.9926567, 0.05409747, 0.10819493], 8.815),
    ],
)
def test_kerr_turning_point_inside_gap_hits_disc(a_star, direction, r_hit):
    disc = ThinDisc(1.0, a_star, 15.0)
    observer = Observer(Event(1.0, a_star, 40.0, radians(75.0), 0.0), "static")
    direction = _unit(direction)
    camera = CartesianObserver.from_bl(observer.event, "static")
    launch = camera.launch(direction)
    constants = constants_from_ks(
        camera.geometry, camera.event.x, camera.event.y, camera.event.z, launch.p_cov
    )
    kind, turn = classify_radial(
        camera.geometry.M,
        camera.geometry.a,
        constants.r,
        constants.p_r,
        constants.E,
        constants.L,
        constants.Q,
        0.0,
    )
    assert kind.value == "escaped"
    assert turn is not None and turn < disc.r_isco
    hit = trace_disc_hit(observer, direction, disc, rtol=RTOL, atol=ATOL)
    assert hit.hit
    assert hit.order >= 1
    assert hit.r == pytest.approx(r_hit, abs=0.02)


def test_higher_order_lensed_hit():
    disc = ThinDisc(1.0, 0.0, 15.0)
    observer = Observer(Event(1.0, 0.0, 40.0, radians(75.0), 0.0), "static")
    direction = _unit([-0.98877108, 0.14943813, 0.0])
    hit = trace_disc_hit(observer, direction, disc, rtol=RTOL, atol=ATOL)
    assert hit.hit
    assert hit.order >= 1
    assert disc.r_isco <= hit.r <= disc.r_out


def test_vacuum_captured_ray_hits_disc_before_horizon():
    disc = ThinDisc(1.0, 0.0, 15.0)
    observer = Observer(Event(1.0, 0.0, 40.0, radians(75.0), 0.0), "static")
    direction = _unit([-0.99875026, 0.04997917, 0.0])
    assert _classify(observer, direction) == "captured"
    hit = trace_disc_hit(observer, direction, disc, rtol=RTOL, atol=ATOL)
    assert hit.hit
    assert disc.r_isco <= hit.r <= disc.r_out
    assert hit.g > 0.0


def test_moving_and_zamo_observers():
    disc = ThinDisc(1.0, 0.9, 20.0)
    direction = _unit([-0.97, 0.24, 0.0])
    records = {}
    for model, beta in (("zamo", None), ("static", None), ("boost", (0.1, 0.0, 0.15))):
        observer = Observer(Event(1.0, 0.9, 40.0, radians(60.0), 0.0), model, beta)
        hit = trace_disc_hit(observer, direction, disc, rtol=RTOL, atol=ATOL)
        assert hit.hit
        assert hit.g > 0.0
        records[model] = hit
    assert records["zamo"].g != pytest.approx(records["boost"].g, abs=1e-6)
    assert records["static"].g != pytest.approx(records["zamo"].g, abs=1e-8)
