"""Cartesian null geodesics, capture classification and horizon crossing."""

from math import acos, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from simularity.bl.geodesic.angles import great_circle
from simularity.bl.geodesic.camera import PhotonLaunch
from simularity.bl.geodesic.metric import outer_horizon, sigma_delta
from simularity.bl.geodesic.potentials import RayClass, classify_radial, exterior_roots, radial_value
from simularity.bl.geodesic.trace import trace_launch as bl_trace_launch
from simularity.bl.observer.observer import Event, Observer
from simularity.bl.observer.render import trace as bl_trace
from simularity.ks.camera import CartesianObserver
from simularity.ks.charts import BLEvent, bl_to_ks, jacobian_bl_to_ks, transform_covector_bl_to_ks
from simularity.ks.geometry import Geometry, inverse_metric, kerr_radius, principal_null_vector
from simularity.ks.integrator import (
    hamiltonian_rhs,
    hamiltonian_rhs_metric,
    integrate_hamiltonian,
    pack_state,
    radius_event,
)
from simularity.ks.render import export, trace
from simularity.ks.trace import (
    CHART_BOYER_LINDQUIST,
    CHART_KERR_SCHILD,
    bl_colatitude,
    constants_from_ks,
    trace_launch,
    trace_observer,
)


RTOL = 1e-10
ATOL = 1e-12


def _ks_from_bl_launch(geometry, r, theta, phi, p_bl):
    ks = bl_to_ks(geometry, BLEvent(0.0, r, theta, phi))
    jac = jacobian_bl_to_ks(geometry, r, theta, phi)
    p_ks = transform_covector_bl_to_ks(jac, np.asarray(p_bl, dtype=float))
    return ks, p_ks


def test_hamiltonian_matches_metric_derivatives_and_conserves_pt():
    geometry = Geometry(1.0, 0.5, 0.6)
    x, y, z = 2.4, -1.1, 0.7
    p = np.array([-1.1, 0.3, -0.4, 0.2])
    fast = np.array(hamiltonian_rhs(geometry, x, y, z, *p))
    dx, dp = hamiltonian_rhs_metric(geometry, x, y, z, p)
    np.testing.assert_allclose(fast[:4], dx, atol=1e-14)
    np.testing.assert_allclose(fast[4:], dp, atol=1e-14)
    assert fast[4] == 0.0


def test_forward_principal_null_crosses_outer_horizon():
    geometry = Geometry(1.0, 0.9, 0.0)
    state0 = pack_state(0.0, 3.0, 0.9, 0.0, [-1.0, -1.0, 0.0, 0.0])
    event = radius_event(geometry, 1.2, direction=-1.0, name="interior")
    result = integrate_hamiltonian(
        geometry, state0, orientation="forward", rtol=1e-13, atol=1e-14, events=[event]
    )
    assert result.success and result.event == "interior"
    assert result.lam == pytest.approx(1.8, abs=1e-12)
    np.testing.assert_allclose(result.state[:4], [1.8, 1.2, 0.9, 0.0], atol=1e-12)
    np.testing.assert_allclose(result.state[4:], [-1.0, -1.0, 0.0, 0.0], atol=1e-12)
    ginv = inverse_metric(geometry, 1.2, 0.9, 0.0)
    assert abs(result.state[4:] @ ginv @ result.state[4:]) < 1e-12
    assert kerr_radius(1.2, 0.9, 0.0, 0.9) == pytest.approx(1.2)
    # Cross the horizon itself on the way.
    horizon = radius_event(geometry, geometry.outer_horizon(), direction=-1.0, name="horizon")
    mid = integrate_hamiltonian(
        geometry, state0, orientation="forward", rtol=1e-13, atol=1e-14, events=[horizon]
    )
    assert mid.success
    assert mid.lam == pytest.approx(3.0 - geometry.outer_horizon(), abs=1e-12)


def test_nonprincipal_charged_horizon_crossing_matches_reference():
    geometry = Geometry(1.0, 0.5, 0.6)
    p = np.array([-1.0, -0.859305468237774, 0.523449088627038, 0.0])
    state0 = pack_state(0.0, 3.0, 0.5, 0.0, p)
    ginv = inverse_metric(geometry, 3.0, 0.5, 0.0)
    assert abs(p @ ginv @ p) < 1e-14
    ell_dot_p = float(principal_null_vector(geometry, 3.0, 0.5, 0.0) @ p)
    assert abs(ell_dot_p) == pytest.approx(0.140694531762226, abs=1e-12)
    uncharged = inverse_metric(Geometry(1.0, 0.5, 0.0), 3.0, 0.5, 0.0)
    assert 0.5 * float(p @ uncharged @ p) == pytest.approx(-3.959e-4, abs=5e-8)

    horizon = radius_event(geometry, geometry.outer_horizon(), direction=-1.0, name="horizon")
    interior = radius_event(geometry, 1.3, direction=-1.0, name="interior")
    at_horizon = integrate_hamiltonian(
        geometry, state0, orientation="forward", rtol=1e-13, atol=1e-14, events=[horizon]
    )
    at_interior = integrate_hamiltonian(
        geometry, state0, orientation="forward", rtol=1e-13, atol=1e-14, events=[interior]
    )
    assert at_horizon.success and at_interior.success
    assert at_horizon.lam == pytest.approx(1.740868763289581, abs=2e-10)
    np.testing.assert_allclose(
        at_horizon.state[:4],
        [2.194953570932306, 1.046999592432717, 1.338951624639742, 0.0],
        atol=2e-10,
    )
    np.testing.assert_allclose(
        at_horizon.state[4:],
        [-1.0, -0.964509601582911, 0.676760819298472, 0.0],
        atol=2e-10,
    )
    assert at_interior.lam == pytest.approx(2.193088205358436, abs=2e-10)
    np.testing.assert_allclose(
        at_interior.state[:4],
        [3.077454098873224, 0.261126100943214, 1.368142229231374, 0.0],
        atol=2e-10,
    )
    np.testing.assert_allclose(
        at_interior.state[4:],
        [-1.0, -1.301266227778535, 0.841289788765112, 0.0],
        atol=2e-10,
    )
    assert at_interior.diagnostics.null_max < 1e-10
    assert at_interior.diagnostics.e_max_abs < 1e-12
    assert at_interior.diagnostics.l_max_abs < 1e-10
    assert at_interior.diagnostics.n_eval > 0 and at_interior.diagnostics.n_steps > 0

    def rhs(_lam, state):
        return np.array(
            hamiltonian_rhs(
                geometry,
                float(state[1]),
                float(state[2]),
                float(state[3]),
                float(state[4]),
                float(state[5]),
                float(state[6]),
                float(state[7]),
            )
        )

    reference = solve_ivp(
        rhs, (0.0, 2.193088205358436), state0, method="Radau", rtol=1e-12, atol=1e-13
    )
    assert reference.success
    np.testing.assert_allclose(reference.y[:, -1], at_interior.state, atol=5e-10)


@pytest.mark.parametrize(
    "event,direction",
    [
        (Event(1.0, 0.9, 10.0, pi / 2, 0.0), (1.0, 0.0, 0.0)),
        (Event(1.0, 0.9, 10.0, 1.1, 0.35, 0.4), (0.3, 0.4, sqrt(1.0 - 0.09 - 0.16))),
        (Event(1.0, -0.6, 8.0, pi / 3, 0.2, 0.5), (0.2, -0.3, sqrt(1.0 - 0.04 - 0.09))),
        (Event(0.0, 0.0, 10.0), (1.0, 0.0, 0.0)),
    ],
)
def test_escaped_sky_matches_boyer_lindquist(event, direction):
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    bl = Observer(event, "static" if event.M else "zamo")
    ks = CartesianObserver.from_bl(event, bl.model)
    ray_bl, g_bl = bl_trace(bl, direction, RTOL, ATOL)
    ray_ks, g_ks = trace(ks, direction, RTOL, ATOL, chart=CHART_KERR_SCHILD)
    assert ray_bl.ray_class == ray_ks.ray_class == "escaped"
    assert great_circle(ray_ks.theta, ray_ks.phi, ray_bl.theta, ray_bl.phi) < 1e-8
    assert g_ks == pytest.approx(g_bl, rel=0, abs=1e-12)
    selectable, _ = trace(bl, direction, RTOL, ATOL, backend="python", chart=CHART_BOYER_LINDQUIST)
    assert selectable.ray_class == "escaped"
    assert great_circle(selectable.theta, selectable.phi, ray_bl.theta, ray_bl.phi) < 1e-12


def test_boyer_lindquist_chart_honors_requested_handoff_radius():
    # Codex regression: r_o = 10, handoff_r = 40. The BL path used to drop
    # the requested radius and report the default handoff at 200.
    event = Event(1.0, 0.0, 10.0)
    bl = Observer(event, "static")
    direction = (1.0, 0.0, 0.0)
    requested, _ = trace(
        bl, direction, RTOL, ATOL, backend="python", chart=CHART_BOYER_LINDQUIST, handoff_r=40.0
    )
    assert requested.ray_class == "escaped" and requested.failure is None
    assert requested.handoff_r == pytest.approx(40.0)
    default, _ = trace(bl, direction, RTOL, ATOL, backend="python", chart=CHART_BOYER_LINDQUIST)
    assert default.ray_class == "escaped"
    assert default.handoff_r == pytest.approx(200.0)
    sampled, g = trace(
        bl,
        (-1.0, 0.0, 0.0),
        RTOL,
        ATOL,
        backend="python", chart=CHART_BOYER_LINDQUIST,
        sample_captured=True,
    )
    assert sampled.ray_class == "captured" and np.isnan(g)
    assert sampled.diagnostics is not None and sampled.diagnostics.n_eval > 0
    budgeted = trace_observer(
        bl,
        (0.3, 0.4, sqrt(1.0 - 0.09 - 0.16)),
        chart=CHART_BOYER_LINDQUIST,
        rtol=RTOL,
        atol=ATOL,
        handoff_r=40.0,
        lam_max=1e-6,
    )
    assert budgeted.ray_class == "unresolved" and budgeted.failure
    with pytest.raises(ValueError, match="nfev_max"):
        trace_observer(
            bl,
            direction,
            chart=CHART_BOYER_LINDQUIST,
            nfev_max=20_000,
        )


@pytest.mark.parametrize("z_sign", [1.0, -1.0])
def test_outward_polar_cap_ray_beyond_handoff_reaches_the_tail(z_sign):
    # Codex regression: r_o = 10, handoff_r = 8, polar cap, looking outward.
    # The old event r - handoff_r stayed positive and exhausted the budget.
    geometry = Geometry(1.0, 0.9, 0.0)
    camera = CartesianObserver(geometry, 0.0, 0.0, 10.0 * z_sign, "static")
    launch = camera.launch(camera.pointing(outward=True))
    ray = trace_launch(
        camera, launch.p_cov, rtol=RTOL, atol=ATOL, handoff_r=8.0, lam_max=80.0, nfev_max=20_000
    )
    assert ray.ray_class == "escaped" and ray.failure is None
    assert ray.handoff_r is not None and ray.handoff_r >= 16.0 - 1e-8
    expected_theta = 0.0 if z_sign > 0.0 else pi
    assert ray.theta == pytest.approx(expected_theta, abs=1e-12)
    near = CartesianObserver.from_bl(
        Event(1.0, 0.9, 10.0, 1e-5 if z_sign > 0.0 else pi - 1e-5, 0.0), "static"
    )
    near_launch = near.launch(near.pointing(outward=True))
    near_ray = trace_launch(
        near, near_launch.p_cov, rtol=RTOL, atol=ATOL, handoff_r=8.0, lam_max=80.0, nfev_max=20_000
    )
    far_ray = trace_launch(
        near, near_launch.p_cov, rtol=RTOL, atol=ATOL, handoff_r=40.0, lam_max=80.0, nfev_max=20_000
    )
    assert near_ray.ray_class == far_ray.ray_class == "escaped"
    assert near_ray.failure is None and far_ray.failure is None
    assert great_circle(near_ray.theta, near_ray.phi, far_ray.theta, far_ray.phi) < 1e-8
    bl, _g = bl_trace(
        Observer(near.bl_event, "static"), near.pointing(outward=True), RTOL, ATOL
    )
    assert bl.ray_class == "escaped"
    assert great_circle(near_ray.theta, near_ray.phi, bl.theta, bl.phi) < 1e-7


def test_nonradial_axis_ray_does_not_take_the_polar_shortcut():
    # Codex regression: an on-axis camera already past 2 * handoff_r looking
    # off the radial direction must not return the pole. The straight-line
    # sky of local direction (0.8, 0.6, 0) is theta = acos(0.8).
    camera = CartesianObserver(Geometry(0), 0, 0, 10, "static")
    direction = np.array([0.8, 0.6, 0.0])
    launch = camera.launch(direction)
    ray = trace_launch(camera, launch.p_cov, rtol=RTOL, atol=ATOL, handoff_r=4.0)
    assert ray.ray_class == "escaped" and ray.failure is None
    assert ray.theta == pytest.approx(acos(0.8), abs=1e-10)
    assert ray.handoff_theta is not None and ray.handoff_theta > 0.0
    traced, g = trace(camera, direction, RTOL, ATOL, handoff_r=4.0)
    assert traced.ray_class == "escaped" and g == pytest.approx(1.0, abs=1e-12)
    assert traced.theta == pytest.approx(acos(0.8), abs=1e-10)


@pytest.mark.parametrize("z,expected_theta", [(10.0, 0.0), (-10.0, pi)])
def test_axial_ray_returns_the_pole(z, expected_theta):
    camera = CartesianObserver(Geometry(0), 0, 0, z, "static")
    launch = camera.launch(camera.pointing(outward=True))
    ray = trace_launch(camera, launch.p_cov, rtol=RTOL, atol=ATOL, handoff_r=4.0)
    assert ray.ray_class == "escaped" and ray.failure is None
    assert ray.theta == pytest.approx(expected_theta, abs=1e-12)
    assert ray.phi == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize(
    "direction,turn_r,handoff_at_radius",
    [
        ((-0.8, 0.6, 0.0), 6.0, True),
        ((-0.4, sqrt(0.84), 0.0), 10.0 * sqrt(0.84), False),
    ],
)
def test_inward_ray_outside_handoff_turns_before_the_tail(direction, turn_r, handoff_at_radius):
    # Codex regression: r_o = 10, handoff_r = 8. Subcase A turns at r = 6 and
    # crosses 8 outward. Subcase B turns near r = 9.165 and never dips below 8.
    camera = CartesianObserver(Geometry(0), 10, 0, 0, "static")
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    launch = camera.launch(direction)
    ray = trace_launch(camera, launch.p_cov, rtol=RTOL, atol=ATOL, handoff_r=8.0)
    reference = trace_launch(camera, launch.p_cov, rtol=RTOL, atol=ATOL)
    assert ray.ray_class == reference.ray_class == "escaped"
    assert ray.failure is None and reference.failure is None
    assert ray.handoff_r is not None and ray.handoff_r >= 8.0 - 1e-8
    if handoff_at_radius:
        assert turn_r < 8.0
        assert ray.handoff_r == pytest.approx(8.0, abs=1e-6)
    else:
        assert turn_r > 8.0
        assert turn_r <= ray.handoff_r <= turn_r + 1e-4
    sky = (
        direction[0] * camera.frame[1]
        + direction[1] * camera.frame[2]
        + direction[2] * camera.frame[3]
    )
    assert ray.theta == pytest.approx(acos(float(sky[3])), abs=1e-10)
    assert ray.phi == pytest.approx(pi, abs=1e-10)
    assert great_circle(ray.theta, ray.phi, reference.theta, reference.phi) < 1e-10
    traced, g = trace(camera, direction, RTOL, ATOL, handoff_r=8.0)
    assert traced.ray_class == "escaped" and traced.failure is None
    assert g == pytest.approx(1.0, abs=1e-12)
    assert great_circle(traced.theta, traced.phi, ray.theta, ray.phi) < 1e-12


def test_handoff_radius_leaves_asymptotic_direction_converged():
    event = Event(1.0, 0.9, 10.0, 1.1, 0.2, 0.3)
    camera = CartesianObserver.from_bl(event, "zamo")
    direction = np.array([0.4, 0.2, sqrt(1.0 - 0.16 - 0.04)])
    skies = []
    for handoff in (40.0, 120.0):
        ray, g = trace(camera, direction, RTOL, ATOL, handoff_r=handoff)
        assert ray.ray_class == "escaped" and ray.failure is None
        assert np.isfinite(g)
        skies.append((ray.theta, ray.phi, ray.handoff_r))
    assert skies[0][2] == pytest.approx(40.0, abs=1e-6)
    assert skies[1][2] == pytest.approx(120.0, abs=1e-6)
    assert great_circle(skies[0][0], skies[0][1], skies[1][0], skies[1][1]) < 1e-9


def test_captured_ray_is_classified_without_crossing_horizon():
    event = Event(1.0, 0.9, 10.0, pi / 2, 0.0)
    camera = CartesianObserver.from_bl(event, "static")
    ray, g = trace(camera, camera.pointing(outward=False), RTOL, ATOL)
    assert ray.ray_class == "captured" and np.isnan(g)
    assert ray.diagnostics is None
    sampled = trace_launch(
        camera, camera.launch(camera.pointing(outward=False)).p_cov, sample_captured=True, rtol=RTOL, atol=ATOL
    )
    assert sampled.ray_class == "captured" and sampled.failure is None
    assert sampled.sample_r is not None
    assert sampled.sample_r > camera.geometry.outer_horizon()
    assert sampled.diagnostics is not None and sampled.diagnostics.n_eval > 0


def test_captured_sample_honors_caller_nfev_max():
    event = Event(1.0, 0.9, 10.0, pi / 2, 0.0)
    camera = CartesianObserver.from_bl(event, "static")
    sampled = trace_launch(
        camera,
        camera.launch(camera.pointing(outward=False)).p_cov,
        sample_captured=True,
        rtol=RTOL,
        atol=ATOL,
        nfev_max=1,
    )
    assert sampled.ray_class == "unresolved"
    assert sampled.failure == "field-evaluation budget exhausted"
    assert sampled.diagnostics is not None
    assert sampled.diagnostics.n_eval <= 2


def test_nonpositive_energy_is_captured():
    camera = CartesianObserver.from_bl(Event(1.0, 0.9, 1.8, pi / 2, 0.0), "zamo")
    launch = camera.launch([0.0, 0.0, 1.0])
    assert launch.E < 0.0
    ray = trace_launch(camera, launch.p_cov, rtol=RTOL, atol=ATOL)
    assert ray.ray_class == "captured"


def test_critical_and_unresolved_are_distinct():
    geometry = Geometry(1.0, 0.0, 1.0)
    r = 10.0
    ks, p = _ks_from_bl_launch(geometry, r, pi / 2, 0.0, [-1.0, 1.0, 0.0, 4.0])
    camera = CartesianObserver(geometry, ks.x, ks.y, ks.z, "zamo", T=ks.T)
    constants = constants_from_ks(geometry, ks.x, ks.y, ks.z, p)
    kind, turn = classify_radial(
        1.0, 0.0, r, constants.p_r, constants.E, constants.L, constants.Q, 1.0
    )
    assert kind is RayClass.CRITICAL and turn == pytest.approx(2.0)
    ray = trace_launch(camera, p, rtol=RTOL, atol=ATOL)
    assert ray.ray_class == "critical"

    escaped_camera = CartesianObserver.from_bl(Event(1.0, 0.0, 10.0), "static")
    failed = trace_launch(
        escaped_camera,
        escaped_camera.launch(escaped_camera.pointing(outward=True)).p_cov,
        rtol=RTOL,
        atol=ATOL,
        lam_max=1e-6,
        handoff_r=40.0,
    )
    assert failed.ray_class == "unresolved" and failed.failure
    assert failed.ray_class != "captured"


@pytest.mark.parametrize(
    "L,inner,outer",
    [
        (2.0500001, 1.0000000349334605, 1.0000000963485902),
        (2.0500002, 1.0000000538723317, 1.0000002086917645),
    ],
)
def test_near_extremal_two_turning_points_are_classified(L, inner, outer):
    a, q = 0.8, 0.599999999999999
    geometry = Geometry(1.0, a, q)
    horizon = outer_horizon(1.0, a, q)
    roots = exterior_roots(1.0, a, 1.0, L, 0.0, horizon, q)
    assert roots == pytest.approx([inner, outer], rel=0, abs=1e-15)
    pr = sqrt(radial_value(1.0, a, 1.0, L, 0.0, 10.0, q)) / sigma_delta(1.0, a, 10.0, 0.0, q)[1]
    ks, p = _ks_from_bl_launch(geometry, 10.0, pi / 2, 0.0, [-1.0, pr, 0.0, L])
    constants = constants_from_ks(geometry, ks.x, ks.y, ks.z, p)
    kind, turn = classify_radial(
        1.0, a, 10.0, constants.p_r, constants.E, constants.L, constants.Q, q
    )
    assert kind is RayClass.ESCAPED
    assert turn == pytest.approx(outer, rel=0, abs=1e-12)
    camera = CartesianObserver(geometry, ks.x, ks.y, ks.z, "zamo", T=ks.T)
    ray = trace_launch(camera, p, rtol=RTOL, atol=ATOL, nfev_max=20_000, lam_max=80.0)
    # The radial barrier is ~1e-15, so a float64 Cartesian Hamiltonian may
    # fail to resolve the turn. Capture must not be reported either way.
    assert ray.ray_class in ("escaped", "unresolved")
    assert ray.ray_class != "captured"
    captured = classify_radial(1.0, a, 10.0, 1.0, 1.0, 2.05, 0.0, q)[0]
    assert captured is RayClass.CAPTURED


def test_mild_charged_two_turn_ray_escapes_through_the_outer_root():
    a, q, L = 0.8, 0.599999999999999, 2.2
    geometry = Geometry(1.0, a, q)
    roots = exterior_roots(1.0, a, 1.0, L, 0.0, geometry.outer_horizon(), q)
    assert len(roots) == 2
    pr = sqrt(radial_value(1.0, a, 1.0, L, 0.0, 10.0, q)) / sigma_delta(1.0, a, 10.0, 0.0, q)[1]
    ks, p = _ks_from_bl_launch(geometry, 10.0, pi / 2, 0.0, [-1.0, pr, 0.0, L])
    camera = CartesianObserver(geometry, ks.x, ks.y, ks.z, "zamo", T=ks.T)
    ray = trace_launch(camera, p, rtol=1e-12, atol=1e-13, handoff_r=40.0)
    assert ray.ray_class == "escaped" and ray.failure is None
    assert ray.turn == pytest.approx(roots[1], abs=1e-12)
    launch = PhotonLaunch(-1.0, pr, 0.0, L, 1.0, L, 0.0, (L - a) ** 2, L, 0.0)
    reference = bl_trace_launch(1.0, a, 10.0, pi / 2, 0.0, launch, rtol=1e-12, atol=1e-13, charge=q)
    assert great_circle(ray.theta, ray.phi, reference.theta, reference.phi) < 1e-8


@pytest.mark.parametrize(
    "theta_o,direction,pole",
    [
        (0.25, (-0.371, -0.928, 0.0), "north"),
        (pi - 0.25, (-0.371, 0.928, 0.0), "south"),
    ],
)
def test_polar_crossing_matches_boyer_lindquist(theta_o, direction, pole):
    event = Event(1.0, 0.9, 12.0, theta_o, 0.0)
    bl = Observer(event, "zamo")
    ks = CartesianObserver.from_bl(event, "zamo")
    direction = np.asarray(direction, dtype=float)
    direction /= np.linalg.norm(direction)
    ray_bl, _ = bl_trace(bl, direction, RTOL, ATOL)
    ray_ks, _ = trace(ks, direction, RTOL, ATOL, handoff_r=50.0)
    assert ray_bl.ray_class == ray_ks.ray_class == "escaped"
    assert great_circle(ray_ks.theta, ray_ks.phi, ray_bl.theta, ray_bl.phi) < 1e-7
    if pole == "north":
        assert ray_ks.handoff_theta is not None
    else:
        assert abs(np.sin(pi)) > 0.0
        r, theta, sin_th = bl_colatitude(Geometry(1.0, 0.9, 0.0), 0.0, 0.0, -12.0)
        assert theta == pi and sin_th == 0.0 and r == pytest.approx(12.0)


def test_flat_space_and_origin_metric():
    camera = CartesianObserver.from_bl(Event(0.0, 0.0, 10.0), "static")
    ray, g = trace(camera, camera.pointing(outward=True), RTOL, ATOL)
    assert ray.ray_class == "escaped" and g == pytest.approx(1.0, abs=1e-12)
    geometry = Geometry(0.0)
    state0 = pack_state(0.0, 1.0, 0.0, 0.0, [-1.0, -1.0, 0.0, 0.0])
    result = integrate_hamiltonian(
        geometry, state0, orientation="forward", rtol=1e-12, atol=1e-14, lam_max=0.5, stop_on_ring=False
    )
    # A finite lam_max without an event is a budget stop after a straight line.
    assert result.state[1] == pytest.approx(0.5, abs=1e-12)


def test_extremal_geometry_traces_an_escaped_ray():
    event = Event(1.0, 0.6, 8.0, pi / 2, 0.1, 0.8)
    camera = CartesianObserver.from_bl(event, "zamo")
    ray, g = trace(camera, camera.pointing(outward=True), RTOL, ATOL, handoff_r=40.0)
    bl, g_bl = bl_trace(Observer(event, "zamo"), camera.pointing(outward=True), RTOL, ATOL)
    assert ray.ray_class == bl.ray_class == "escaped"
    assert great_circle(ray.theta, ray.phi, bl.theta, bl.phi) < 1e-8
    assert g == pytest.approx(g_bl, abs=1e-12)


def test_cache_identity_invalidates_on_chart_or_charge(tmp_path):
    event = Event(1.0, 0.5, 8.0, pi / 3, 0.2, 0.0)
    camera = CartesianObserver.from_bl(event, "static")
    first = export(tmp_path, camera, 2, pi / 2, chart=CHART_KERR_SCHILD, rtol=1e-8, atol=1e-10)
    with np.load(tmp_path / "fields.npz") as cached:
        identity = cached["identity"].item()
        assert "kerr-schild" in identity and '"charge": 0.0' in identity
        marker = float(np.nanmean(first["g"]))
    reused = export(tmp_path, camera, 2, pi / 2, chart=CHART_KERR_SCHILD, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(reused["g"], first["g"], equal_nan=True)
    switched = export(
        tmp_path, camera, 2, pi / 2, backend="python", chart=CHART_BOYER_LINDQUIST, rtol=1e-8, atol=1e-10
    )
    with np.load(tmp_path / "fields.npz") as cached:
        assert "boyer-lindquist" in cached["identity"].item()
    charged = CartesianObserver.from_bl(Event(1.0, 0.5, 8.0, pi / 3, 0.2, 0.4), "static")
    changed = export(tmp_path, charged, 2, pi / 2, chart=CHART_KERR_SCHILD, rtol=1e-8, atol=1e-10)
    with np.load(tmp_path / "fields.npz") as cached:
        assert '"charge": 0.4' in cached["identity"].item()
    assert not np.allclose(changed["g"], first["g"], equal_nan=True)
    assert marker == pytest.approx(float(np.nanmean(first["g"])))
    captured_mask = first["ray_class"] != "escaped"
    if np.any(captured_mask):
        assert np.all(np.isnan(first["g"][captured_mask]))
        assert np.all(np.isnan(first["g4"][captured_mask]))
