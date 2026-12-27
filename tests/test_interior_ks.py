"""Horizon-regular stored cameras and sky/disc rays from one infalling frame."""

import math

import numpy as np
import pytest

from simularity.bl.geodesic.angles import great_circle
from simularity.bl.observer.observer import Event
from simularity.disc.disc import ThinDisc
from simularity.disc.trace import trace_disc_hit
from simularity.ks.backend import native_observer
from simularity.ks.camera import CartesianObserver
from simularity.ks.geometry import Geometry, metric, principal_null_covector
from simularity.ks.render import render, render_identity, trace
from simularity.ks.trace import (
    crosses_future_horizon,
    invariants_from_ks,
    trace_launch,
    trace_observer,
)
from simularity.worldline import integrate_worldline, orthonormalize_tetrad


RTOL = 1e-12
ATOL = 1e-14


def _stored(geometry, sample):
    return CartesianObserver.from_ks(
        geometry, *sample.position[1:],
        np.vstack([sample.four_velocity, sample.spatial_tetrad]),
        T=sample.position[0],
    )


@pytest.fixture(scope="module")
def crossing():
    geometry = Geometry(1.0, 0.9)
    source = CartesianObserver.from_bl(Event(1.0, 0.9, 3.0, 1.1, 0.4), "infall")
    position = np.array([source.event.T, source.event.x, source.event.y, source.event.z])
    # Locate H+ from the actual worldline, not by interpolating its frame.
    coarse = integrate_worldline(
        geometry, position, source.u, tetrad=source.frame[1:],
        tau_max=2.2, n_samples=221, interior_margin=0.6, compute_tides=False,
    )
    r_plus = geometry.outer_horizon()
    left, right = next((a, b) for a, b in zip(coarse.samples[:-1], coarse.samples[1:])
                       if a.radius >= r_plus > b.radius)
    tau = left.tau + (left.radius - r_plus) / (left.radius - right.radius) * (right.tau - left.tau)
    fine = integrate_worldline(
        geometry, position, source.u, tetrad=source.frame[1:],
        tau_max=tau + 0.001, sample_times=[tau - 1e-4, tau + 1e-4],
        interior_margin=0.6, compute_tides=False,
    )
    assert fine.success
    before = min((s for s in fine.samples if s.radius > r_plus), key=lambda s: s.radius)
    after = max((s for s in fine.samples if s.radius < r_plus), key=lambda s: s.radius)
    assert 0 < before.radius - r_plus < 2e-4
    assert 0 < r_plus - after.radius < 2e-4
    return _stored(geometry, before), _stored(geometry, after)


def test_stored_tetrad_preserves_exterior_launch_and_trace():
    geometry = Geometry(1.0, 0.9)
    ordinary = CartesianObserver.from_bl(Event(1.0, 0.9, 7.0, 1.3, 0.4), "infall", roll=0.3)
    stored = CartesianObserver.from_ks(geometry, ordinary.event.x, ordinary.event.y,
                                      ordinary.event.z, ordinary.frame, T=ordinary.event.T)
    direction = np.array([-1.0, 1.0, 0.2])
    direction /= np.linalg.norm(direction)
    np.testing.assert_array_equal(stored.launch(direction).p_cov, ordinary.launch(direction).p_cov)
    a = trace_observer(ordinary, direction, handoff_r=30)
    b = trace_observer(stored, direction, handoff_r=30)
    assert a.ray_class == b.ray_class == "escaped"
    assert (a.E, a.L, a.Q, a.theta, a.phi) == (b.E, b.L, b.Q, b.theta, b.phi)
    with pytest.raises(ValueError, match="Boyer-Lindquist"):
        trace_observer(stored, direction, chart="boyer-lindquist")


def test_sky_continuous_across_horizon_and_invariants_conserved(crossing):
    before, after = crossing
    direction = np.array([0.0, 1.0, 0.0])
    a, ga = trace(before, direction, RTOL, ATOL, handoff_r=25.0)
    b, gb = trace(after, direction, RTOL, ATOL, handoff_r=25.0)
    assert a.ray_class == b.ray_class == "escaped"
    assert a.failure is b.failure is None
    assert great_circle(a.theta, a.phi, b.theta, b.phi) < 1e-4
    assert abs(ga - gb) < 1e-4
    assert b.r_min < after.geometry.outer_horizon() < b.handoff_r
    # The diagnostics include the accepted Cartesian integration samples on
    # both sides of H+, not just exterior endpoint comparisons.
    assert b.diagnostics.samples > 10
    assert b.diagnostics.null_max < 1e-11
    assert b.diagnostics.e_max_abs == 0.0
    assert b.diagnostics.l_max_abs < 1e-11
    assert b.diagnostics.q_max_abs < 1e-11
    p = after.launch(direction).p_cov
    assert abs(p @ after.inverse_metric @ p) < 1e-12
    assert abs(p @ after.u + 1.0) < 1e-12
    assert abs(b.Q) > 0.01
    # Public image entry point actually displays exterior sky from inside.
    image = render(after, size=1, fov=0.2, outward=True, handoff_r=25.0,
                   rtol=RTOL, atol=ATOL, backend="python")
    assert image["ray_class"][0, 0] == "escaped"
    assert np.isfinite(image["g"][0, 0])


def test_disc_continuous_across_horizon(crossing):
    before, after = crossing
    disc = ThinDisc(1.0, 0.9, 20.0)
    direction = np.array([0.0, 1.0, 0.0])
    a = trace_disc_hit(before, direction, disc, handoff_r=25.0, rtol=RTOL, atol=ATOL)
    b = trace_disc_hit(after, direction, disc, handoff_r=25.0, rtol=RTOL, atol=ATOL)
    assert a.hit and b.hit
    assert a.status == b.status == "hit"
    assert a.order == b.order == 0
    assert disc.r_isco <= b.r <= disc.r_out
    assert abs(a.r - b.r) < 5e-4
    assert abs(math.remainder(a.phi - b.phi, math.tau)) < 1e-4
    assert abs(a.g - b.g) < 1e-4
    assert abs(a.mu_em - b.mu_em) < 1e-4


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_nonconnecting_interior_branch_masks_and_turning_ray_stops(crossing, backend):
    if backend == "cpp":
        pytest.importorskip("simularity.ks._native")
    from simularity.ks.backend import trace_observer as backend_trace
    _, camera = crossing
    geometry = camera.geometry
    # Minimize -k·χ over the local null cone, where χ is the horizon
    # generator. Just inside, χ is spacelike and this selects P+ < 0,
    # irrespective of the transported frame's orientation.
    r_plus = geometry.outer_horizon()
    omega_h = geometry.a / (r_plus**2 + geometry.a**2)
    chi = np.array([1.0, -omega_h * camera.event.y, omega_h * camera.event.x, 0.0])
    projection = camera.frame[1:] @ camera.metric @ chi
    outward_future = -projection / np.linalg.norm(projection)
    inv = invariants_from_ks(geometry, camera.event.x, camera.event.y, camera.event.z,
                             camera.launch(outward_future).p_cov)
    assert inv.E - omega_h * inv.L < 0.0
    assert not crosses_future_horizon(geometry, inv)
    ray = backend_trace(camera, outward_future, sample_captured=True, backend=backend)
    assert ray.ray_class == "captured" and ray.failure is None
    assert ray.r_min == camera.r > camera.interior_stop > geometry.horizons()[1]
    assert ray.sample_state is None  # no singular past-horizon integration
    assert trace_disc_hit(camera, outward_future, ThinDisc(1.0, 0.9, 20.0), backend=backend).status == "miss"

    # A different photon crosses H+ regularly, turns in the exterior, then
    # must stop before the divergent past-horizon branch on its return.
    angle = 3 * math.pi / 8
    direction = np.array([-0.5, math.sqrt(0.75) * math.cos(angle), math.sqrt(0.75) * math.sin(angle)])
    returned = backend_trace(camera, direction, sample_captured=True, handoff_r=25.0,
                              rtol=RTOL, atol=ATOL, backend=backend)
    assert returned.ray_class == "captured" and returned.failure is None
    assert returned.sample_state is not None
    assert geometry.outer_horizon() < returned.sample_r < returned.turn
    assert camera.interior_stop < returned.r_min < geometry.outer_horizon()


@pytest.mark.parametrize("spin", [0.0, 0.9])
@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_principal_ray_launch_exactly_on_future_horizon(spin, backend):
    if backend == "cpp":
        pytest.importorskip("simularity.ks._native")
    from simularity.ks.backend import trace_launch as backend_launch
    geometry = Geometry(1.0, spin)
    r_plus = geometry.outer_horizon()
    pos = np.array([0.0, 0.0, 0.0, r_plus])
    g = metric(geometry, *pos[1:])
    values, vectors = np.linalg.eigh(g)
    u = vectors[:, 0] / math.sqrt(-values[0])
    if u[0] < 0:
        u = -u
    tetrad = orthonormalize_tetrad(geometry, pos, u)
    camera = CartesianObserver.from_ks(geometry, *pos[1:], np.vstack([u, tetrad]))
    assert camera.r == r_plus
    p = -principal_null_covector(geometry, *pos[1:])
    p /= -p @ camera.u
    inv = invariants_from_ks(geometry, *pos[1:], p)
    assert inv.dr_future < 0 and crosses_future_horizon(geometry, inv)
    assert abs(p @ camera.inverse_metric @ p) < 1e-12
    ray = backend_launch(camera, p, handoff_r=25.0, rtol=RTOL, atol=ATOL, backend=backend)
    assert ray.ray_class == "escaped" and ray.failure is None
    assert ray.theta == 0.0
    assert ray.phi == 0.0
    assert ray.diagnostics.null_max < 1e-11
    assert ray.diagnostics.q_max_abs < 1e-11



@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_equatorial_horizon_generator_is_not_fictitious_crossing(backend):
    if backend == "cpp":
        pytest.importorskip("simularity.ks._native")
    from simularity.ks.backend import trace_launch as backend_launch
    geometry = Geometry(1.0, 0.5)
    r_plus = geometry.outer_horizon()
    pos = np.array([0.0, r_plus, geometry.a, 0.0])
    g = metric(geometry, *pos[1:])
    values, vectors = np.linalg.eigh(g)
    u = vectors[:, 0] / math.sqrt(-values[0])
    if u[0] < 0:
        u = -u
    camera = CartesianObserver.from_ks(
        geometry, *pos[1:], np.vstack([u, orthonormalize_tetrad(geometry, pos, u)])
    )
    omega_h = geometry.a / (r_plus**2 + geometry.a**2)
    chi = np.array([1.0, -omega_h * pos[2], omega_h * pos[1], 0.0])
    p = g @ chi
    p /= -p @ camera.u
    assert abs(p @ camera.inverse_metric @ p) < 1e-12
    ray = backend_launch(camera, p, handoff_r=25.0, sample_captured=True, backend=backend)
    assert ray.ray_class == "captured"
    assert ray.failure is None and ray.sample_state is None


def test_camera_rejects_invalid_domain_and_cache_preserves_tetrad(crossing):
    _, camera = crossing
    geometry = camera.geometry
    xyz = (camera.event.x, camera.event.y, camera.event.z)
    with pytest.raises(ValueError, match="future-directed"):
        frame = camera.frame.copy()
        frame[0] *= -1
        CartesianObserver.from_ks(geometry, *xyz, frame)
    with pytest.raises(ValueError, match="inner-horizon"):
        CartesianObserver.from_ks(geometry, 0, 0, geometry.horizons()[1], camera.frame)
    from simularity.transfer.backend import native_available
    if native_available():
        native = native_observer(camera)
        np.testing.assert_allclose(native.frame, camera.frame, rtol=0, atol=1e-14)
        assert native.interior_stop == pytest.approx(camera.interior_stop)
    with pytest.raises(ValueError, match="finite"):
        CartesianObserver.from_ks(geometry, *xyz, camera.frame, T=float("nan"))
    frame = camera.frame.copy()
    frame[[2, 3]] = frame[[3, 2]]
    frame[3] *= -1.0
    rotated = CartesianObserver.from_ks(geometry, *xyz, frame, T=camera.event.T)
    kw = dict(chart="kerr-schild", outward=True, rtol=RTOL, atol=ATOL, handoff_r=25.0)
    assert render_identity(camera, 1, 0.2, **kw) != render_identity(rotated, 1, 0.2, **kw)


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_stored_camera_charged_between_horizons_uses_principal_orientation(backend):
    if backend == "cpp":
        pytest.importorskip("simularity.ks._native")
    from simularity.ks.backend import trace_launch as backend_launch
    geometry = Geometry(1.0, 0.5, 0.3)
    r_plus, r_minus = geometry.horizons()
    radius = (r_plus + r_minus) / 2.0
    pos = np.array([0.0, radius, geometry.a, 0.0])
    g = metric(geometry, *pos[1:])
    values, vectors = np.linalg.eigh(g)
    u = vectors[:, 0] / math.sqrt(-values[0])
    ell = principal_null_covector(geometry, *pos[1:])
    if ell @ u < 0:
        u = -u
    frame = np.vstack([u, orthonormalize_tetrad(geometry, pos, u)])
    camera = CartesianObserver.from_ks(geometry, *pos[1:], frame)
    assert r_minus < camera.r < r_plus
    p = -ell / (-(-ell) @ camera.u)
    traced = backend_launch(camera, p, handoff_r=25.0, rtol=RTOL, atol=ATOL, backend=backend)
    assert traced.ray_class == "escaped" and traced.failure is None
    with pytest.raises(ValueError, match="future-directed"):
        reversed_frame = frame.copy()
        reversed_frame[0] *= -1
        CartesianObserver.from_ks(geometry, *pos[1:], reversed_frame)


def test_native_horizon_sky_and_disc_parity(crossing):
    pytest.importorskip("simularity.ks._native")
    from simularity.ks.backend import trace_observer as backend_trace
    direction = np.array([0., 1., 0.])
    disc = ThinDisc(1., .9, 20.)
    for camera in crossing:
        kw = dict(handoff_r=25., rtol=RTOL, atol=ATOL)
        a = backend_trace(camera, direction, backend="python", **kw)
        b = backend_trace(camera, direction, backend="cpp", **kw)
        assert a.ray_class == b.ray_class == "escaped"
        assert a.failure is b.failure is None
        assert great_circle(a.theta, a.phi, b.theta, b.phi) < 1e-8
        np.testing.assert_allclose([a.E, a.L, a.Q], [b.E, b.L, b.Q], rtol=0, atol=1e-11)
        assert b.diagnostics.null_max < 1e-11
        assert b.diagnostics.q_max_abs < 1e-11
        x = trace_disc_hit(camera, direction, disc, backend="python", **kw)
        y = trace_disc_hit(camera, direction, disc, backend="cpp", **kw)
        assert x.hit and y.hit and x.order == y.order
        np.testing.assert_allclose([x.r, x.g, x.mu_em], [y.r, y.g, y.mu_em], rtol=0, atol=1e-9)
        assert abs(math.remainder(x.phi - y.phi, math.tau)) < 1e-9


def test_native_deep_interior_grid_matches_reference():
    pytest.importorskip("simularity.ks._native")
    geometry = Geometry(1., .9)
    source = CartesianObserver.from_bl(Event(1., .9, 3., 1.1, .4), "infall")
    position = np.array([source.event.T, source.event.x, source.event.y, source.event.z])
    trajectory = integrate_worldline(
        geometry, position, source.u, tetrad=source.frame[1:],
        tau_max=2.2, sample_times=[1.82], compute_tides=False, interior_margin=.75,
    )
    assert trajectory.success
    camera = _stored(geometry, trajectory.samples[1])
    assert geometry.horizons()[1] < camera.r < geometry.outer_horizon() - .2
    kw = dict(size=8, fov=math.pi/3, yaw=math.pi/2, handoff_r=25.,
              rtol=RTOL, atol=ATOL, workers=1)
    a = render(camera, backend="python", **kw)
    b = render(camera, backend="cpp", **kw)
    np.testing.assert_array_equal(a["ray_class"], b["ray_class"])
    escaped = a["ray_class"] == "escaped"
    assert np.any(escaped) and np.any(a["ray_class"] == "captured")
    assert not np.any(a["ray_class"] == "unresolved")
    angles = [great_circle(*values) for values in zip(a["theta"][escaped], a["phi"][escaped],
                                                    b["theta"][escaped], b["phi"][escaped])]
    assert max(angles) < 1e-8
    np.testing.assert_allclose(a["g"][escaped], b["g"][escaped], rtol=0, atol=1e-11)
