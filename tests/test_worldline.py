"""Timelike Kerr–Schild worldlines, Fermi–Walker transport and tidal readout."""

import numpy as np
import pytest

from simularity.bl.observer.observer import Event
from simularity.ks.camera import CartesianObserver
from simularity.ks.geometry import Geometry, kerr_radius, metric
from simularity.worldline import (
    carter_constant,
    christoffel,
    enforce_acceleration_orthogonality,
    integrate_worldline,
    interior_stop_radius,
    marck_vector,
    tidal_eigenvalues,
)
from simularity.worldline.connection import riemann_up
from simularity.worldline.tetrad import normalize_four_velocity, orthonormalize_tetrad


RTOL = 1.0e-13
ATOL = 1.0e-14
NORM_TOL = 1.0e-12


def _observer(geometry: Geometry, r: float, theta: float = 0.5 * np.pi, phi: float = 0.0, model="infall"):
    event = Event(geometry.M, geometry.a, r, theta, phi, geometry.charge)
    return CartesianObserver.from_bl(event, model)


def _launch(observer: CartesianObserver):
    position = np.array(
        [observer.event.T, observer.event.x, observer.event.y, observer.event.z],
        dtype=float,
    )
    return position, np.array(observer.u, dtype=float), np.array(observer.frame[1:], dtype=float)


def _timelike_frame(geometry: Geometry, x: float, y: float, z: float):
    g = metric(geometry, x, y, z)
    evals, evecs = np.linalg.eigh(g)
    velocity = np.array(evecs[:, int(np.argmin(evals))], dtype=float)
    if velocity[0] < 0.0:
        velocity = -velocity
    norm2 = float(velocity @ g @ velocity)
    if not np.isfinite(norm2) or norm2 >= 0.0 or velocity[0] <= 0.0:
        raise RuntimeError("no future-timelike seed at the requested point")
    position = np.array([0.0, x, y, z], dtype=float)
    velocity = velocity / np.sqrt(-norm2)
    return position, velocity, orthonormalize_tetrad(geometry, position, velocity)


def test_christoffel_matches_hamiltonian_geodesic_field():
    geometry = Geometry(1.0, 0.7, 0.3)
    observer = _observer(geometry, 6.0, 1.1, 0.4)
    position, velocity, _ = _launch(observer)
    gamma = christoffel(geometry, position[1], position[2], position[3])
    np.testing.assert_allclose(gamma, np.swapaxes(gamma, 1, 2), atol=1e-15)
    du = -np.einsum("mab,a,b->m", gamma, velocity, velocity)
    from simularity.ks.geometry import inverse_metric_and_derivatives
    from simularity.ks.integrator import hamiltonian_rhs_metric

    momentum = observer.metric @ velocity
    _, dp = hamiltonian_rhs_metric(
        geometry, position[1], position[2], position[3], momentum
    )
    ginv, dginv = inverse_metric_and_derivatives(
        geometry, position[1], position[2], position[3]
    )
    du_ham = np.einsum("a,amn->mn", velocity, dginv) @ momentum + ginv @ dp
    np.testing.assert_allclose(du, du_ham, atol=1e-14)


def test_schwarzschild_vacuum_riemann_and_infall_tides():
    geometry = Geometry(1.0, 0.0, 0.0)
    observer = _observer(geometry, 6.0)
    position, velocity, tetrad = _launch(observer)
    ricci = np.einsum(
        "rmrn->mn", riemann_up(geometry, position[1], position[2], position[3])
    )
    assert np.max(np.abs(ricci)) < 1e-10
    eigenvalues = tidal_eigenvalues(geometry, position, velocity, tetrad)
    expected = np.sort([-2.0 / 6.0**3, 1.0 / 6.0**3, 1.0 / 6.0**3])
    np.testing.assert_allclose(np.sort(eigenvalues), expected, atol=1e-10)


def test_horizon_crossing_normalization_and_tetrad():
    geometry = Geometry(1.0, 0.9, 0.0)
    observer = _observer(geometry, 6.0, 1.1, 0.4)
    position, velocity, tetrad = _launch(observer)
    result = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        tau_max=40.0,
        n_samples=81,
        rtol=RTOL,
        atol=ATOL,
        interior_margin=0.05,
    )
    assert result.success
    radii = np.array([sample.radius for sample in result.samples])
    assert np.min(radii) < geometry.outer_horizon()
    assert np.max(radii) > geometry.outer_horizon()
    for sample in result.samples:
        assert abs(sample.four_velocity_norm + 1.0) < NORM_TOL
        assert sample.tetrad_error < NORM_TOL
        g = metric(geometry, sample.position[1], sample.position[2], sample.position[3])
        gram = np.vstack([sample.four_velocity, sample.spatial_tetrad])
        gram = gram @ g @ gram.T
        np.testing.assert_allclose(gram, np.diag([-1.0, 1.0, 1.0, 1.0]), atol=NORM_TOL)


def test_marck_invariant_on_kerr_geodesic():
    geometry = Geometry(1.0, 0.9, 0.0)
    observer = _observer(geometry, 6.0, 1.1, 0.4, model="zamo")
    position, _, tetrad = _launch(observer)
    velocity = observer.u + 0.15 * observer.frame[1] + 0.05 * observer.frame[2] - 0.08 * observer.frame[3]
    result = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        tau_max=30.0,
        n_samples=61,
        rtol=RTOL,
        atol=ATOL,
        interior_margin=0.08,
    )
    assert result.success
    projections = []
    carter = []
    for sample in result.samples:
        marck = marck_vector(geometry, sample.position, sample.four_velocity)
        g = metric(geometry, sample.position[1], sample.position[2], sample.position[3])
        projections.append(sample.spatial_tetrad @ g @ marck)
        carter.append(carter_constant(geometry, sample.position, sample.four_velocity))
        assert abs(sample.four_velocity_norm + 1.0) < NORM_TOL
        assert sample.tetrad_error < NORM_TOL
    projections = np.vstack(projections)
    carter = np.array(carter)
    assert np.max(np.abs(projections - projections[0])) < 1e-11
    assert np.max(np.abs(carter - carter[0])) < 1e-11
    assert np.min([sample.radius for sample in result.samples]) < geometry.outer_horizon()


def test_fermi_walker_zero_acceleration_matches_parallel_transport():
    geometry = Geometry(1.0, 0.5, 0.0)
    observer = _observer(geometry, 7.0, 1.0, 0.2)
    position, velocity, tetrad = _launch(observer)
    geodesic = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        tau_max=4.0,
        n_samples=21,
        rtol=RTOL,
        atol=ATOL,
        compute_tides=False,
    )
    powered = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        acceleration=lambda tau, pos, u: np.zeros(4),
        tau_max=4.0,
        n_samples=21,
        rtol=RTOL,
        atol=ATOL,
        compute_tides=False,
        interior_margin=0.05,
    )
    assert geodesic.success and powered.success
    np.testing.assert_allclose(powered.tau, geodesic.tau, atol=1e-14)
    np.testing.assert_allclose(powered.position, geodesic.position, atol=1e-12)
    np.testing.assert_allclose(powered.four_velocity, geodesic.four_velocity, atol=1e-12)
    np.testing.assert_allclose(powered.spatial_tetrad, geodesic.spatial_tetrad, atol=1e-12)


def test_schwarzschild_infall_tidal_eigenvalues_along_worldline():
    geometry = Geometry(1.0, 0.0, 0.0)
    observer = _observer(geometry, 8.0)
    position, velocity, tetrad = _launch(observer)
    result = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        tau_max=20.0,
        n_samples=25,
        rtol=RTOL,
        atol=ATOL,
        interior_margin=0.4,
    )
    assert result.success
    for sample in result.samples:
        expected = np.sort(
            [-2.0 / sample.radius**3, 1.0 / sample.radius**3, 1.0 / sample.radius**3]
        )
        np.testing.assert_allclose(np.sort(sample.tidal_eigenvalues), expected, atol=5e-9)


def test_acceleration_orthogonality_is_enforced():
    geometry = Geometry(1.0, 0.0, 0.0)
    observer = _observer(geometry, 6.0, model="static")
    position, velocity, _ = _launch(observer)
    raw = np.array([0.3, 0.1, -0.2, 0.4])
    projected = enforce_acceleration_orthogonality(geometry, position, velocity, raw)
    g = observer.metric
    assert abs(velocity @ g @ projected) < 1e-14


def test_static_hovering_stays_put():
    geometry = Geometry(1.0, 0.0, 0.0)
    observer = _observer(geometry, 6.0, model="static")
    position, velocity, tetrad = _launch(observer)

    def hover(_tau, pos, u):
        gamma = christoffel(geometry, pos[1], pos[2], pos[3])
        return np.einsum("mab,a,b->m", gamma, u, u)

    result = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        acceleration=hover,
        tau_max=2.0,
        n_samples=11,
        rtol=RTOL,
        atol=ATOL,
        compute_tides=False,
    )
    assert result.success and result.stop == "tau_max"
    radii = np.array([sample.radius for sample in result.samples])
    np.testing.assert_allclose(radii, 6.0, atol=1e-11)
    for sample in result.samples:
        assert abs(sample.four_velocity_norm + 1.0) < NORM_TOL
        assert sample.tetrad_error < NORM_TOL


def test_interior_stop_margins():
    kerr = Geometry(1.0, 0.9, 0.0)
    schwarzschild = Geometry(1.0, 0.0, 0.0)
    assert interior_stop_radius(schwarzschild, accelerated=False, margin=0.05) == 0.05
    assert interior_stop_radius(schwarzschild, accelerated=True, margin=0.05) == 0.05
    r_minus = kerr.horizons()[1]
    assert interior_stop_radius(kerr, accelerated=False, margin=0.05) == 0.05
    assert interior_stop_radius(kerr, accelerated=True, margin=0.05) == pytest.approx(
        r_minus + 0.05
    )

    observer = _observer(kerr, 4.0)
    position, velocity, tetrad = _launch(observer)
    geodesic = integrate_worldline(
        kerr,
        position,
        velocity,
        tetrad=tetrad,
        tau_max=40.0,
        n_samples=9,
        rtol=RTOL,
        atol=ATOL,
        interior_margin=0.05,
        compute_tides=False,
    )
    assert geodesic.success and geodesic.stop == "interior"
    assert geodesic.samples[-1].radius == pytest.approx(0.05, abs=1e-8)
    assert geodesic.samples[-1].radius > 0.05 - 1e-8

    def brake(_tau, pos, u):
        # Outward radial acceleration in the observer rest space.
        seed = np.array([0.0, pos[1], pos[2], pos[3]])
        return 0.02 * seed

    powered = integrate_worldline(
        kerr,
        position,
        velocity,
        tetrad=tetrad,
        acceleration=brake,
        tau_max=40.0,
        n_samples=9,
        rtol=RTOL,
        atol=ATOL,
        interior_margin=0.05,
        compute_tides=False,
    )
    assert powered.success and powered.stop == "interior"
    assert powered.samples[-1].radius == pytest.approx(r_minus + 0.05, abs=1e-7)
    assert powered.samples[-1].radius > r_minus


def test_tidal_readout_near_kerr_disk_and_schwarzschild_origin():
    kerr = Geometry(1.0, 0.9, 0.0)
    x = float(np.sqrt(0.9**2 + 0.001**2))
    assert kerr_radius(x, 0.0, 0.0, kerr.a) == pytest.approx(0.001, abs=1e-12)
    with pytest.raises(ValueError, match="singular"):
        christoffel(kerr, x - 1.0e-5, 0.0, 0.0)
    position, velocity, tetrad = _timelike_frame(kerr, x, 0.0, 0.0)
    eigenvalues = tidal_eigenvalues(kerr, position, velocity, tetrad)
    ricci = np.einsum("rmrn->mn", riemann_up(kerr, x, 0.0, 0.0))
    assert np.all(np.isfinite(eigenvalues))
    assert np.all(np.isfinite(ricci))

    schwarzschild = Geometry(1.0, 0.0, 0.0)
    origin_x = 1.0e-5
    with pytest.raises(ValueError, match="origin"):
        christoffel(schwarzschild, 0.0, 0.0, 0.0)
    position, velocity, tetrad = _timelike_frame(schwarzschild, origin_x, 0.0, 0.0)
    eigenvalues = tidal_eigenvalues(schwarzschild, position, velocity, tetrad)
    assert np.all(np.isfinite(eigenvalues))

    polar = _observer(kerr, 6.0, theta=0.0)
    position, velocity, tetrad = _launch(polar)
    polar_result = integrate_worldline(
        kerr,
        position,
        velocity,
        tetrad=tetrad,
        tau_max=40.0,
        n_samples=9,
        rtol=RTOL,
        atol=ATOL,
        compute_tides=True,
    )
    assert polar_result.success and polar_result.stop == "interior"
    assert polar_result.samples[-1].radius == pytest.approx(0.001, abs=1e-8)
    assert np.all(np.isfinite(polar_result.samples[-1].tidal_eigenvalues))


def test_zero_acceleration_callback_keeps_geodesic_interior_stop():
    geometry = Geometry(1.0, 0.9, 0.0)
    observer = _observer(geometry, 4.0)
    position, velocity, tetrad = _launch(observer)
    geodesic = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        tau_max=40.0,
        n_samples=9,
        rtol=RTOL,
        atol=ATOL,
        interior_margin=0.05,
        compute_tides=False,
    )
    powered = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        acceleration=lambda tau: np.zeros(4),
        tau_max=40.0,
        n_samples=9,
        rtol=RTOL,
        atol=ATOL,
        interior_margin=0.05,
        compute_tides=False,
    )
    assert geodesic.success and powered.success
    assert geodesic.stop == powered.stop == "interior"
    assert geodesic.samples[-1].radius == pytest.approx(0.05, abs=1e-8)
    assert powered.samples[-1].radius == pytest.approx(0.05, abs=1e-8)

    inner = geometry.horizons()[1]
    launch_r = 0.5 * (0.05 + inner + 0.05)
    assert 0.05 < launch_r < inner + 0.05
    x = float(np.sqrt(launch_r**2 + geometry.a**2))
    position, velocity, tetrad = _timelike_frame(geometry, x, 0.0, 0.0)
    launched = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        acceleration=lambda tau, pos, u: np.zeros(4),
        tau_max=1.0,
        n_samples=5,
        rtol=RTOL,
        atol=ATOL,
        interior_margin=0.05,
        compute_tides=False,
    )
    assert launched.success


def test_curvature_under_mass_and_coordinate_rescaling():
    unit = Geometry(1.0, 0.0, 0.0)
    scaled = Geometry(1.0e-6, 0.0, 0.0)
    unit_ricci = np.einsum("rmrn->mn", riemann_up(unit, 6.0, 0.0, 0.0))
    scaled_ricci = np.einsum("rmrn->mn", riemann_up(scaled, 6.0e-6, 0.0, 0.0))
    scaled_curvature = scaled.M / (6.0e-6) ** 3
    assert np.max(np.abs(unit_ricci)) < 1e-10
    assert np.max(np.abs(scaled_ricci)) < 1e-6 * scaled_curvature

    unit_position, unit_velocity, unit_tetrad = _timelike_frame(unit, 6.0, 0.0, 0.0)
    scaled_position, scaled_velocity, scaled_tetrad = _timelike_frame(
        scaled, 6.0e-6, 0.0, 0.0
    )
    unit_tides = tidal_eigenvalues(unit, unit_position, unit_velocity, unit_tetrad)
    scaled_tides = tidal_eigenvalues(
        scaled, scaled_position, scaled_velocity, scaled_tetrad
    )
    expected_unit = np.sort([-2.0 / 6.0**3, 1.0 / 6.0**3, 1.0 / 6.0**3])
    np.testing.assert_allclose(np.sort(unit_tides), expected_unit, atol=1e-10)
    np.testing.assert_allclose(
        np.sort(scaled_tides) * (1.0e-6) ** 2,
        expected_unit,
        rtol=1e-6,
        atol=0.0,
    )


def test_rejects_spacelike_launch():
    geometry = Geometry(1.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="timelike"):
        integrate_worldline(geometry, [0.0, 6.0, 0.0, 0.0], [0.1, 1.0, 0.0, 0.0], tau_max=1.0)


def test_default_interior_margin_scales_with_nonzero_mass():
    mass = 1.0e-6
    for spin in (0.0, 0.9):
        unit = Geometry(1.0, spin)
        scaled = Geometry(mass, mass * spin)
        for accelerated in (False, True):
            assert interior_stop_radius(scaled, accelerated=accelerated) == pytest.approx(
                mass * interior_stop_radius(unit, accelerated=accelerated),
                rel=1e-13,
                abs=0.0,
            )

    # Flat space has no geometric length scale, so retain its unit fallback.
    for accelerated in (False, True):
        assert interior_stop_radius(Geometry(0.0), accelerated=accelerated) == 1.0e-3
    assert interior_stop_radius(
        Geometry(mass), accelerated=False, margin=3.0e-7
    ) == 3.0e-7


def test_default_margin_allows_rescaled_exterior_worldline():
    # Use a Schwarzschild radial infall with the same dimensionless radius and
    # proper time in two mass units. No explicit margin should be necessary.
    results = []
    for mass in (1.0, 1.0e-6):
        geometry = Geometry(mass)
        observer = _observer(geometry, 6.0 * mass)
        position, velocity, tetrad = _launch(observer)
        result = integrate_worldline(
            geometry,
            position,
            velocity,
            tetrad=tetrad,
            tau_max=1.0 * mass,
            n_samples=5,
            compute_tides=False,
        )
        assert result.success and result.stop == "tau_max"
        # The KS time origin from the BL transformation can shift with mass.
        results.append((result.position - result.position[0]) / mass)
    np.testing.assert_allclose(results[1], results[0], rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_delayed_acceleration_inside_powered_margin_stops_cleanly(backend):
    if backend == "cpp":
        pytest.importorskip("simularity.ks._native")
    geometry = Geometry(1.0, 0.9)
    margin = 0.05
    launch_r = 0.4
    powered_stop = interior_stop_radius(geometry, accelerated=True, margin=margin)
    assert margin < launch_r < powered_stop
    x = float(np.sqrt(launch_r**2 + geometry.a**2))
    position, velocity, tetrad = _timelike_frame(geometry, x, 0.0, 0.0)
    activation_tau = 0.01

    def delayed(tau):
        return np.zeros(4) if tau < activation_tau else np.array([0.0, 0.0, 0.02, 0.0])

    result = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        acceleration=delayed,
        tau_max=0.05,
        n_samples=21,
        interior_margin=margin,
        compute_tides=False, backend=backend,
        max_step=0.005,
    )
    assert result.success and result.stop == "interior"
    assert result.tau[-1] == pytest.approx(activation_tau, abs=1e-12)
    assert len(result.samples) > 1
    assert margin < result.samples[-1].radius < powered_stop


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_delayed_acceleration_outside_powered_margin_keeps_powered_stop(backend):
    if backend == "cpp":
        pytest.importorskip("simularity.ks._native")
    geometry = Geometry(1.0, 0.9)
    margin = 0.05
    observer = _observer(geometry, 4.0)
    position, velocity, tetrad = _launch(observer)

    def delayed(tau, pos, u):
        if tau < 0.5 or tau > 1.0:
            return np.zeros(4)
        return 0.02 * np.array([0.0, pos[1], pos[2], pos[3]])

    result = integrate_worldline(
        geometry,
        position,
        velocity,
        tetrad=tetrad,
        acceleration=delayed,
        tau_max=40.0,
        n_samples=41,
        interior_margin=margin,
        compute_tides=False, backend=backend,
        max_step=0.1,
    )
    assert result.success and result.stop == "interior"
    assert result.samples[-1].radius == pytest.approx(
        interior_stop_radius(geometry, accelerated=True, margin=margin), abs=1e-7
    )


@pytest.mark.parametrize("radius", [0.01, 0.001])
def test_default_curvature_stencil_resolves_near_ring_variation(radius):
    geometry = Geometry(1.0, 0.9)
    x = float(np.sqrt(geometry.a**2 + radius**2))
    position, velocity, tetrad = _timelike_frame(geometry, x, 0.0, 0.0)

    # In vacuum, the contracted curvature and tidal trace must vanish.
    # Scale residuals by the corresponding tensor/eigenvalue magnitudes:
    # curvature itself diverges near the ring.
    riemann = riemann_up(geometry, x, 0.0, 0.0)
    ricci = np.einsum("rmrn->mn", riemann)
    assert np.max(np.abs(ricci)) < 1.0e-6 * np.max(np.abs(riemann))
    eigenvalues = tidal_eigenvalues(geometry, position, velocity, tetrad)
    assert abs(np.sum(eigenvalues)) < 5.0e-5 * np.max(np.abs(eigenvalues))


@pytest.mark.parametrize("z", [5.0e-6, -5.0e-6])
def test_vertical_curvature_stencil_stays_on_same_side_of_disk(z):
    geometry = Geometry(1.0, 0.9)
    # An unbounded +/- 1e-5 step crosses the interior disk with both
    # endpoints individually regular. The derivative must not mix sheets.
    riemann = riemann_up(geometry, 0.4, 0.0, z, step=1.0e-5)
    ricci = np.einsum("rmrn->mn", riemann)
    assert np.max(np.abs(ricci)) < 5.0e-6 * np.max(np.abs(riemann))


def test_future_direction_inside_charged_inner_horizon():
    geometry = Geometry(1.0, 0.0, 1.0)
    r = (np.sqrt(5.0) - 1.0) / 4.0
    position = np.array([0.0, r, 0.0, 0.0])
    # Future with respect to the ingoing principal null direction, despite
    # negative KS time derivative. It is already unit timelike.
    velocity = np.array([-1.0, 2.0, 0.0, 0.0])
    assert velocity @ metric(geometry, r, 0.0, 0.0) @ velocity == pytest.approx(-1.0)
    np.testing.assert_allclose(
        normalize_four_velocity(geometry, position, velocity), velocity, atol=1e-13
    )
    with pytest.raises(ValueError, match="future-directed"):
        normalize_four_velocity(geometry, position, -velocity)

    result = integrate_worldline(
        geometry, position, velocity, tau_max=0.001, n_samples=3, compute_tides=False
    )
    assert result.success and result.stop == "tau_max"
    assert result.T[-1] < result.T[0]


@pytest.mark.parametrize("backend", ["python", "cpp"])
def test_small_mass_stopping_reason_and_sample_bounds(backend):
    if backend == "cpp":
        pytest.importorskip("simularity.ks._native")
    mass = 1.0e-15
    geometry = Geometry(mass)
    position = [0.0, 6.0 * mass, 0.0, 0.0]
    velocity = [np.sqrt(1.5), 0.0, 0.0, 0.0]
    tau_max = 1.0e-17
    result = integrate_worldline(
        geometry, position, velocity, tau_max=tau_max, compute_tides=False, backend=backend,
        sample_times=[0.0, 0.5*tau_max, 2.0*tau_max]
    )
    assert result.success and result.stop == "tau_max"
    assert result.samples[-1].radius > geometry.outer_horizon()
    np.testing.assert_array_equal(result.tau, [0.0, 0.5*tau_max, tau_max])
