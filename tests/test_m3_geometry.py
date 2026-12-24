"""Cartesian Kerr–Schild geometry, chart maps and camera frames."""

from math import cos, pi, sin, sqrt

import numpy as np
import pytest
from scipy.integrate import quad

from simularity.bl.geodesic.metric import delta_at, metric_at
from simularity.bl.observer.observer import Event, Observer
from simularity.ks.camera import CartesianObserver
from simularity.ks.charts import (
    BLEvent,
    bl_jacobian_condition,
    bl_to_ks,
    chart_is_ill_conditioned,
    jacobian_bl_to_ks,
    jacobian_ks_to_bl,
    ks_to_bl,
    transform_covector_bl_to_ks,
    transform_covector_ks_to_bl,
    transform_vector_bl_to_ks,
    transform_vector_ks_to_bl,
)
from simularity.ks.geometry import (
    Geometry,
    axial_angular_momentum,
    cartesian_distance,
    delta_phi,
    inverse_metric,
    inverse_metric_and_derivatives,
    kerr_radius,
    kerr_schild_h,
    killing_energy,
    metric,
    metric_and_derivatives,
    principal_null_covector,
    principal_null_vector,
    time_shift,
    time_shift_derivative,
)


RESIDUALS: dict[str, float] = {}


def _record(name: str, value: float) -> float:
    value = float(value)
    RESIDUALS[name] = max(RESIDUALS.get(name, 0.0), value)
    return value


GEOMETRIES = [
    Geometry(0.0, 0.0, 0.0),
    Geometry(1.0, 0.0, 0.0),
    Geometry(1.0, 0.9, 0.0),
    Geometry(1.0, -0.9, 0.0),
    Geometry(1.0, 0.0, 0.5),
    Geometry(1.0, 0.0, -0.5),
    Geometry(1.0, 0.7, 0.4),
    Geometry(1.0, -0.7, -0.4),
    Geometry(1.0, 0.6, 0.8),
    Geometry(1.0, 0.9, 0.4358898943540673),
]


def _sample_points(geometry: Geometry):
    radius = 8.0 if geometry.flat or geometry.outer_horizon() < 6.0 else geometry.outer_horizon() + 4.0
    return [
        (radius, 0.0, 0.3 * radius),
        (0.4 * radius, -0.7 * radius, 0.5 * radius),
        (0.0, 0.0, radius),
        (-1.2 * radius, 0.8 * radius, -0.4 * radius),
    ]


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_metric_inversion_and_radius(geometry):
    for x, y, z in _sample_points(geometry):
        r = kerr_radius(x, y, z, geometry.a)
        rho = cartesian_distance(x, y, z)
        if geometry.a == 0.0:
            assert r == pytest.approx(rho)
        else:
            assert r != pytest.approx(rho) or (x == y == 0.0)
            embed = (x * x + y * y) / (r * r + geometry.a * geometry.a) + (z * z) / (r * r)
            assert _record("kerr_radius", abs(embed - 1.0)) < 1e-14
        g = metric(geometry, x, y, z)
        ginv = inverse_metric(geometry, x, y, z)
        err = np.max(np.abs(g @ ginv - np.eye(4)))
        assert _record("metric_inversion", err) < 1e-12
        assert g[0, 0] < 0.0 or geometry.flat or r < 2.5


def test_principal_null_smoke_convention():
    geometry = Geometry(1.0, 0.9, 0.0)
    p = np.array([-1.0, -1.0, 0.0, 0.0])
    ginv = inverse_metric(geometry, 3.0, 0.9, 0.0)
    null = abs(p @ ginv @ p)
    velocity = ginv @ p
    assert _record("principal_null", null) < 1e-14
    np.testing.assert_allclose(velocity, [1.0, -1.0, 0.0, 0.0], atol=1e-14)
    # The same ray stays on y = a, z = 0, where the Kerr radius equals x.
    for lam in (0.0, 1.0, 1.8):
        assert kerr_radius(3.0 - lam, 0.9, 0.0, 0.9) == pytest.approx(3.0 - lam)


@pytest.mark.parametrize("geometry", [g for g in GEOMETRIES if not g.flat])
def test_metric_derivatives_match_finite_difference(geometry):
    x, y, z = 2.4, -1.1, 3.3
    _, dg = metric_and_derivatives(geometry, x, y, z)
    _, dginv = inverse_metric_and_derivatives(geometry, x, y, z)
    eps = 1e-6
    coords = np.array([x, y, z])
    for i in range(3):
        plus = coords.copy()
        minus = coords.copy()
        plus[i] += eps
        minus[i] -= eps
        num = (metric(geometry, *plus) - metric(geometry, *minus)) / (2.0 * eps)
        num_inv = (inverse_metric(geometry, *plus) - inverse_metric(geometry, *minus)) / (2.0 * eps)
        assert _record("metric_derivative", np.max(np.abs(num - dg[i + 1]))) < 1e-8
        assert _record("inverse_metric_derivative", np.max(np.abs(num_inv - dginv[i + 1]))) < 1e-8
    np.testing.assert_array_equal(dg[0], 0.0)
    np.testing.assert_array_equal(dginv[0], 0.0)


def test_delta_phi_sub_extremal_near_extremal_and_extremal():
    cases = [
        Geometry(1.0, 0.9, 0.0),
        Geometry(1.0, -0.9, 0.4),
        Geometry(1.0, 0.6, 0.8),
        Geometry(1.0, 0.9, sqrt(1.0 - 0.81 - 1e-12)),
        Geometry(1.0, 0.9, sqrt(1.0 - 0.81 - 1e-8)),
    ]
    for geometry in cases:
        r = geometry.outer_horizon() + 1.5
        value = delta_phi(geometry, r)
        if geometry.extremal():
            expected = geometry.a / (r - geometry.M)
            assert value == pytest.approx(expected, rel=0, abs=1e-15)
        else:
            r_plus, r_minus = geometry.horizons()
            expected = geometry.a / (r_plus - r_minus) * np.log((r - r_minus) / (r - r_plus))
            assert value == pytest.approx(expected, rel=1e-12, abs=1e-14)
        quad_value, _ = quad(
            lambda radius: geometry.a / delta_at(geometry.M, geometry.a, radius, geometry.charge),
            r,
            np.inf,
            epsabs=1e-12,
        )
        assert _record("delta_phi", abs(value - quad_value)) < 1e-10
        # Time-shift derivative matches the defining KS relation.
        eps = 1e-6
        numeric = (time_shift(geometry, r + eps) - time_shift(geometry, r - eps)) / (2.0 * eps)
        assert numeric == pytest.approx(time_shift_derivative(geometry, r), rel=1e-8, abs=1e-8)


@pytest.mark.parametrize(
    "geometry,r,theta,phi",
    [
        (Geometry(1.0, 0.0, 0.0), 10.0, 1.1, 0.3),
        (Geometry(1.0, 0.9, 0.0), 8.0, 0.7, -0.4),
        (Geometry(1.0, -0.9, 0.0), 8.0, 1.2, 0.8),
        (Geometry(1.0, 0.0, 0.5), 7.0, 0.9, 0.2),
        (Geometry(1.0, 0.7, -0.4), 9.0, 1.0, 1.1),
        (Geometry(1.0, 0.6, 0.8), 6.0, 0.8, -0.5),
        (Geometry(0.0, 0.0, 0.0), 12.0, 0.6, 0.4),
    ],
)
def test_chart_round_trip_jacobian_and_metric(geometry, r, theta, phi):
    bl = BLEvent(0.25, r, theta, phi)
    ks = bl_to_ks(geometry, bl)
    back = ks_to_bl(geometry, ks)
    assert back.r == pytest.approx(bl.r, rel=0, abs=1e-12)
    assert back.theta == pytest.approx(bl.theta, rel=0, abs=1e-12)
    assert back.phi == pytest.approx(bl.phi, rel=0, abs=1e-12)
    assert back.t == pytest.approx(bl.t, rel=0, abs=1e-12)
    jac = jacobian_bl_to_ks(geometry, r, theta, phi)
    eps = 1e-6
    coords = np.array([bl.t, bl.r, bl.theta, bl.phi])
    numeric = np.zeros((4, 4))
    for i in range(4):
        plus = coords.copy()
        minus = coords.copy()
        plus[i] += eps
        minus[i] -= eps
        ks_plus = bl_to_ks(geometry, BLEvent(*plus))
        ks_minus = bl_to_ks(geometry, BLEvent(*minus))
        numeric[:, i] = (
            np.array([ks_plus.T, ks_plus.x, ks_plus.y, ks_plus.z])
            - np.array([ks_minus.T, ks_minus.x, ks_minus.y, ks_minus.z])
        ) / (2.0 * eps)
    assert _record("jacobian", np.max(np.abs(numeric - jac))) < 1e-8

    vector = np.array([1.2, -0.3, 0.4, 0.5])
    covector = np.array([-0.8, 0.2, -0.1, 0.7])
    pushed = transform_vector_bl_to_ks(jac, vector)
    pulled = transform_covector_bl_to_ks(jac, covector)
    assert pushed @ pulled == pytest.approx(vector @ covector, abs=1e-12)
    # Inverse transpose: p_BL = J^T p_KS.
    np.testing.assert_allclose(jac.T @ pulled, covector, atol=1e-12)

    g_ks = metric(geometry, ks.x, ks.y, ks.z)
    g_from_ks = jac.T @ g_ks @ jac
    if geometry.flat:
        g_bl = np.diag([-1.0, 1.0, r * r, r * r * sin(theta) ** 2])
    else:
        state = metric_at(geometry.M, geometry.a, r, sin(theta), cos(theta), geometry.charge)
        g_bl = np.diag([state.g_tt, state.g_rr, state.g_thth, state.g_phph])
        g_bl[0, 3] = g_bl[3, 0] = state.g_tphi
    assert _record("chart_metric", np.max(np.abs(g_from_ks - g_bl))) < 1e-11


@pytest.mark.parametrize("spin", [0.9, -0.9])
@pytest.mark.parametrize("charge", [0.0, 0.3, -0.3])
@pytest.mark.parametrize("model,beta", [
    ("zamo", None),
    ("static", None),
    ("infall", None),
    ("boost", (0.2, -0.1, 0.15)),
    ("prograde", None),
    ("retrograde", None),
])
@pytest.mark.parametrize("outward", [False, True])
def test_camera_launch_matches_boyer_lindquist(spin, charge, model, beta, outward):
    theta = pi / 2 if model in ("prograde", "retrograde") else 1.1
    event = Event(1.0, spin, 8.0, theta, 0.35, charge)
    bl = Observer(event, model, beta)
    ks = CartesianObserver.from_bl(event, model, beta)
    gram = ks.frame @ ks.metric @ ks.frame.T
    assert _record("frame_orthonormality", np.max(np.abs(gram - np.diag([-1.0, 1, 1, 1])))) < 1e-12
    assert _record("observer_norm", abs(ks.u @ ks.metric @ ks.u + 1.0)) < 1e-12
    direction = ks.pointing(outward=outward)
    launch = ks.launch(direction)
    reference = bl.launch(direction)
    assert _record("photon_null", abs(launch.p_cov @ ks.inverse_metric @ launch.p_cov)) < 1e-12
    assert _record("observed_energy", abs(launch.p_cov @ ks.u + 1.0)) < 1e-12
    assert launch.E == pytest.approx(reference.E, rel=0, abs=1e-12)
    assert launch.Lz == pytest.approx(reference.L, rel=0, abs=1e-12)
    assert killing_energy(launch.p_cov) == pytest.approx(reference.E, abs=1e-12)
    assert axial_angular_momentum(launch.p_cov, ks.event.x, ks.event.y) == pytest.approx(
        reference.L, abs=1e-12
    )
    np.testing.assert_allclose(
        launch.bl_momentum,
        [reference.p_t, reference.p_r, reference.p_theta, reference.p_phi],
        atol=1e-11,
    )


def test_inclined_observer_and_ergosphere_zamo():
    inclined = CartesianObserver.from_bl(Event(1.0, 0.9, 10.0, pi / 3, 0.2), "static")
    launch = inclined.launch(inclined.pointing(outward=False))
    assert abs(launch.p_cov @ inclined.u + 1.0) < 1e-12
    ergo = CartesianObserver.from_bl(Event(1.0, 0.9, 1.8, pi / 2, 0.0), "zamo")
    assert ergo.metric[0, 0] > 0.0
    assert ergo.u @ ergo.metric @ ergo.u == pytest.approx(-1.0, abs=1e-12)
    with pytest.raises(ValueError):
        CartesianObserver.from_bl(Event(1.0, 0.9, 1.8, pi / 2, 0.0), "static")
    photon = ergo.launch([0.0, 0.0, 1.0])
    assert abs(photon.p_cov @ ergo.inverse_metric @ photon.p_cov) < 1e-12


def test_on_axis_basis_and_small_theta_continuity():
    geometry = Geometry(1.0, 0.9, 0.0)
    axis = CartesianObserver(geometry, 0.0, 0.0, 50.0, "static")
    zamo = CartesianObserver(geometry, 0.0, 0.0, 50.0, "zamo")
    np.testing.assert_allclose(axis.frame, zamo.frame, atol=1e-14)
    gram = axis.frame @ axis.metric @ axis.frame.T
    assert np.max(np.abs(gram - np.diag([-1.0, 1, 1, 1]))) < 1e-12
    # Image +x follows +e_φ and image +y follows -e_θ.
    assert axis.frame[3, 2] > 0.0
    assert axis.frame[2, 1] > 0.0
    with pytest.raises(ValueError):
        CartesianObserver(geometry, 0.0, 0.0, 50.0, "prograde")
    with pytest.raises(ValueError):
        CartesianObserver(geometry, 0.0, 0.0, 50.0, "retrograde")
    uncharged = CartesianObserver(Geometry(1.0, 0.0, 0.0), 0.0, 0.0, 50.0, "static")
    np.testing.assert_allclose(uncharged.frame[2], [0.0, 1.0, 0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(uncharged.frame[3], [0.0, 0.0, 1.0, 0.0], atol=1e-14)
    previous = None
    for theta in (0.05, 0.01, 1e-3, 1e-4, 1e-6):
        near = CartesianObserver.from_bl(Event(1.0, 0.9, 50.0, theta, 0.0), "static")
        gap = float(np.max(np.abs(near.frame - axis.frame)))
        _record("axis_continuity", gap)
        if previous is not None:
            assert gap < previous
        previous = gap
    assert previous < 1e-5
    launch = axis.launch([-1.0, 0.0, 0.0])
    assert launch.Lz == pytest.approx(0.0, abs=1e-14)
    assert abs(launch.p_cov @ axis.u + 1.0) < 1e-12


def test_boyer_lindquist_transform_ill_conditioning():
    geometry = Geometry(1.0, 0.9, 0.0)
    regular = bl_jacobian_condition(geometry, 10.0, pi / 2)
    near_pole = bl_jacobian_condition(geometry, 10.0, 1e-6)
    near_horizon = bl_jacobian_condition(geometry, geometry.outer_horizon() + 1e-6, pi / 2)
    _record("condition_regular", regular)
    _record("condition_pole", near_pole)
    _record("condition_horizon", near_horizon)
    assert regular < 50.0
    assert near_pole > 1e5
    assert near_horizon > 1e5
    assert chart_is_ill_conditioned(geometry, 10.0, 1e-8)
    assert chart_is_ill_conditioned(geometry, geometry.outer_horizon() + 1e-6, pi / 2)
    assert not chart_is_ill_conditioned(geometry, 10.0, pi / 2)
    g = metric(geometry, 4.0, -1.5, 6.0)
    inversion = float(np.max(np.abs(g @ inverse_metric(geometry, 4.0, -1.5, 6.0) - np.eye(4))))
    _record("metric_inversion", inversion)
    assert inversion < 1e-12
    # Near a pole or the horizon the Boyer–Lindquist Jacobian is stiff; the
    # Cartesian metric itself stays regular at the corresponding KS event.
    pole = bl_to_ks(geometry, BLEvent(0.0, 10.0, 1e-6, 0.0))
    horizon_r = geometry.outer_horizon() + 1e-6
    horizon = bl_to_ks(geometry, BLEvent(0.0, horizon_r, pi / 2, 0.0))
    for event in (pole, horizon):
        local = metric(geometry, event.x, event.y, event.z)
        local_inv = inverse_metric(geometry, event.x, event.y, event.z)
        assert np.max(np.abs(local @ local_inv - np.eye(4))) < 1e-10


@pytest.mark.parametrize("theta", [0.0, pi])
def test_exact_poles_reject_boyer_lindquist_jacobian(theta):
    geometry = Geometry(0.0)
    with pytest.raises(ValueError, match="spin axis"):
        jacobian_bl_to_ks(geometry, 10.0, theta, 0.0)
    ks = bl_to_ks(geometry, BLEvent(0.0, 10.0, theta, 0.0))
    assert ks.x == 0.0 and ks.y == 0.0
    assert ks.z == (10.0 if theta == 0.0 else -10.0)
    with pytest.raises(ValueError, match="spin axis"):
        ks_to_bl(geometry, ks)
    with pytest.raises(ValueError, match="spin axis"):
        jacobian_ks_to_bl(geometry, ks)
    # The inverse and covector maps need a regular Jacobian; the pole never
    # produces one, so they cannot amplify a Cartesian component by ~1e15.
    with pytest.raises(ValueError, match="spin axis"):
        jac = jacobian_bl_to_ks(geometry, 10.0, theta, 0.0)
        transform_vector_ks_to_bl(jac, [1.0, 0.0, 0.0, 0.0])
        transform_covector_bl_to_ks(jac, [-1.0, 0.0, 0.0, 0.0])
        transform_vector_bl_to_ks(jac, [1.0, 0.0, 0.0, 0.0])
        transform_covector_ks_to_bl(jac, [-1.0, 0.0, 0.0, 0.0])
    assert chart_is_ill_conditioned(geometry, 10.0, theta)


def test_charge_sign_does_not_change_the_metric():
    plus = Geometry(1.0, 0.5, 0.4)
    minus = Geometry(1.0, 0.5, -0.4)
    np.testing.assert_allclose(metric(plus, 2.0, 3.0, 4.0), metric(minus, 2.0, 3.0, 4.0))
    assert plus.charge == -minus.charge


@pytest.mark.parametrize("point", [(3.0, 0.0, 0.0), (1.0, -2.0, 2.0), (0.0, 0.0, -5.0)])
def test_flat_principal_null_field_is_null(point):
    geometry = Geometry(0.0)
    x, y, z = point
    r = cartesian_distance(x, y, z)
    ell = principal_null_covector(geometry, x, y, z)
    ell_up = principal_null_vector(geometry, x, y, z)
    np.testing.assert_allclose(ell, [1.0, x / r, y / r, z / r])
    np.testing.assert_allclose(ell_up, [-1.0, x / r, y / r, z / r])
    eta = np.diag([-1.0, 1.0, 1.0, 1.0])
    assert ell @ eta @ ell == pytest.approx(0.0, abs=1e-15)
    assert ell_up @ eta @ ell_up == pytest.approx(0.0, abs=1e-15)
    assert kerr_schild_h(geometry, x, y, z) == 0.0


def test_flat_principal_null_undefined_at_origin():
    geometry = Geometry(0.0)
    with pytest.raises(ValueError, match="origin"):
        principal_null_covector(geometry, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="origin"):
        principal_null_vector(geometry, 0.0, 0.0, 0.0)
    # The Minkowski metric itself remains defined at the origin.
    np.testing.assert_array_equal(metric(geometry, 0.0, 0.0, 0.0), np.diag([-1.0, 1.0, 1.0, 1.0]))
    np.testing.assert_array_equal(
        inverse_metric(geometry, 0.0, 0.0, 0.0), np.diag([-1.0, 1.0, 1.0, 1.0])
    )


def test_flat_metric_derivatives_at_origin():
    geometry = Geometry(0.0)
    g, dg = metric_and_derivatives(geometry, 0.0, 0.0, 0.0)
    ginv, dginv = inverse_metric_and_derivatives(geometry, 0.0, 0.0, 0.0)
    minkowski = np.diag([-1.0, 1.0, 1.0, 1.0])
    np.testing.assert_array_equal(g, minkowski)
    np.testing.assert_array_equal(ginv, minkowski)
    np.testing.assert_array_equal(dg, 0.0)
    np.testing.assert_array_equal(dginv, 0.0)
    # Away from the origin the same flat derivatives stay identically zero.
    _, dg_off = metric_and_derivatives(geometry, 1.5, -0.5, 2.0)
    _, dginv_off = inverse_metric_and_derivatives(geometry, 1.5, -0.5, 2.0)
    np.testing.assert_array_equal(dg_off, 0.0)
    np.testing.assert_array_equal(dginv_off, 0.0)
