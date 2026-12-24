"""C++20 Kerr–Schild geometry, charts, constants and camera parity."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from simularity.bl.observer.observer import Event
from simularity.ks.camera import CartesianObserver as PyObserver
from simularity.ks.charts import (
    BLEvent,
    KSEvent,
    bl_to_ks,
    jacobian_bl_to_ks,
    ks_to_bl,
    transform_covector_bl_to_ks,
    transform_covector_ks_to_bl,
    transform_vector_bl_to_ks,
    transform_vector_ks_to_bl,
)
from simularity.ks.geometry import (
    Geometry as PyGeometry,
    inverse_metric,
    inverse_metric_and_derivatives,
    kerr_radius,
    metric,
    metric_and_derivatives,
)
from simularity.ks.sample import FAST_CAMERAS, FROZEN_DIRECTIONS
from simularity.ks.trace import constants_from_ks

import simularity.ks._native as native

FIXTURE_PATH = Path(__file__).with_name("m4_baseline_fixtures.json")
ABS_TOL = 1e-14
REL_TOL = 1e-14


def _unit(direction):
    vector = np.asarray(direction, dtype=float)
    return vector / np.linalg.norm(vector)


def _close(got, expected, *, abs_tol=ABS_TOL, rel_tol=REL_TOL):
    np.testing.assert_allclose(got, expected, rtol=rel_tol, atol=abs_tol)


def _native_geometry(geometry: PyGeometry):
    return native.Geometry(geometry.M, geometry.a, geometry.charge)


GEOMETRIES = [
    PyGeometry(0.0, 0.0, 0.0),
    PyGeometry(1.0, 0.0, 0.0),
    PyGeometry(1.0, 0.9, 0.0),
    PyGeometry(1.0, -0.9, 0.0),
    PyGeometry(1.0, 0.0, 0.5),
    PyGeometry(1.0, 0.7, 0.4),
    PyGeometry(1.0, 0.6, 0.8),
    PyGeometry(1.0, 0.8, 0.599999999999999),
]


def _points(geometry: PyGeometry):
    radius = 8.0 if geometry.flat or geometry.outer_horizon() < 6.0 else geometry.outer_horizon() + 4.0
    return [
        (radius, 0.0, 0.3 * radius),
        (0.4 * radius, -0.7 * radius, 0.5 * radius),
        (0.0, 0.0, radius),
        (0.0, 0.0, -radius),
        (-1.2 * radius, 0.8 * radius, -0.4 * radius),
    ]


@pytest.mark.parametrize("geometry", GEOMETRIES)
def test_native_geometry_matches_python(geometry):
    native_geometry = _native_geometry(geometry)
    assert native_geometry.discriminant() == pytest.approx(geometry.discriminant(), abs=0.0)
    if not geometry.flat:
        assert native_geometry.outer_horizon() == pytest.approx(geometry.outer_horizon(), abs=ABS_TOL)
        assert native_geometry.extremal() == geometry.extremal()
    for x, y, z in _points(geometry):
        _close(native.kerr_radius(x, y, z, geometry.a), kerr_radius(x, y, z, geometry.a))
        _close(native.metric(native_geometry, x, y, z), metric(geometry, x, y, z))
        _close(native.inverse_metric(native_geometry, x, y, z), inverse_metric(geometry, x, y, z))
        g, dg = metric_and_derivatives(geometry, x, y, z)
        ng, ndg = native.metric_and_derivatives(native_geometry, x, y, z)
        _close(ng, g)
        _close(ndg, dg)
        ig, idg = inverse_metric_and_derivatives(geometry, x, y, z)
        nig, nidg = native.inverse_metric_and_derivatives(native_geometry, x, y, z)
        _close(nig, ig)
        _close(nidg, idg)


@pytest.mark.parametrize(
    "geometry,r,theta,phi",
    [
        (PyGeometry(1.0, 0.0, 0.0), 10.0, 1.1, 0.3),
        (PyGeometry(1.0, 0.9, 0.0), 8.0, 0.7, -0.4),
        (PyGeometry(1.0, 0.0, 0.5), 7.0, 0.9, 0.2),
        (PyGeometry(1.0, 0.6, 0.8), 6.0, 0.8, -0.5),
        (PyGeometry(0.0, 0.0, 0.0), 12.0, 0.6, 0.4),
        (PyGeometry(1.0, 0.9, 0.0), 50.0, math.radians(0.2), 0.0),
        (PyGeometry(1.0, 0.9, 0.0), 50.0, math.pi - 1e-6, 0.3),
    ],
)
def test_native_chart_transforms_match_python(geometry, r, theta, phi):
    native_geometry = _native_geometry(geometry)
    py_ks = bl_to_ks(geometry, BLEvent(0.25, r, theta, phi))
    native_ks = native.bl_to_ks(native_geometry, 0.25, r, theta, phi)
    _close([native_ks.T, native_ks.x, native_ks.y, native_ks.z], [py_ks.T, py_ks.x, py_ks.y, py_ks.z])
    py_bl = ks_to_bl(geometry, py_ks)
    native_bl = native.ks_to_bl(native_geometry, native_ks)
    _close(
        [native_bl.t, native_bl.r, native_bl.theta, native_bl.phi],
        [py_bl.t, py_bl.r, py_bl.theta, py_bl.phi],
    )
    jac = jacobian_bl_to_ks(geometry, r, theta, phi)
    native_jac = native.jacobian_bl_to_ks(native_geometry, r, theta, phi)
    _close(native_jac, jac)
    vector = np.array([1.2, -0.3, 0.4, 0.5])
    covector = np.array([-0.8, 0.2, -0.1, 0.7])
    _close(native.transform_vector_bl_to_ks(native_jac, vector), transform_vector_bl_to_ks(jac, vector))
    _close(native.transform_vector_ks_to_bl(native_jac, vector), transform_vector_ks_to_bl(jac, vector))
    _close(native.transform_covector_bl_to_ks(native_jac, covector), transform_covector_bl_to_ks(jac, covector))
    _close(native.transform_covector_ks_to_bl(native_jac, covector), transform_covector_ks_to_bl(jac, covector))


def test_native_axis_and_flat_edge_cases():
    geometry = PyGeometry(1.0, 0.9, 0.0)
    native_geometry = _native_geometry(geometry)
    ks = native.bl_to_ks(native_geometry, 0.0, 10.0, 0.0, 0.0)
    assert ks.x == 0.0 and ks.y == 0.0 and ks.z == 10.0
    south = native.bl_to_ks(native_geometry, 0.0, 10.0, math.pi, 0.0)
    assert south.x == 0.0 and south.y == 0.0 and south.z == -10.0
    with pytest.raises(ValueError, match="spin axis"):
        native.ks_to_bl(native_geometry, native.KSEvent(0.0, 0.0, 0.0, 10.0))
    with pytest.raises(ValueError, match="spin axis"):
        native.jacobian_bl_to_ks(native_geometry, 10.0, math.pi, 0.0)
    flat = native.Geometry(0.0)
    with pytest.raises(ValueError, match="origin"):
        native.principal_null_covector(flat, 0.0, 0.0, 0.0)
    _close(native.metric(flat, 0.0, 0.0, 0.0), np.diag([-1.0, 1.0, 1.0, 1.0]), abs_tol=0.0)
    _, dg = native.metric_and_derivatives(flat, 0.0, 0.0, 0.0)
    _close(dg, 0.0, abs_tol=0.0)


def _assert_camera_parity(py_camera, native_camera, directions):
    _close(native_camera.frame, py_camera.frame)
    _close(native_camera.metric, py_camera.metric)
    _close(native_camera.u, py_camera.u)
    _close(native_camera.beta, py_camera.beta)
    native_geometry = native_camera.geometry
    for direction in directions:
        unit = _unit(direction)
        py_launch = py_camera.launch(unit)
        native_launch = native_camera.launch(unit)
        _close(native_launch["p_cov"], py_launch.p_cov)
        _close(native_launch["p_up"], py_launch.p_up)
        _close(native_launch["E"], py_launch.E)
        _close(native_launch["Lz"], py_launch.Lz)
        py_constants = constants_from_ks(
            py_camera.geometry, py_camera.event.x, py_camera.event.y, py_camera.event.z, py_launch.p_cov
        )
        native_constants = native.constants_from_ks(
            native_geometry,
            native_camera.event.x,
            native_camera.event.y,
            native_camera.event.z,
            native_launch["p_cov"],
        )
        _close(native_constants["E"], py_constants.E)
        _close(native_constants["L"], py_constants.L)
        _close(native_constants["Q"], py_constants.Q, abs_tol=1e-12)
        _close(native_constants["K"], py_constants.K, abs_tol=1e-12)
        _close(native_constants["p_r"], py_constants.p_r)
        _close(native_constants["p_theta"], py_constants.p_theta)
        _close(native_constants["null_residual"], 0.0, abs_tol=1e-12)
        assert native_constants["on_axis"] == py_constants.on_axis


@pytest.mark.parametrize("spec", FAST_CAMERAS, ids=lambda spec: spec.name)
def test_native_fast_cameras_match_python(spec):
    event = Event(spec.M, spec.a, spec.r, spec.theta, spec.phi, spec.charge)
    py_camera = PyObserver.from_bl(event, spec.model, spec.beta)
    native_camera = native.CartesianObserver.from_bl(
        spec.M, spec.a, spec.r, spec.theta, spec.phi, spec.charge, spec.model, spec.beta
    )
    _assert_camera_parity(py_camera, native_camera, FROZEN_DIRECTIONS[:4])


@pytest.mark.parametrize(
    "theta,roll,model,beta",
    [
        (0.0, 0.0, "static", None),
        (0.0, 0.4, "zamo", None),
        (math.pi, 0.0, "static", None),
        (0.0, 0.3, "boost", (0.1, -0.2, 0.05)),
        (0.0, 0.0, "infall", None),
        (math.radians(0.2), 0.0, "static", None),
    ],
)
def test_native_axial_and_near_axis_cameras(theta, roll, model, beta):
    event = Event(1.0, 0.9, 50.0, theta, 0.0, 0.0)
    py_camera = PyObserver.from_bl(event, model, beta, roll=roll)
    native_camera = native.CartesianObserver.from_bl(
        1.0, 0.9, 50.0, theta, 0.0, 0.0, model, beta, roll=roll
    )
    _assert_camera_parity(py_camera, native_camera, FROZEN_DIRECTIONS[:6])


def test_native_moving_charged_and_near_extremal_cameras():
    cases = [
        (Event(1.0, 0.9, 10.0, math.pi / 2, 0.0, 0.0), "prograde", None),
        (Event(1.0, 0.9, 10.0, math.pi / 2, 0.0, 0.0), "retrograde", None),
        (Event(1.0, -0.6, 4.0, math.pi / 2, 0.0, 0.7), "prograde", None),
        (Event(1.0, 0.9, 1.8, math.pi / 2, 0.0, 0.0), "infall", None),
        (Event(1.0, -0.7, 8.0, math.radians(63.0), 0.4, 0.4), "boost", (0.2, 0.1, -0.3)),
        (Event(1.0, 0.6, 8.0, math.pi / 2, 0.1, 0.8), "zamo", None),
        (Event(1.0, 0.8, 10.0, math.pi / 2, 0.0, 0.599999999999999), "zamo", None),
        (Event(0.0, 0.0, 50.0), "zamo", None),
    ]
    for event, model, beta in cases:
        py_camera = PyObserver.from_bl(event, model, beta)
        native_camera = native.CartesianObserver.from_bl(
            event.M, event.a, event.r, event.theta, event.phi, event.charge, model, beta
        )
        _assert_camera_parity(py_camera, native_camera, FROZEN_DIRECTIONS[:4])


def test_frozen_m4_baseline_fixtures_match_native_and_python():
    payload = json.loads(FIXTURE_PATH.read_text())
    assert payload["rays"]
    assert payload["geometry"]
    for item in payload["geometry"]:
        geometry = native.Geometry(item["M"], item["a"], item["charge"])
        py_geometry = PyGeometry(item["M"], item["a"], item["charge"])
        _close(native.kerr_radius(item["x"], item["y"], item["z"], item["a"]), item["r"])
        _close(native.metric(geometry, item["x"], item["y"], item["z"]), item["metric"])
        _close(metric(py_geometry, item["x"], item["y"], item["z"]), item["metric"])
        _close(native.inverse_metric(geometry, item["x"], item["y"], item["z"]), item["inverse_metric"])
    for ray in payload["rays"]:
        camera = ray["camera"]
        native_camera = native.CartesianObserver.from_bl(
            camera["M"],
            camera["a"],
            camera["r"],
            camera["theta"],
            camera["phi"],
            camera["charge"],
            camera["model"],
            camera["beta"],
            roll=camera["roll"],
        )
        launch = native_camera.launch(ray["direction"])
        _close(
            [native_camera.event.T, native_camera.event.x, native_camera.event.y, native_camera.event.z],
            [ray["event"]["T"], ray["event"]["x"], ray["event"]["y"], ray["event"]["z"]],
        )
        _close(launch["p_cov"], ray["p_cov"])
        _close(launch["E"], ray["E"])
        _close(launch["Lz"], ray["Lz"])
        constants = native.constants_from_ks(
            native_camera.geometry,
            native_camera.event.x,
            native_camera.event.y,
            native_camera.event.z,
            launch["p_cov"],
        )
        _close(constants["Q"], ray["Q"], abs_tol=1e-12)
        _close(constants["K"], ray["K"], abs_tol=1e-12)
        _close(constants["null_residual"], ray["null_residual"], abs_tol=1e-12)
        assert ray["trace"]["ray_class"] in {"escaped", "captured", "critical", "unresolved"}
        _close(ray["trace"]["E"], ray["E"])
        _close(ray["trace"]["L"], ray["Lz"])


def _strided(values):
    values = np.asarray(values, dtype=float)
    packed = np.zeros(2 * values.size, dtype=float)
    packed[::2] = values.reshape(-1)
    return packed[::2].reshape(values.shape)


def _reversed(values):
    values = np.asarray(values, dtype=float)
    return values[(slice(None, None, -1),) * values.ndim]


TRANSFORMS = (
    native.transform_vector_bl_to_ks,
    native.transform_vector_ks_to_bl,
    native.transform_covector_bl_to_ks,
    native.transform_covector_ks_to_bl,
)


def test_native_bindings_honor_strided_and_reversed_views():
    geometry = native.Geometry(1.0, 0.9, 0.0)
    strided_momentum = np.arange(8.0)[::2]
    assert strided_momentum.flags["C_CONTIGUOUS"] is False
    _close(native.axial_angular_momentum(strided_momentum, 1.0, 0.0), 4.0)

    momentum = np.array([-1.0, -0.2, 0.3, 0.1])
    for view in (_strided(momentum), _reversed(momentum)):
        expected = np.array(view, dtype=float, copy=True)
        assert view.flags["C_CONTIGUOUS"] is False
        _close(native.killing_energy(view), -expected[0])
        _close(native.axial_angular_momentum(view, 1.0, 0.0), expected[2])
        constants = native.constants_from_ks(geometry, 3.0, 0.9, 0.0, view)
        dense = native.constants_from_ks(geometry, 3.0, 0.9, 0.0, expected)
        _close(constants["E"], dense["E"])
        _close(constants["L"], dense["L"])
        _close(constants["Q"], dense["Q"], abs_tol=1e-12)
        _close(
            native.null_residual(geometry, 3.0, 0.9, 0.0, view),
            native.null_residual(geometry, 3.0, 0.9, 0.0, expected),
        )

    camera = native.CartesianObserver.from_bl(1.0, 0.9, 10.0, model="static")
    direction = np.array([0.0, 0.0, 1.0])
    for view in (_strided(direction), _reversed(direction)):
        expected = np.array(view, dtype=float, copy=True)
        assert view.flags["C_CONTIGUOUS"] is False
        _close(camera.launch(view)["p_cov"], camera.launch(expected)["p_cov"])

    beta = np.array([0.2, 0.1, -0.3])
    for view in (_strided(beta), _reversed(beta)):
        expected = np.array(view, dtype=float, copy=True)
        assert view.flags["C_CONTIGUOUS"] is False
        boosted = native.CartesianObserver.from_bl(1.0, 0.9, 10.0, model="boost", beta=view)
        dense_boost = native.CartesianObserver.from_bl(1.0, 0.9, 10.0, model="boost", beta=expected)
        _close(boosted.beta, dense_boost.beta)
        _close(boosted.frame, dense_boost.frame)

    jacobian = native.jacobian_bl_to_ks(geometry, 8.0, 0.7, -0.4)
    vector = np.array([1.2, -0.3, 0.4, 0.5])
    packed_jac = np.zeros((8, 8), dtype=float)
    packed_jac[::2, ::2] = jacobian
    strided_jac = packed_jac[::2, ::2]
    for transform in TRANSFORMS:
        for jac_view, vec_view in (
            (strided_jac, _strided(vector)),
            (_reversed(jacobian), _reversed(vector)),
        ):
            jac_expected = np.array(jac_view, dtype=float, copy=True)
            vec_expected = np.array(vec_view, dtype=float, copy=True)
            assert jac_view.flags["C_CONTIGUOUS"] is False
            assert vec_view.flags["C_CONTIGUOUS"] is False
            _close(transform(jac_view, vec_view), transform(jac_expected, vec_expected))


@pytest.mark.parametrize("transform", TRANSFORMS)
@pytest.mark.parametrize("jacobian", [np.eye(3), np.zeros((4, 3)), np.zeros((3, 4))])
def test_native_transforms_reject_wrong_shape_jacobians(transform, jacobian):
    with pytest.raises(ValueError, match="4x4"):
        transform(jacobian, np.ones(4))


def test_native_off_axis_boost_requires_beta():
    geometry = native.Geometry(1.0, 0.9, 0.0)
    with pytest.raises(ValueError, match="boost model requires beta"):
        native.CartesianObserver.from_bl(1.0, 0.9, 10.0, model="boost")
    with pytest.raises(ValueError, match="boost model requires beta"):
        native.CartesianObserver(geometry, 4.0, 0.0, 0.0, model="boost")


def _signed_equal(got, expected):
    assert got == expected
    assert math.copysign(1.0, got) == math.copysign(1.0, expected)


def test_tiny_superextremal_geometry_is_rejected():
    from simularity.bl.geodesic.metric import horizon_discriminant

    assert horizon_discriminant(1e-162, 2e-162, 0.0) == -5e-324
    with pytest.raises(ValueError, match="extremal bound"):
        PyGeometry(1e-162, 2e-162, 0.0)
    with pytest.raises(ValueError, match="extremal bound"):
        native.Geometry(1e-162, 2e-162, 0.0)
    _signed_equal(native.horizon_discriminant(1e-162, 2e-162, 0.0), -5e-324)


@pytest.mark.parametrize(
    "mass,spin,expected",
    [
        (float.fromhex("0x1.8p-538"), float.fromhex("0x1.0p-539"), 0.0),
        (float.fromhex("0x1.0p-539"), float.fromhex("0x1.8p-538"), -0.0),
        (float.fromhex("0x1.cp-538"), float.fromhex("0x1.08p-538"), 0.0),
        (float.fromhex("0x1.8p-539"), float.fromhex("0x1.98p-538"), -0.0),
        (float.fromhex("0x1.0p-537"), float.fromhex("0x1.68p-538"), 5e-324),
        (float.fromhex("0x1.0p-540"), float.fromhex("0x1.7p-538"), -5e-324),
        (float.fromhex("0x1.4p-538"), float.fromhex("0x1.8p-539"), 0.0),
        (float.fromhex("0x1.8p-539"), float.fromhex("0x1.4p-538"), -0.0),
        (float.fromhex("0x1.0p-537"), 0.0, 5e-324),
    ],
)
def test_native_subnormal_discriminant_rounding(mass, spin, expected):
    from simularity.bl.geodesic.metric import horizon_discriminant

    _signed_equal(horizon_discriminant(mass, spin, 0.0), expected)
    _signed_equal(native.horizon_discriminant(mass, spin, 0.0), expected)


def test_decimal_345_probe_is_extremal():
    from decimal import Decimal
    from simularity.bl.geodesic.metric import horizon_discriminant

    mass, spin, charge = 5.000000000000005e16, 3.000000000000003e16, 4.000000000000004e16
    assert Decimal(str(mass)) ** 2 == Decimal(str(spin)) ** 2 + Decimal(str(charge)) ** 2
    assert horizon_discriminant(mass, spin, charge) == 0.0
    assert native.horizon_discriminant(mass, spin, charge) == 0.0
    assert PyGeometry(mass, spin, charge).extremal()
    assert native.Geometry(mass, spin, charge).extremal()


@pytest.mark.parametrize("scale", [1.0, 1e16, 1e20, 1e100, 1e-100])
def test_scaled_345_triples_match_python_decimal_extremality(scale):
    from decimal import Decimal
    from simularity.bl.geodesic.metric import horizon_discriminant

    mass, spin, charge = 5.0 * scale, 3.0 * scale, 4.0 * scale
    python_disc = horizon_discriminant(mass, spin, charge)
    native_disc = native.horizon_discriminant(mass, spin, charge)
    _signed_equal(native_disc, python_disc)
    decimal_extremal = Decimal(str(mass)) ** 2 == Decimal(str(spin)) ** 2 + Decimal(str(charge)) ** 2
    if decimal_extremal and python_disc == 0.0:
        assert PyGeometry(mass, spin, charge).extremal()
        assert native.Geometry(mass, spin, charge).extremal()
    elif python_disc < 0.0:
        with pytest.raises(ValueError, match="extremal bound"):
            PyGeometry(mass, spin, charge)
        with pytest.raises(ValueError, match="extremal bound"):
            native.Geometry(mass, spin, charge)


def test_decimal_345_at_1e100_matches_python():
    from simularity.bl.geodesic.metric import horizon_discriminant

    mass, spin, charge = 5e100, 3e100, 4e100
    assert horizon_discriminant(mass, spin, charge) == 0.0
    assert native.horizon_discriminant(mass, spin, charge) == 0.0
    assert PyGeometry(mass, spin, charge).extremal()
    assert native.Geometry(mass, spin, charge).extremal()
