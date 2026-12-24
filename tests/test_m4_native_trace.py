"""C++20 single-ray DOP853 traces versus the Python Cartesian integrator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from simularity.bl.geodesic.angles import great_circle
from simularity.bl.geodesic.settings import H_TOL, K_ABS_TOL, K_REL_TOL, K_SWITCH, V3_ANGLE, VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.observer.critical import aberrate
from simularity.bl.observer.observer import Event, Observer
from simularity.ks.camera import CartesianObserver as PyObserver
from simularity.ks.geometry import Geometry as PyGeometry
from simularity.ks.integrator import hamiltonian_rhs as py_hamiltonian_rhs
from simularity.ks.sample import (
    CONSERVED_ABS,
    FAST_ABERRATION_EVENTS,
    NEAR_EDGE_EXCLUSION_DEG,
    NULL_LIMIT,
    R_MIN_ABS,
    SAME_EVENT_FREQUENCY,
    SAME_EVENT_SKY,
)
from simularity.ks.trace import constants_from_ks, trace_launch as py_trace_launch
from simularity.ks.validate import _separated
from simularity.bl.observer.critical import shell

import simularity.ks._native as native

FIXTURE_PATH = Path(__file__).with_name("m4_baseline_fixtures.json")
RTOL = 1e-10
ATOL = 1e-12


def _unit(direction):
    vector = np.asarray(direction, dtype=float)
    return vector / np.linalg.norm(vector)


def _native_camera(spec):
    return native.CartesianObserver.from_bl(
        spec["M"],
        spec["a"],
        spec["r"],
        spec["theta"],
        spec["phi"],
        spec["charge"],
        spec["model"],
        spec["beta"],
        roll=spec["roll"],
    )


def _python_camera(spec):
    event = Event(spec["M"], spec["a"], spec["r"], spec["theta"], spec["phi"], spec["charge"])
    return PyObserver.from_bl(event, spec["model"], spec["beta"], roll=spec["roll"])


def _carter_ok(geometry, constants, diagnostics):
    if diagnostics is None:
        return True
    energy = constants.E if constants.E else 1.0
    if diagnostics["null_max"] / (energy * energy) > NULL_LIMIT:
        return False
    if max(diagnostics["e_max_abs"], diagnostics["l_max_abs"]) > CONSERVED_ABS * max(
        1.0, abs(constants.E), abs(constants.L)
    ):
        return False
    scale = max(geometry.M, 1.0) ** 2 * (constants.E or 1.0) ** 2
    kappa = abs(constants.K) / max(scale, 1e-30)
    q_abs = diagnostics["q_max_abs"] / max(scale, 1e-30)
    q_rel = diagnostics["q_max_abs"] / max(abs(constants.Q), 1e-30)
    small = kappa < K_SWITCH or abs(constants.Q) / max(scale, 1e-30) < K_SWITCH
    return q_abs <= K_ABS_TOL if small else q_rel <= K_REL_TOL


def test_native_hamiltonian_rhs_matches_python():
    geometry = PyGeometry(1.0, 0.5, 0.6)
    native_geometry = native.Geometry(1.0, 0.5, 0.6)
    p = np.array([-1.1, 0.3, -0.4, 0.2])
    py = np.array(py_hamiltonian_rhs(geometry, 2.4, -1.1, 0.7, *p))
    cpp = native.hamiltonian_rhs(native_geometry, 2.4, -1.1, 0.7, p)
    np.testing.assert_allclose(cpp, py, atol=1e-14)
    strided = np.arange(8.0)
    strided[::2] = p
    view = strided[::2]
    assert view.flags["C_CONTIGUOUS"] is False
    np.testing.assert_allclose(
        native.hamiltonian_rhs(native_geometry, 2.4, -1.1, 0.7, view), cpp, atol=0.0
    )


def test_native_classification_matches_python_on_fixture_launches():
    from simularity.bl.geodesic.potentials import classify_radial

    payload = json.loads(FIXTURE_PATH.read_text())
    for ray in payload["rays"]:
        camera = ray["camera"]
        py_camera = _python_camera(camera)
        constants = constants_from_ks(
            py_camera.geometry, py_camera.event.x, py_camera.event.y, py_camera.event.z, ray["p_cov"]
        )
        if py_camera.geometry.flat:
            expected = "escaped"
            turn = None
        else:
            kind, turn = classify_radial(
                camera["M"],
                camera["a"],
                constants.r,
                constants.p_r,
                constants.E,
                constants.L,
                constants.Q,
                camera["charge"],
            )
            expected = kind.value
        native_class = native.classify_radial(
            camera["M"],
            camera["a"],
            constants.r,
            constants.p_r,
            constants.E,
            constants.L,
            constants.Q,
            camera["charge"],
        )
        assert native_class["ray_class"] == expected
        if turn is None:
            assert native_class["turn"] is None
        else:
            assert native_class["turn"] == pytest.approx(turn, abs=R_MIN_ABS)


def test_frozen_fixture_native_traces_match_python_and_physics():
    payload = json.loads(FIXTURE_PATH.read_text())
    compared = 0
    for ray in payload["rays"]:
        spec = ray["camera"]
        py_camera = _python_camera(spec)
        native_camera = _native_camera(spec)
        direction = _unit(ray["direction"])
        py_launch = py_camera.launch(direction)
        py_ray = py_trace_launch(py_camera, py_launch.p_cov, rtol=RTOL, atol=ATOL)
        native_ray = native.trace_launch(
            native_camera, native_camera.launch(direction)["p_cov"], rtol=RTOL, atol=ATOL
        )
        expected = ray["trace"]["ray_class"]
        assert py_ray.ray_class == expected
        # Away from the shadow edge the native class must match Python.
        if py_ray.ray_class != "critical":
            assert native_ray["ray_class"] == py_ray.ray_class
        if py_ray.ray_class == "escaped":
            assert native_ray["theta"] is not None and native_ray["phi"] is not None
            angle = great_circle(native_ray["theta"], native_ray["phi"], py_ray.theta, py_ray.phi)
            assert angle < V3_ANGLE
            fixture_angle = great_circle(
                native_ray["theta"], native_ray["phi"], ray["trace"]["theta"], ray["trace"]["phi"]
            )
            assert fixture_angle < V3_ANGLE
            assert native_ray["frequency"] == pytest.approx(1.0 / native_ray["E"], rel=0, abs=1e-15)
            constants = constants_from_ks(
                py_camera.geometry,
                py_camera.event.x,
                py_camera.event.y,
                py_camera.event.z,
                py_launch.p_cov,
            )
            if py_ray.turn is not None and native_ray["turn"] is not None:
                assert abs(native_ray["turn"] - py_ray.turn) <= R_MIN_ABS
            if native_ray["r_min"] is not None and not py_camera.geometry.flat:
                assert native_ray["r_min"] > py_camera.geometry.outer_horizon() - 1e-8
        # #34 physical tolerances are scored at the validation pair.
        native_validated = native.trace_launch(
            native_camera,
            native_camera.launch(direction)["p_cov"],
            rtol=VALIDATION_RTOL,
            atol=VALIDATION_ATOL,
        )
        assert native_validated["ray_class"] == py_ray.ray_class or py_ray.ray_class == "critical"
        if native_validated["ray_class"] == "escaped":
            constants = constants_from_ks(
                py_camera.geometry,
                py_camera.event.x,
                py_camera.event.y,
                py_camera.event.z,
                py_launch.p_cov,
            )
            if native_validated["diagnostics"] is not None:
                assert _carter_ok(py_camera.geometry, constants, native_validated["diagnostics"])
            py_validated = py_trace_launch(
                py_camera, py_launch.p_cov, rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL
            )
            if py_validated.theta is not None and native_validated["theta"] is not None:
                assert (
                    great_circle(
                        native_validated["theta"],
                        native_validated["phi"],
                        py_validated.theta,
                        py_validated.phi,
                    )
                    < V3_ANGLE
                )
            if py_validated.turn is not None and native_validated["r_min"] is not None:
                assert abs(native_validated["r_min"] - py_validated.turn) <= R_MIN_ABS
            assert native_validated["frequency"] == pytest.approx(
                1.0 / native_validated["E"], rel=0, abs=1e-15
            )
        compared += 1
    assert compared == len(payload["rays"])


def test_native_trace_observer_matches_python_direction_api():
    camera = PyObserver.from_bl(Event(1.0, 0.9, 10.0), "static")
    native_camera = native.CartesianObserver.from_bl(1.0, 0.9, 10.0, model="static")
    direction = np.array([0.4, 0.2, math.sqrt(1.0 - 0.16 - 0.04)])
    py_ray = py_trace_launch(camera, camera.launch(direction).p_cov, rtol=RTOL, atol=ATOL)
    native_ray = native.trace_observer(native_camera, direction, rtol=RTOL, atol=ATOL)
    assert native_ray["ray_class"] == py_ray.ray_class == "escaped"
    assert great_circle(native_ray["theta"], native_ray["phi"], py_ray.theta, py_ray.phi) < V3_ANGLE
    reversed_direction = direction[::-1]
    assert reversed_direction.flags["C_CONTIGUOUS"] is False
    native_reversed = native.trace_observer(native_camera, reversed_direction, rtol=RTOL, atol=ATOL)
    assert native_reversed["ray_class"] == native_ray["ray_class"]


def test_native_same_event_aberration_matches_physics():
    seeds = ((1.0, 0.2, 0.1), (1.0, -0.3, -0.3), (-0.2, 0.4, -1.0))
    compared = 0
    for spec in FAST_ABERRATION_EVENTS[:2]:
        event = Event(spec.M, spec.a, spec.r, spec.theta, spec.phi, spec.charge)
        zamo = native.CartesianObserver.from_bl(spec.M, spec.a, spec.r, spec.theta, spec.phi, spec.charge, "zamo")
        moving = native.CartesianObserver.from_bl(
            spec.M, spec.a, spec.r, spec.theta, spec.phi, spec.charge, spec.model, spec.beta
        )
        zamo_bl = Observer(event, "zamo")
        moving_bl = Observer(event, spec.model, spec.beta)
        curve = shell(zamo_bl, samples=512)
        moving_curve, _ = aberrate(curve, moving_bl.beta)
        for seed in seeds:
            seed = _unit(seed)
            other, factor = aberrate(seed, moving_bl.beta)
            if not (_separated(seed, curve) and _separated(other, moving_curve, degrees=NEAR_EDGE_EXCLUSION_DEG)):
                continue
            first = native.trace_observer(zamo, seed, rtol=RTOL, atol=ATOL)
            second = native.trace_observer(moving, other, rtol=RTOL, atol=ATOL)
            if first["ray_class"] != "escaped" or second["ray_class"] != "escaped":
                continue
            angle = great_circle(first["theta"], first["phi"], second["theta"], second["phi"])
            freq = abs(second["frequency"] - factor * first["frequency"]) / max(
                abs(factor * first["frequency"]), 1e-30
            )
            assert angle < SAME_EVENT_SKY
            assert freq < SAME_EVENT_FREQUENCY
            compared += 1
    assert compared > 0


def test_native_trace_rejects_bad_shapes_and_nonfinite_inputs():
    camera = native.CartesianObserver.from_bl(1.0, 0.9, 10.0, model="static")
    with pytest.raises(ValueError, match="length-4"):
        native.trace_launch(camera, np.ones(3))
    with pytest.raises(ValueError, match="finite"):
        native.trace_launch(camera, np.array([-1.0, np.nan, 0.0, 0.0]))
    with pytest.raises(ValueError, match="three-component"):
        native.trace_observer(camera, np.ones(2))
    state = np.array([0.0, 3.0, 0.9, 0.0, -1.0, -1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="state must be"):
        native.integrate_hamiltonian(camera.geometry, state[:4])
    reversed_state = state[::-1]
    assert reversed_state.flags["C_CONTIGUOUS"] is False
    packed = native.integrate_hamiltonian(
        camera.geometry, reversed_state, orientation="forward", lam_max=0.01, rtol=1e-8, atol=1e-10
    )
    dense = native.integrate_hamiltonian(
        camera.geometry, reversed_state.copy(), orientation="forward", lam_max=0.01, rtol=1e-8, atol=1e-10
    )
    np.testing.assert_allclose(packed["state"], dense["state"])


def test_native_polar_axis_rays_escape_and_match_python():
    pi = math.pi
    cases = (
        (0.0, 0.0, (0.0, 1.0, 0.0), pi),
        (0.0, 0.0, (0.0, -1.0, 0.0), 0.0),
        (1.0, 0.9, (0.0, 1.0, 0.0), None),
        (1.0, 0.9, (0.0, -1.0, 0.0), None),
        (1.0, 0.0, (0.0, 1.0, 0.0), None),
        (1.0, 0.0, (0.0, -1.0, 0.0), None),
    )
    for M, a, direction, expected_theta in cases:
        py_camera = PyObserver.from_bl(Event(M, a, 10.0), "zamo")
        native_camera = native.CartesianObserver.from_bl(M, a, 10.0)
        direction = np.asarray(direction, dtype=float)
        py_ray = py_trace_launch(
            py_camera,
            py_camera.launch(direction).p_cov,
            rtol=VALIDATION_RTOL,
            atol=VALIDATION_ATOL,
        )
        native_ray = native.trace_observer(
            native_camera, direction, rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL
        )
        assert py_ray.ray_class == "escaped" and py_ray.failure is None
        assert native_ray["ray_class"] == "escaped" and native_ray["failure"] is None
        assert native_ray["theta"] is not None and native_ray["phi"] is not None
        assert great_circle(native_ray["theta"], native_ray["phi"], py_ray.theta, py_ray.phi) < V3_ANGLE
        if expected_theta is not None:
            assert py_ray.theta == pytest.approx(expected_theta, abs=1e-12)
            assert native_ray["theta"] == pytest.approx(expected_theta, abs=1e-12)


def test_native_horizon_crossing_and_nfev_budget():
    geometry = native.Geometry(1.0, 0.9, 0.0)
    state = np.array([0.0, 3.0, 0.9, 0.0, -1.0, -1.0, 0.0, 0.0])
    result = native.integrate_hamiltonian(
        geometry, state, orientation="forward", rtol=1e-13, atol=1e-14, lam_max=1.7
    )
    # Principal nulls run inward through the future horizon; lam_max then stops
    # the integrator after the crossing, which is the physical check here.
    assert result["r"] < geometry.outer_horizon()
    assert result["diagnostics"]["null_max"] < H_TOL
    camera = native.CartesianObserver.from_bl(1.0, 0.9, 10.0, model="static")
    launch = camera.launch(camera.pointing(outward=False))
    failed = native.trace_launch(
        camera, launch["p_cov"], sample_captured=True, nfev_max=1, rtol=RTOL, atol=ATOL
    )
    assert failed["ray_class"] == "unresolved"
    assert failed["failure"] == "field-evaluation budget exhausted"
