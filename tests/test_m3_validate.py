"""Fast fixtures for the frozen M3 cross-chart comparison."""

from math import pi

import numpy as np
import pytest

from simularity.bl.geodesic.settings import V3_ANGLE, V5_ANGLE
from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.ks.sample import (
    AXIAL_CAMERAS,
    FAST_ABERRATION_EVENTS,
    FAST_CAMERAS,
    FULL_CAMERAS,
    FROZEN_DIRECTIONS,
    NEAR_EDGE_EXCLUSION_DEG,
    NEAR_EXTREMAL_NOTE,
    NULL_LIMIT,
    ORDINARY_SKY,
    SHADOW_EDGE,
    handoff_pair,
    sample_manifest,
)
from simularity.ks.trace import CartesianTraceResult
from simularity.ks.validate import Report, _compare_aberration, _compare_camera, validate


def test_frozen_sample_covers_required_families():
    names = {camera.name for camera in FULL_CAMERAS}
    families = {camera.family for camera in FULL_CAMERAS}
    assert {f"C{i}" for i in range(10)} <= names
    assert {"C3", "C5", "C7", "C7_axial"} <= names
    assert {
        "preset",
        "mirror",
        "axial",
        "near-axis",
        "moving",
        "charge",
        "spin-series",
        "charge-series",
        "inner-shell",
        "near-extremal",
        "extremal",
    } <= families
    assert any(camera.charge > 0 for camera in FULL_CAMERAS)
    assert any(camera.charge < 0 for camera in FULL_CAMERAS)
    assert any(camera.model == "prograde" for camera in FULL_CAMERAS)
    assert any(camera.model == "retrograde" for camera in FULL_CAMERAS)
    assert any(camera.model == "infall" for camera in FULL_CAMERAS)
    assert any(camera.model == "boost" for camera in FULL_CAMERAS)
    assert any(camera.r < 3.0 and camera.M == 1.0 for camera in FULL_CAMERAS)
    first, second = handoff_pair(10.0)
    assert first != second and first > 10.0 and second > first
    assert ORDINARY_SKY == V3_ANGLE == 1e-8
    assert SHADOW_EDGE == V5_ANGLE == 1e-7
    assert NEAR_EDGE_EXCLUSION_DEG == 0.1
    assert "unresolved" in NEAR_EXTREMAL_NOTE
    manifest = sample_manifest(fast=False)
    assert manifest["cameras"]
    assert {camera.name for camera in FAST_CAMERAS} <= names


def test_fast_cross_chart_validation_passes():
    report = validate(fast=True)
    assert report.passed, report.failures
    assert report.population
    assert report.c7_sequence
    assert report.axial["checks"]
    assert all(item["passed"] for item in report.axial["checks"])
    assert report.worst.get("direction", 0.0) <= ORDINARY_SKY
    assert report.worst.get("same_event_sky", 0.0) <= 1e-8


def test_equatorial_azimuthal_ray_survives_a_distant_handoff():
    from simularity.bl.observer.observer import Event
    from simularity.ks.camera import CartesianObserver
    from simularity.ks.trace import trace_launch

    camera = CartesianObserver.from_bl(Event(1.0, 0.9, 50.0), "static")
    launch = camera.launch([0.0, 0.0, 1.0])
    ray = trace_launch(camera, launch.p_cov, rtol=1e-13, atol=1e-14, handoff_r=250.0)
    assert ray.ray_class == "escaped" and ray.failure is None
    assert ray.theta == pytest.approx(pi / 2, abs=1e-12)


def test_fast_sample_keeps_charge_sign_and_inner_shell():
    families = {camera.family for camera in FAST_CAMERAS}
    assert "inner-shell" in families
    assert "charge" in families
    assert "near-extremal" in families
    charges = [camera.charge for camera in FAST_CAMERAS if camera.family == "charge"]
    assert any(q > 0 for q in charges) and any(q < 0 for q in charges)
    inner = next(camera for camera in FAST_CAMERAS if camera.name == "inner_kerr")
    assert inner.r == pytest.approx(1.8)
    assert inner.theta == pytest.approx(pi / 2)
    assert np.isfinite(inner.r)


def _score_one(camera, direction, *, check_radau=False, check_reference=False):
    report = Report()
    _compare_camera(
        report,
        camera,
        (np.asarray(direction, dtype=float),),
        rtol=VALIDATION_RTOL,
        atol=VALIDATION_ATOL,
        curve_samples=32,
        check_reference=check_reference,
        check_radau=check_radau,
        dps=20,
    )
    return report


def test_matching_unresolved_ordinary_ray_fails_validation(monkeypatch):
    unresolved = CartesianTraceResult("unresolved", failure="forced unresolved")

    def fake_trace_pair(*_args, **_kwargs):
        return unresolved, float("nan"), unresolved, float("nan")

    monkeypatch.setattr("simularity.ks.validate._trace_pair", fake_trace_pair)
    camera = next(item for item in FAST_CAMERAS if item.name == "C4")
    report = _score_one(camera, (1.0, 0.0, 0.0))
    assert not report.passed
    assert any(item["check"] == "unresolved" for item in report.failures)


def test_unresolved_exact_axis_ray_fails_validation(monkeypatch):
    unresolved = CartesianTraceResult("unresolved", failure="forced unresolved")

    def fake_trace_pair(*_args, **_kwargs):
        return unresolved, float("nan"), None, None

    monkeypatch.setattr("simularity.ks.validate._trace_pair", fake_trace_pair)
    report = _score_one(AXIAL_CAMERAS[0], (0.0, 0.0, 1.0))
    assert not report.passed
    assert any(item["check"] == "unresolved" for item in report.failures)


def test_diverging_radau_trajectory_fails_reference_check(monkeypatch):
    from simularity.ks.validate import _radau_handoff_state

    real = _radau_handoff_state

    def diverging_radau(*args, **kwargs):
        state = real(*args, **kwargs)
        if state is None:
            return None
        perturbed = np.array(state, dtype=float, copy=True)
        perturbed[2] += 0.5
        return perturbed

    monkeypatch.setattr("simularity.ks.validate._radau_handoff_state", diverging_radau)
    camera = next(item for item in FULL_CAMERAS if item.name == "C4")
    report = _score_one(camera, (1.0, 0.0, 0.0), check_radau=True)
    assert not report.passed
    assert any(item["check"] in {"radau", "radau-sky"} for item in report.failures)


def test_diverging_exact_axis_second_handoff_fails_validation(monkeypatch):
    from simularity.ks.validate import _trace_pair

    camera = AXIAL_CAMERAS[0]
    _first, second = handoff_pair(camera.r)
    real = _trace_pair

    def diverging_second(*args, **kwargs):
        ks_ray, g_ks, bl_ray, g_bl = real(*args, **kwargs)
        if kwargs.get("handoff_r") == second and ks_ray.ray_class == "escaped":
            ks_ray.theta = float(ks_ray.theta) + 0.1
            if ks_ray.turn is not None:
                ks_ray.turn = float(ks_ray.turn) + 1.0
        return ks_ray, g_ks, bl_ray, g_bl

    monkeypatch.setattr("simularity.ks.validate._trace_pair", diverging_second)
    direction = np.asarray(FROZEN_DIRECTIONS[2], dtype=float)
    report = _score_one(camera, direction, check_reference=True)
    assert not report.passed
    checks = {item["check"] for item in report.failures}
    assert checks & {"handoff-ks", "r_min", "reference"}


def test_near_extremal_bl_unresolved_is_not_tolerated(monkeypatch):
    camera = next(item for item in FULL_CAMERAS if item.name == "near_extremal")
    escaped = CartesianTraceResult("escaped", theta=1.2, phi=0.3, turn=1.0001, E=1.0)
    unresolved = CartesianTraceResult("unresolved", failure="forced BL failure", turn=1.0001)

    def fake_trace_pair(*_args, **_kwargs):
        return escaped, 1.0, unresolved, float("nan")

    monkeypatch.setattr("simularity.ks.validate._trace_pair", fake_trace_pair)
    report = _score_one(camera, (1.0, 0.0, 0.0))
    assert not report.passed
    assert any(item["check"] == "class" for item in report.failures)
    assert not report.conditioning


def test_matching_unresolved_same_event_pair_fails_validation(monkeypatch):
    from simularity.ks.validate import trace as real_trace

    unresolved = CartesianTraceResult("unresolved", failure="forced unresolved")
    seen = {"n": 0}

    def mixed_trace(*args, **kwargs):
        seen["n"] += 1
        if seen["n"] <= 4:
            return unresolved, float("nan")
        return real_trace(*args, **kwargs)

    monkeypatch.setattr("simularity.ks.validate.trace", mixed_trace)
    report = Report()
    _compare_aberration(
        report,
        FAST_ABERRATION_EVENTS[:1],
        rtol=VALIDATION_RTOL,
        atol=VALIDATION_ATOL,
        samples=32,
    )
    assert not report.passed
    assert any(item["check"] == "aberration-unresolved" for item in report.failures)
    assert report.population.get("aberration", {}).get("compared", 0) > 0


def _inflate_ks_drift(ray):
    if ray is None or ray.diagnostics is None:
        return
    ray.diagnostics.null_max = 1.0
    ray.diagnostics.e_max_abs = 1.0
    ray.diagnostics.l_max_abs = 1.0
    ray.diagnostics.q_max_abs = 1.0


def test_ks_b_and_captured_conservation_drift_fail_validation(monkeypatch):
    from simularity.ks.validate import _trace_pair

    camera = next(item for item in FAST_CAMERAS if item.name == "C4")
    _first, second = handoff_pair(camera.r)
    real = _trace_pair

    def drifting_second(*args, **kwargs):
        ks_ray, g_ks, bl_ray, g_bl = real(*args, **kwargs)
        if kwargs.get("handoff_r") == second:
            _inflate_ks_drift(ks_ray)
        return ks_ray, g_ks, bl_ray, g_bl

    monkeypatch.setattr("simularity.ks.validate._trace_pair", drifting_second)
    escaped = _score_one(camera, (1.0, 0.0, 0.0))
    assert not escaped.passed
    assert any(item["check"] == "null-drift" for item in escaped.failures)
    assert escaped.worst.get("drift_null", 0.0) > NULL_LIMIT
    assert escaped.worst.get("drift_E", 0.0) >= 1.0
    assert escaped.worst.get("drift_L", 0.0) >= 1.0
    assert escaped.worst.get("drift_Q", 0.0) >= 1.0

    def drifting_captured(*args, **kwargs):
        ks_ray, g_ks, bl_ray, g_bl = real(*args, **kwargs)
        if kwargs.get("sample_captured"):
            _inflate_ks_drift(ks_ray)
        return ks_ray, g_ks, bl_ray, g_bl

    monkeypatch.setattr("simularity.ks.validate._trace_pair", drifting_captured)
    captured = _score_one(camera, (-1.0, 0.0, 0.0))
    assert not captured.passed
    assert any(item["check"] == "null-drift" for item in captured.failures)
    assert captured.worst.get("drift_null", 0.0) > NULL_LIMIT
    assert captured.worst.get("drift_E", 0.0) >= 1.0
    assert captured.worst.get("drift_L", 0.0) >= 1.0
    assert captured.worst.get("drift_Q", 0.0) >= 1.0
