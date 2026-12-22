"""Fast fixtures for the frozen M3 cross-chart comparison."""

from math import pi

import numpy as np
import pytest

from m1.settings import V3_ANGLE, V5_ANGLE
from m3.sample import (
    FAST_CAMERAS,
    FULL_CAMERAS,
    NEAR_EDGE_EXCLUSION_DEG,
    NEAR_EXTREMAL_NOTE,
    ORDINARY_SKY,
    SHADOW_EDGE,
    handoff_pair,
    sample_manifest,
)
from m3.validate import validate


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
    from m2.observer import Event
    from m3.camera import CartesianObserver
    from m3.trace import trace_launch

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
