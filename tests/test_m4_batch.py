"""Batched C++20 execution, backend switching and native validation fixtures."""

from __future__ import annotations

import math

import numpy as np
import pytest

from simularity.bl.geodesic.settings import V3_ANGLE, VALIDATION_ATOL, VALIDATION_RTOL
from simularity.bl.observer.observer import Event
from simularity.ks.backend import require_backend, results_from_batch, trace_batch, trace_observer
from simularity.ks.camera import CartesianObserver
from simularity.ks.render import render, trace
from simularity.ks.validate import validate

import simularity.ks._native as native


def _camera():
    return CartesianObserver.from_bl(Event(1.0, 0.9, 10.0), "static")


def _native_camera():
    return native.CartesianObserver.from_bl(1.0, 0.9, 10.0, model="static")


def _directions():
    raw = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.4, 0.2, math.sqrt(1.0 - 0.16 - 0.04)],
            [0.0, 0.0, 1.0],
            [-0.35, 0.45, 0.8215838362577492],
            [0.15, 0.55, 0.8215838362577492],
        ],
        dtype=float,
    )
    return raw / np.linalg.norm(raw, axis=1)[:, None]


def test_unknown_backend_raises():
    with pytest.raises(ValueError, match="backend must be"):
        require_backend("openmp")
    with pytest.raises(ValueError, match="backend must be"):
        trace(_camera(), [1.0, 0.0, 0.0], backend="gpu")
    with pytest.raises(ValueError, match="backend must be"):
        render(_camera(), 2, math.pi / 2, backend="numba")
    with pytest.raises(ValueError, match="backend must be"):
        validate(fast=True, backend="cuda")


def test_empty_and_invalid_worker_batches():
    camera = _native_camera()
    empty = native.trace_batch(camera, np.zeros((0, 3)), workers=2)
    assert empty["theta"].shape == (0,)
    assert list(empty["ray_class"]) == []
    with pytest.raises(ValueError, match="workers"):
        native.trace_batch(camera, _directions(), workers=0)
    with pytest.raises(ValueError, match="workers"):
        native.trace_launch_batch(camera, np.zeros((0, 4)), workers=-1)
    # A rejected batch must not abort the interpreter.
    recovered = native.trace_batch(camera, _directions()[:1], workers=2, rtol=1e-10, atol=1e-12)
    assert recovered["ray_class"][0] in {"escaped", "captured", "critical", "unresolved"}


def test_strided_and_noncontiguous_batch_inputs_match_contiguous():
    camera = _native_camera()
    directions = _directions()
    packed = np.zeros((directions.shape[0], 6), dtype=float)
    packed[:, ::2] = directions
    view = packed[:, ::2]
    assert view.flags["C_CONTIGUOUS"] is False
    dense = native.trace_batch(camera, directions, workers=1, rtol=1e-10, atol=1e-12)
    strided = native.trace_batch(camera, view, workers=3, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(dense["ray_class"], strided["ray_class"])
    np.testing.assert_array_equal(dense["theta"], strided["theta"])
    np.testing.assert_array_equal(dense["phi"], strided["phi"])
    reversed_rows = directions[::-1]
    assert reversed_rows.flags["C_CONTIGUOUS"] is False
    flipped = native.trace_batch(camera, reversed_rows, workers=2, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(flipped["ray_class"], dense["ray_class"][::-1])


def test_batch_is_bit_for_bit_identical_across_worker_counts():
    camera = _native_camera()
    directions = _directions()
    one = native.trace_batch(camera, directions, workers=1, rtol=1e-10, atol=1e-12)
    many = native.trace_batch(camera, directions, workers=4, rtol=1e-10, atol=1e-12)
    for key in ("theta", "phi", "frequency", "r_min", "turn", "E", "L", "Q", "K", "null_max"):
        np.testing.assert_array_equal(one[key], many[key])
    np.testing.assert_array_equal(one["ray_class"], many["ray_class"])
    launches = np.vstack([camera.launch(direction)["p_cov"] for direction in directions])
    launch_one = native.trace_launch_batch(camera, launches, workers=1, rtol=1e-10, atol=1e-12)
    launch_many = native.trace_launch_batch(camera, launches, workers=3, rtol=1e-10, atol=1e-12)
    np.testing.assert_array_equal(launch_one["theta"], launch_many["theta"])
    for i, direction in enumerate(directions):
        single = native.trace_observer(camera, direction, rtol=1e-10, atol=1e-12)
        assert single["ray_class"] == one["ray_class"][i]
        if single["theta"] is None:
            assert np.isnan(one["theta"][i])
        else:
            assert single["theta"] == one["theta"][i]
            assert single["phi"] == one["phi"][i]


def test_batch_rejects_bad_shapes_and_nonfinite_values():
    camera = _native_camera()
    with pytest.raises(ValueError, match="shape"):
        native.trace_batch(camera, np.ones((4, 2)))
    with pytest.raises(ValueError, match="finite"):
        native.trace_batch(camera, np.array([[1.0, np.nan, 0.0]]))
    with pytest.raises(ValueError, match="shape"):
        native.trace_launch_batch(camera, np.ones((2, 3)))


def test_backend_switch_matches_python_away_from_the_shadow_edge():
    camera = _camera()
    direction = np.array([0.4, 0.2, math.sqrt(1.0 - 0.16 - 0.04)])
    py_ray, py_g = trace(camera, direction, 1e-10, 1e-12, backend="python")
    cpp_ray, cpp_g = trace(camera, direction, 1e-10, 1e-12, backend="cpp")
    assert py_ray.ray_class == cpp_ray.ray_class == "escaped"
    from simularity.bl.geodesic.angles import great_circle

    assert great_circle(py_ray.theta, py_ray.phi, cpp_ray.theta, cpp_ray.phi) < V3_ANGLE
    assert cpp_g == pytest.approx(py_g, rel=1e-12)
    native_ray = trace_observer(camera, direction, rtol=1e-10, atol=1e-12, backend="cpp")
    assert native_ray.ray_class == cpp_ray.ray_class


def test_cpp_render_matches_python_classes_on_a_tiny_frame():
    camera = _camera()
    python = render(camera, 4, math.radians(80), backend="python", rtol=1e-10, atol=1e-12)
    cpp = render(camera, 4, math.radians(80), backend="cpp", workers=2, rtol=1e-10, atol=1e-12)
    # Class agreement is required away from the unresolved/critical edge.
    both_ordinary = (python["ray_class"] != "unresolved") & (cpp["ray_class"] != "unresolved")
    assert np.array_equal(python["ray_class"][both_ordinary], cpp["ray_class"][both_ordinary])
    escaped = (python["ray_class"] == "escaped") & (cpp["ray_class"] == "escaped")
    assert escaped.any()
    from simularity.bl.geodesic.angles import great_circle

    for j, i in np.argwhere(escaped):
        assert great_circle(python["theta"][j, i], python["phi"][j, i], cpp["theta"][j, i], cpp["phi"][j, i]) < V3_ANGLE


def _unit(direction):
    packed = np.asarray(direction, dtype=float)
    return packed / np.linalg.norm(packed)


def _assert_optional_close(left, right, *, abs_tol):
    if np.isnan(left) or np.isnan(right):
        assert np.isnan(left) and np.isnan(right)
        return
    assert left == pytest.approx(right, abs=abs_tol, rel=0.0)


@pytest.mark.parametrize(
    "label,camera_factory,direction,sample_captured",
    [
        ("outward-curved", _camera, [1.0, 0.0, 0.0], False),
        ("inward-turning-curved", _camera, [-0.35, 0.45, 0.8215838362577492], False),
        ("captured", _camera, [-1.0, 0.0, 0.0], False),
        ("captured-sampled", _camera, [-1.0, 0.0, 0.0], True),
        (
            "flat-space",
            lambda: CartesianObserver.from_bl(Event(0.0, 0.0, 50.0), "zamo"),
            [1.0, 0.0, 0.0],
            False,
        ),
    ],
)
def test_python_and_cpp_batches_share_r_min_and_turn(label, camera_factory, direction, sample_captured):
    camera = camera_factory()
    packed = _unit(direction)
    python = trace_batch(
        camera,
        packed,
        backend="python",
        sample_captured=sample_captured,
        rtol=1e-10,
        atol=1e-12,
    )
    cpp = trace_batch(
        camera,
        packed,
        backend="cpp",
        workers=1,
        sample_captured=sample_captured,
        rtol=1e-10,
        atol=1e-12,
    )
    assert python["ray_class"][0] == cpp["ray_class"][0]
    _assert_optional_close(python["turn"][0], cpp["turn"][0], abs_tol=1e-10)
    _assert_optional_close(python["r_min"][0], cpp["r_min"][0], abs_tol=1e-8)
    if label == "outward-curved":
        assert python["ray_class"][0] == "escaped"
        assert np.isnan(python["turn"][0]) and np.isnan(cpp["turn"][0])
        assert python["r_min"][0] == pytest.approx(camera.r, abs=1e-12)
        assert cpp["r_min"][0] == pytest.approx(camera.r, abs=1e-12)
    elif label == "inward-turning-curved":
        assert python["ray_class"][0] == "escaped"
        assert np.isfinite(python["turn"][0]) and np.isfinite(cpp["turn"][0])
        assert np.isfinite(python["r_min"][0]) and np.isfinite(cpp["r_min"][0])
        assert python["r_min"][0] == pytest.approx(python["turn"][0], abs=1e-8)
    elif label == "captured":
        assert python["ray_class"][0] == "captured"
        assert np.isnan(python["turn"][0]) and np.isnan(cpp["turn"][0])
        assert np.isnan(python["r_min"][0]) and np.isnan(cpp["r_min"][0])
    elif label == "captured-sampled":
        assert python["ray_class"][0] == "captured"
        assert np.isnan(python["turn"][0]) and np.isnan(cpp["turn"][0])
        assert np.isfinite(python["r_min"][0]) and np.isfinite(cpp["r_min"][0])
    elif label == "flat-space":
        assert python["ray_class"][0] == "escaped"
        assert np.isnan(python["turn"][0]) and np.isnan(cpp["turn"][0])
        assert python["r_min"][0] == pytest.approx(camera.r, abs=1e-12)
        assert cpp["r_min"][0] == pytest.approx(camera.r, abs=1e-12)


def test_cpp_render_identity_changes_with_native_fingerprint(monkeypatch):
    from simularity.ks.render import render_identity

    camera = _camera()
    kwargs = dict(
        chart="kerr-schild",
        outward=False,
        rtol=1e-10,
        atol=1e-12,
        handoff_r=None,
    )
    python_identity = render_identity(camera, 4, math.pi / 2, backend="python", **kwargs)
    assert "native" not in python_identity
    cpp_identity = render_identity(camera, 4, math.pi / 2, backend="cpp", **kwargs)
    assert isinstance(cpp_identity["native"], str) and len(cpp_identity["native"]) == 64
    assert cpp_identity["grite"]["name"] == "GRITE"
    assert len(cpp_identity["grite"]["revision"]) == 40
    monkeypatch.setattr("simularity.ks.render._native_engine_identity", lambda: "0" * 64)
    changed = render_identity(camera, 4, math.pi / 2, backend="cpp", **kwargs)
    assert changed["native"] == "0" * 64
    assert changed != cpp_identity
    unchanged_python = render_identity(camera, 4, math.pi / 2, backend="python", **kwargs)
    assert unchanged_python == python_identity


def test_python_backend_batch_stays_independent():
    camera = _camera()
    batch = trace_batch(camera, _directions(), backend="python", rtol=1e-10, atol=1e-12)
    assert batch["backend"] == "python"
    assert batch["n"] == len(_directions())
    assert set(batch["ray_class"]) <= {"escaped", "captured", "critical", "unresolved"}
    for key in ("n_steps", "n_eval", "null_max", "e_max_abs", "l_max_abs", "q_max_abs"):
        assert key in batch
        assert len(batch[key]) == batch["n"]


def test_results_from_batch_accepts_python_and_cpp_backends():
    camera = _camera()
    directions = _directions()
    for backend in ("python", "cpp"):
        batch = trace_batch(camera, directions, backend=backend, workers=2, rtol=1e-10, atol=1e-12)
        rays = results_from_batch(batch)
        assert len(rays) == len(directions)
        assert [ray.ray_class for ray in rays] == list(batch["ray_class"])
        assert any(ray.diagnostics is not None and ray.diagnostics.n_eval > 0 for ray in rays)
        empty = trace_batch(camera, np.zeros((0, 3)), backend=backend, workers=2)
        assert results_from_batch(empty) == []
    stripped = trace_batch(camera, directions[:1], backend="python", rtol=1e-10, atol=1e-12)
    for key in ("n_steps", "n_eval", "null_max", "e_max_abs", "l_max_abs", "q_max_abs"):
        stripped.pop(key)
    recovered = results_from_batch(stripped)
    assert len(recovered) == 1
    assert recovered[0].ray_class == stripped["ray_class"][0]
    assert recovered[0].diagnostics is None


def test_native_observer_preserves_cartesian_event():
    from simularity.ks.backend import native_observer
    from simularity.ks.charts import BLEvent, bl_to_ks
    from simularity.ks.geometry import Geometry

    geometry = Geometry(1.0, 0.8, 0.6)
    event = bl_to_ks(geometry, BLEvent(0.0, 10.0, math.pi / 2, 0.0))
    camera = CartesianObserver(geometry, event.x, event.y, event.z, "zamo", T=event.T)
    converted = native_observer(camera)
    assert converted.event.x == camera.event.x
    assert converted.event.y == camera.event.y
    assert converted.event.z == camera.event.z
    assert converted.event.T == camera.event.T


def test_native_v1_flat_identity():
    from simularity.bl.geodesic.angles import great_circle
    from simularity.bl.geodesic.configs import CONFIGS
    from simularity.bl.geodesic.flatsky import flat_sky
    from simularity.bl.geodesic.settings import V1_ANGLE
    from simularity.ks.axial import observer_for_configuration, pinhole_view

    cfg = CONFIGS["C0"]
    camera = observer_for_configuration(cfg, "zamo")
    x, y = 0.2, -0.15
    ray = trace_observer(
        camera, pinhole_view(x, y), rtol=VALIDATION_RTOL, atol=VALIDATION_ATOL, backend="cpp"
    )
    ref_th, ref_ph = flat_sky(x, y, cfg.theta_o, cfg.phi_o)
    assert ray.ray_class == "escaped"
    assert great_circle(ray.theta, ray.phi, ref_th, ref_ph) <= V1_ANGLE


def test_fast_native_validate_backend_cpp():
    report = validate(fast=True, backend="cpp")
    assert report.passed, report.failures
    assert report.sample["backend"] == "cpp"
    assert report.worst.get("direction", 0.0) <= 1e-8


def test_axial_v12_cpp_catches_wrong_native_classes(monkeypatch):
    """Axial V12 must score native classes inside and outside the shadow."""
    from simularity.bl.geodesic.camera import alpha_of
    from simularity.bl.geodesic.settings import V5_ANGLE
    from simularity.ks.axial import axial_observer, check_v12
    from simularity.ks.configs import C7_AXIAL
    from simularity.ks.critical import axial_curve_for_observer
    import simularity.ks.axial as axial

    observer = axial_observer(C7_AXIAL)
    curve = axial_curve_for_observer(observer)
    passed = check_v12(observer, C7_AXIAL, size=16, backend="cpp")
    assert passed.passed, passed.detail

    original = axial.trace_pinhole

    def wrong_inside(observer, x, y, **kwargs):
        ray = original(observer, x, y, **kwargs)
        if alpha_of(x, y) < curve.alpha - V5_ANGLE:
            ray.ray_class = "escaped"
            ray.failure = None
        return ray

    monkeypatch.setattr(axial, "trace_pinhole", wrong_inside)
    inside = check_v12(observer, C7_AXIAL, size=16, backend="cpp")
    assert not inside.passed, inside.detail
    assert "disagree=" in inside.detail
    assert "disagree=0" not in inside.detail

    def wrong_outside(observer, x, y, **kwargs):
        ray = original(observer, x, y, **kwargs)
        if alpha_of(x, y) > curve.alpha + V5_ANGLE:
            ray.ray_class = "captured"
            ray.failure = None
        return ray

    monkeypatch.setattr(axial, "trace_pinhole", wrong_outside)
    outside = check_v12(observer, C7_AXIAL, size=16, backend="cpp")
    assert not outside.passed, outside.detail
    assert "disagree=" in outside.detail
    assert "disagree=0" not in outside.detail


def test_native_v6_fails_when_horizontal_sign_reversed(monkeypatch):
    """Schwarzschild V5 is even in L, so V6 must score signed native L/E."""
    from simularity.bl.geodesic.configs import CONFIGS
    import simularity.ks.native_validate as native_validate

    cfg = CONFIGS["C1"]
    passed, detail = native_validate.score_v6(cfg)
    assert passed, detail

    original = native_validate._native_constants

    def reversed_l(camera, direction):
        constants = dict(original(camera, direction))
        constants["L"] = -float(constants["L"])
        return constants

    monkeypatch.setattr(native_validate, "_native_constants", reversed_l)
    passed, detail = native_validate.score_v6(cfg)
    assert not passed, detail
    assert "ξ left=" in detail


def test_native_batch_cli_helpers_default_workers():
    from simularity.ks.backend import default_workers

    assert default_workers(2) == 2
    with pytest.raises(ValueError, match="workers"):
        default_workers(0)
    camera = _native_camera()
    batch = native.trace_batch(camera, _directions()[:1], workers=native.hardware_workers(), rtol=1e-10, atol=1e-12)
    assert batch["ray_class"][0] in {"escaped", "captured", "critical", "unresolved"}
    _ = VALIDATION_RTOL, VALIDATION_ATOL
