"""Milestone 2 fast regression cases. No production frames required."""

import json
from math import pi, sqrt

import numpy as np
import pytest

from simularity.bl.geodesic.critical import equatorial_photon_radius
from simularity.bl.geodesic.integrator import TraceResult
from simularity.bl.geodesic.potentials import RayClass, classify_radial
from simularity.bl.geodesic.render_identity import code_identity
from simularity.bl.observer import render
from simularity.bl.observer.critical import aberrate, clear, shell
from simularity.bl.observer.observer import Event, Observer
from simularity.bl.observer.validate import validate


def test_acceptance():
    failures = {
        name: (value, limit)
        for name, (value, limit) in validate().items()
        if not value <= limit
    }
    assert not failures


@pytest.mark.parametrize("spin", [0.9, -0.9])
@pytest.mark.parametrize("model", ["prograde", "retrograde"])
def test_orbit_cutoffs(spin, model):
    r = equatorial_photon_radius(1, spin, model == "prograde")
    with pytest.raises(ValueError):
        Observer(Event(1, spin, r), model)
    assert not Observer(Event(1, spin, r + 0.01), model).stable
    assert Observer(Event(1, spin, 10), model).stable


def test_domain():
    for t in (0, pi):
        with pytest.raises(ValueError):
            Observer(Event(1, 0.9, 5, t))
    with pytest.raises(ValueError):
        Observer(Event(1, 0, 2))
    with pytest.raises(ValueError):
        Observer(Event(1, 0.9, 1.8), "static")
    with pytest.raises(ValueError):
        Observer(Event(1, 0, 10), "boost", [0, 0, 1])
    with pytest.raises(ValueError):
        Observer(Event(1, 0.9, 5, 0.2), "prograde")


def test_infall_and_photon_normalization():
    o = Observer(Event(1, -0.9, 1.8, 0.7), "infall")
    np.testing.assert_allclose((o.metric @ o.u)[[0, 2, 3]], [-1, 0, 0], atol=1e-13)
    p = o.launch([0.6, 0, 0.8])
    cov = np.array([p.p_t, p.p_r, p.p_theta, p.L])
    assert abs(cov @ o.u + 1) < 1e-13
    assert abs(cov @ np.linalg.solve(o.metric, cov)) < 1e-13


def test_ergosphere_capture():
    o = Observer(Event(1, 0.9, 1.8))
    ray, g = render.trace(o, [0, 0, 1])
    assert ray.E < 0 and ray.ray_class == "captured" and np.isnan(g)


def test_double_root_accessibility():
    def kind(r, pr, q=18):
        return classify_radial(1, 0, r, pr, 1, 3, q)[0]

    assert kind(3, 0) == kind(10, 1) == kind(2.5, -1) == RayClass.CRITICAL
    assert kind(10, -1) == kind(10, 1, 18 + 1e-9) == RayClass.ESCAPED
    assert kind(2.5, 1) == kind(10, 1, 18 - 1e-9) == RayClass.CAPTURED
    assert kind(2.5, 1, 19) == RayClass.CAPTURED


@pytest.mark.parametrize(
    "event", [Event(1, 0, 3), Event(1, 0.9, 1.8), Event(1, -0.7, 8, 1.1)]
)
def test_critical_projection(event):
    z = Observer(event)
    moving = Observer(event, "boost", [0.2, 0.3, 0.1])
    curve = shell(z)
    mapped, _ = aberrate(curve, moving.beta)
    for i in range(0, len(curve), 512):
        for o, points in ((z, curve), (moving, mapped)):
            assert not clear(points[i], points)
            ray, g = render.trace(o, points[i])
            assert ray.ray_class == "critical"
            assert np.isnan(g)


@pytest.mark.parametrize("kind", ["captured", "critical", "unresolved"])
def test_masks(kind, monkeypatch):
    monkeypatch.setattr(render, "trace_launch", lambda *args, charge=0.0: TraceResult(kind))
    data = render.render(Observer(Event(1, 0, 10)), 1, pi / 2)
    assert data["ray_class"].item() == kind
    for key in render.FIELDS:
        assert np.isnan(data[key]).all()


def test_export_and_resume(tmp_path, monkeypatch):
    observer = Observer(Event(0, 0, 10), "boost", [0.2, 0, 0])
    data = render.export(tmp_path, observer, 3, pi / 2)
    with np.load(tmp_path / "fields.npz") as fields:
        for key in render.FIELDS:
            assert fields[key].dtype == np.float64
        np.testing.assert_allclose(fields["g4"], fields["g"] ** 4)
        np.testing.assert_equal(fields["temperature_ratio"], fields["g"])
        assert fields["g"][1, 1] == pytest.approx(sqrt(0.96) / 1.2)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["counts"]["escaped"] == 9
    assert len(list(tmp_path.glob("*.png"))) == 4
    calls = []
    monkeypatch.setattr(render, "render", lambda *a, **kw: calls.append(kw) or data)
    render.export(tmp_path, observer, 3, pi / 2)
    assert not calls
    render.export(tmp_path, observer, 3, pi / 2, outward=True)
    render.export(tmp_path, observer, 3, pi / 2, outward=True, rtol=1e-10)
    render.export(
        tmp_path, Observer(observer.event), 3, pi / 2, outward=True, rtol=1e-10
    )
    assert len(calls) == 3


def test_source_hash(tmp_path):
    for name in ("geodesic", "observer"):
        before = code_identity(tmp_path)
        domain = tmp_path / "src" / "simularity" / "bl" / name
        domain.mkdir(parents=True)
        (domain / "camera.py").write_text("# edited")
        assert code_identity(tmp_path) != before


def test_archive_gate(tmp_path):
    from simularity.bl.observer.validate import validate_archive

    data = render.export(tmp_path, Observer(Event(1, 0, 10), "static"), 3, pi / 2)
    path = tmp_path / "fields.npz"
    rows, counts = validate_archive(path)
    assert counts["escaped"] and counts["captured"]
    assert all(x <= limit for x, limit in rows.values())
    with np.load(path) as saved:
        key = saved["identity"]
    data["ray_class"][1, 1] = "unresolved"
    data["g4"][0, 0] *= 2
    data["g"][1, 1] = 1.0
    np.savez(path, identity=key, **data)
    rows, _ = validate_archive(path)
    assert rows["unresolved"][0] == rows["g invalid values"][0] == 1
    assert rows["g4 relative error"][0] > 0.9


@pytest.mark.parametrize("a,t", [(0.9, 1e-7), (-0.9, pi - 1e-7), (1.0, pi / 2)])
def test_shell_continuity(a, t):
    points = shell(Observer(Event(1, a, 6, t)))
    np.testing.assert_allclose(np.linalg.norm(points, axis=1), 1, atol=1e-12, rtol=0)
    assert np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1).max() < 0.01


@pytest.mark.parametrize("a", [-1.0, 1.0])
def test_extremal_horizon_accessibility(a):
    def classify(offset=0.0, eta=0.0, pr=1.0):
        return classify_radial(1, a, 6, pr, 1, a * (2 + offset), eta)

    assert classify() == (RayClass.CRITICAL, 1)
    assert classify(eta=3) == (RayClass.CRITICAL, 1)
    assert classify(pr=-1) == (RayClass.ESCAPED, None)
    assert classify(eta=8) == (RayClass.ESCAPED, 2)
    assert classify(-1e-9) == (RayClass.CAPTURED, None)
    kind, turn = classify(1e-9)
    assert kind == RayClass.ESCAPED and 1 < turn < 1.000001


@pytest.mark.parametrize("a", [-2.0, 2.0])
def test_projected_extremal_horizon(a):
    zamo = Observer(Event(2, a, 12))
    moving = Observer(zamo.event, "boost", [0.2, -0.1, 0.3])
    curve = shell(zamo, samples=64)
    # Both halves of the horizon segment including their shell endpoints.
    for n in curve[np.arange(-16, 17)]:
        shifted, _ = aberrate(n, moving.beta)
        for observer, direction in ((zamo, n), (moving, shifted)):
            ray, g = render.trace(observer, direction)
            assert ray.ray_class == "critical" and ray.turn == 2
            assert np.isnan(g)


@pytest.mark.parametrize("a", [-1.0, 1.0])
def test_extremal_exterior_shell(a):
    zamo = Observer(Event(1, a, 6))
    for n in shell(zamo, samples=256)[65:-64]:
        p = zamo.launch(n)
        kind, radius = classify_radial(1, a, 6, p.p_r, p.E, p.L, p.Q)
        assert kind == RayClass.CRITICAL and radius > 1
