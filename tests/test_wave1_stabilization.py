"""Wave-1 stabilization checks for near-axis tails, classification, disc status,
zero-spin shadows, and the high-precision reference."""

from __future__ import annotations

from math import pi, sqrt

import mpmath as mp
import numpy as np
import pytest

from simularity.bl.geodesic.angles import great_circle
from simularity.bl.geodesic.camera import launch_from_pinhole
from simularity.bl.geodesic.critical import build_curve, kerr_curve, schwarzschild_curve
from simularity.bl.geodesic.polar import PolarContinuationError
from simularity.bl.geodesic.potentials import RayClass, classify_radial
from simularity.bl.geodesic.trace import trace_pinhole
from simularity.bl.observer.observer import Event, Observer
from simularity.bl.observer.render import trace as trace_bl
from simularity.disc.disc import ThinDisc
from simularity.disc.observables import DiscHitMap, require_resolved_hit_map, trace_disc_image
from simularity.disc.trace import trace_disc_hit
from simularity.ks.backend import BACKEND_CPP, BACKEND_PYTHON, native_module, native_observer
from simularity.ks.camera import CartesianObserver, pinhole_view
from simularity.ks.render import trace as trace_ks
from simularity.reference.kerr import ReferenceError, sky, sky_axial, sky_axial_pinhole, sky_pinhole
from simularity.reference.schwarzschild import sky_direction
from simularity.xmm.fit import HitMapCache


def _sky_vector(theta, phi):
    return np.array(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)],
        dtype=float,
    )


@pytest.mark.parametrize("x", [0.0, 5e-13, -5e-13, 1e-12, -1e-12])
@pytest.mark.parametrize("handoff_r", [200.0, 400.0])
def test_near_axis_bl_sky_matches_schwarzschild(x, handoff_r):
    with mp.workdps(60):
        offset = mp.mpf(repr(x))
        alpha = mp.atan(mp.sqrt(1 + offset * offset))
        beta = mp.pi / 2 if x == 0.0 else mp.atan2(1, offset)
        th, ph = sky_direction(alpha, beta, r_o=10, dps=60)
    ray = trace_pinhole(1.0, 0.0, 10.0, pi / 2, 0.0, float(x), 1.0, handoff_r=handoff_r)
    assert ray.ray_class == "escaped"
    assert ray.failure is None
    err = great_circle(ray.theta, ray.phi, float(th), float(ph))
    assert err < 1e-8
    launch = launch_from_pinhole(1.0, 0.0, 10.0, pi / 2, float(x), 1.0)
    assert ray.E == pytest.approx(launch.E, rel=0.0, abs=1e-12)
    assert ray.L == pytest.approx(launch.L, rel=0.0, abs=1e-12)
    assert ray.Q == pytest.approx(launch.Q, rel=0.0, abs=1e-10)
    if x == 0.0:
        assert abs(ray.phi - pi) < 1e-8 or abs(ray.phi + pi) < 1e-8 or abs(ray.phi) < 1e-8


@pytest.mark.parametrize("backend", [BACKEND_PYTHON, BACKEND_CPP])
def test_near_axis_cartesian_handoff_sky(backend):
    event = Event(1.0, 0.0, 10.0, pi / 6, 1.0)
    camera = CartesianObserver.from_bl(event, "static")
    direction = pinhole_view(0.0, 0.53, outward=True)
    near, _ = trace_ks(camera, direction, handoff_r=200.0, backend=backend)
    far, _ = trace_ks(camera, direction, handoff_r=400.0, backend=backend)
    assert near.ray_class == "escaped"
    assert far.ray_class == "escaped"
    err = great_circle(near.theta, near.phi, far.theta, far.phi)
    limit = 5e-10 if backend == BACKEND_PYTHON else 5e-10
    assert err < limit
    assert near.E == pytest.approx(far.E, rel=0.0, abs=1e-12)
    assert near.L == pytest.approx(far.L, rel=0.0, abs=1e-12)


def test_polar_continuation_preserves_unwrapped_azimuth():
    from math import pi

    from simularity.bl.geodesic.polar import continue_tail_polar_cap

    kwargs = dict(
        M=1.0, a=0.0, E=1.0, L=1e-6, Q=1.0, K=1.0,
        u=0.01, w=0.0, chi=1e-12, p_chi=1.0, hemisphere=1,
        rtol=1e-12, atol=1e-13, charge=0.0,
    )
    base = continue_tail_polar_cap(phi=0.0, **kwargs)
    wound = continue_tail_polar_cap(phi=4.0 * pi, **kwargs)
    assert wound["phi"] - base["phi"] == pytest.approx(4.0 * pi, rel=0.0, abs=1e-9)


def test_polar_continuation_failure_is_unresolved(monkeypatch):
    def boom(*_args, **_kwargs):
        raise PolarContinuationError("forced polar failure")

    monkeypatch.setattr("simularity.bl.geodesic.integrator.continue_bl_polar_cap", boom)
    ray = trace_pinhole(1.0, 0.0, 10.0, pi / 2, 0.0, 5e-13, 1.0)
    assert ray.ray_class == "unresolved"
    assert ray.failure is not None


@pytest.mark.parametrize("r, s", [(6.0, 1e-9), (10.0, -1e-9)])
def test_near_tangent_schwarzschild_rays_escape(r, s):
    event = Event(1.0, 0.0, r)
    observer = Observer(event, "static")
    camera = CartesianObserver.from_bl(event, "static")
    n = (s, 0.0, sqrt(1.0 - s * s))
    assert trace_bl(observer, n)[0].ray_class == "escaped"
    for backend in (BACKEND_PYTHON, BACKEND_CPP):
        assert trace_ks(camera, n, backend=backend)[0].ray_class == "escaped"
    photon = observer.launch(n)
    kind, _turn = classify_radial(1.0, 0.0, r, photon.p_r, photon.E, photon.L, photon.Q)
    assert kind is RayClass.ESCAPED
    native = native_module()
    native_kind = native.classify_radial(1.0, 0.0, r, photon.p_r, photon.E, photon.L, photon.Q, 0.0)
    assert native_kind["ray_class"] == "escaped"


@pytest.mark.parametrize("r", [2.5, 6.0, 10.0])
def test_radial_component_sweep_matches_reference(r):
    event = Event(1.0, 0.0, r)
    observer = Observer(event, "static")
    native = native_module()
    samples = [-1e-3, -1e-6, -1e-9, 0.0, 1e-9, 1e-6, 1e-3, 0.2, -0.2]
    for s in samples:
        nz = sqrt(max(0.0, 1.0 - s * s))
        n = (s, 0.0, nz)
        photon = observer.launch(n)
        kind, _turn = classify_radial(1.0, 0.0, r, photon.p_r, photon.E, photon.L, photon.Q)
        native_kind = native.classify_radial(
            1.0, 0.0, r, photon.p_r, photon.E, photon.L, photon.Q, 0.0
        )
        assert native_kind["ray_class"] == kind.value
        traced = trace_bl(observer, n)[0].ray_class
        if kind is RayClass.CRITICAL:
            assert traced in {"critical", "captured", "escaped"}
        else:
            assert traced == kind.value
        # Analytic Schwarzschild: |b| ≶ 3√3 M decides capture versus scatter
        # together with the allowed side of the radial potential.
        b = abs(photon.L / photon.E) if photon.E else np.inf
        b_c = 3.0 * sqrt(3.0)
        if r > 3.0 and abs(s) > 1e-12 and photon.p_r < 0.0:
            assert kind is RayClass.ESCAPED
        if r > 3.0 and b > b_c + 1e-8:
            assert kind is RayClass.ESCAPED
        if r < 3.0 and photon.p_r > 0.0 and b < b_c - 1e-6:
            assert kind is RayClass.CAPTURED


def test_double_root_classification_is_preserved():
    # Equatorial Schwarzschild photon orbit: b = 3√3, r = 3.
    b = 3.0 * sqrt(3.0)
    kind, turn = classify_radial(1.0, 0.0, 3.0, 0.0, 1.0, b, 0.0)
    assert kind is RayClass.CRITICAL
    assert turn == pytest.approx(3.0)
    native = native_module()
    payload = native.classify_radial(1.0, 0.0, 3.0, 0.0, 1.0, b, 0.0, 0.0)
    assert payload["ray_class"] == "critical"


def _disc_camera(theta=pi / 2, r=40.0):
    return CartesianObserver.from_bl(Event(1.0, 0.0, r, theta, 0.0), "static")


@pytest.mark.parametrize("backend", [BACKEND_PYTHON, BACKEND_CPP])
def test_disc_status_hit_miss_and_limits(backend):
    disc = ThinDisc(1.0, 0.0, 20.0)
    hit_cam = CartesianObserver.from_bl(Event(1.0, 0.0, 40.0, pi / 3, 0.0), "static")
    hit_dir = np.array([-0.97, 0.24, 0.0])
    hit_dir = hit_dir / np.linalg.norm(hit_dir)
    hit = trace_disc_hit(hit_cam, hit_dir, disc, backend=backend)
    assert hit.hit
    assert hit.status == "hit"

    miss_cam = _disc_camera(theta=20.0 * pi / 180.0, r=50.0)
    miss_dir = np.array([-0.2, 0.98, 0.0])
    miss_dir = miss_dir / np.linalg.norm(miss_dir)
    miss = trace_disc_hit(miss_cam, miss_dir, disc, backend=backend)
    assert not miss.hit
    assert miss.status == "miss"

    inclined = _disc_camera(theta=pi / 6, r=40.0)
    short = trace_disc_hit(inclined, (-1.0, 0.0, 0.0), disc, backend=backend, lam_max=1.0)
    assert not short.hit
    assert short.status == "affine_limit"
    assert short.r is None

    if backend == BACKEND_CPP:
        failed = trace_disc_hit(
            inclined, (-1.0, 0.0, 0.0), disc, backend=backend, nfev_max=1
        )
        assert not failed.hit
        assert failed.status == "solver_failure"


def test_python_disc_solver_failure_is_not_a_miss(monkeypatch):
    class Failed:
        status = -1
        t = np.array([0.0])
        t_events = []
        y = np.zeros((8, 1))
        y_events = []
        sol = None
        message = "forced failure"

    monkeypatch.setattr("simularity.disc.trace._integrate_segment", lambda *a, **k: Failed())
    disc = ThinDisc(1.0, 0.0, 20.0)
    camera = _disc_camera(theta=pi / 6, r=40.0)
    ray = trace_disc_hit(camera, (-1.0, 0.0, 0.0), disc, backend=BACKEND_PYTHON)
    assert not ray.hit
    assert ray.status == "solver_failure"


@pytest.mark.parametrize("backend", [BACKEND_PYTHON, BACKEND_CPP])
def test_disc_hit_map_and_cache_surface_unresolved(backend, tmp_path, monkeypatch):
    disc = ThinDisc(1.0, 0.0, 20.0)
    camera = _disc_camera(theta=pi / 6, r=40.0)
    hit_map = trace_disc_image(camera, disc, 2, 2, pi / 3.2, backend=backend)
    assert hit_map.status is not None
    assert hit_map.status.shape == hit_map.hit.shape
    assert hit_map.unresolved_count() == 0
    require_resolved_hit_map(hit_map)

    native = native_module()
    directions = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    batch = native.trace_disc_batch(
        native_observer(camera),
        directions,
        disc.M,
        disc.a_star,
        disc.r_out,
        lam_max=1.0,
    )
    assert "status" in batch
    assert any(status != "miss" and status != "hit" for status in batch["status"])

    unresolved = DiscHitMap(
        hit=np.zeros((1, 1), dtype=bool),
        r=np.full((1, 1), np.nan),
        phi=np.full((1, 1), np.nan),
        g=np.full((1, 1), np.nan),
        mu_em=np.full((1, 1), np.nan),
        order=np.zeros((1, 1), dtype=int),
        x=np.zeros((1, 1)),
        y=np.zeros((1, 1)),
        delta_omega=np.ones((1, 1)),
        fov=0.1,
        status=np.array([["affine_limit"]], dtype="U16"),
    )
    with pytest.raises(RuntimeError, match="unresolved"):
        require_resolved_hit_map(unresolved)

    cache = HitMapCache(tmp_path / "hitmaps", r_o=40.0, size=2, half_width=8.0, backend=backend)

    def fake_trace(*_args, **_kwargs):
        return unresolved

    monkeypatch.setattr("simularity.xmm.fit.trace_disc_image", fake_trace)
    with pytest.raises(RuntimeError, match="unresolved"):
        cache.get(0.0, 30.0)


@pytest.mark.parametrize("charge", [0.0, 0.5])
@pytest.mark.parametrize("theta_o", [pi / 2, pi / 6, 0.2, 0.05])
def test_zero_spin_shadow_constants_match_relaunch(charge, theta_o):
    curve = build_curve(1.0, 0.0, 10.0, theta_o, charge=charge)
    assert curve is not None
    equatorial = schwarzschild_curve(1.0, 10.0, charge=charge)
    assert curve.alpha[0] == pytest.approx(equatorial.alpha[0], rel=0.0, abs=1e-15)
    assert np.allclose(np.hypot(curve.x, curve.y), np.hypot(equatorial.x, equatorial.y))
    inside = curve.contains_pinhole(0.0, 0.0)
    assert inside
    for index in (0, len(curve.x) // 4, int(np.argmax(curve.x)), len(curve.x) // 2):
        launched = launch_from_pinhole(1.0, 0.0, 10.0, theta_o, float(curve.x[index]), float(curve.y[index]), charge=charge)
        assert curve.xi[index] == pytest.approx(launched.xi, rel=0.0, abs=1e-10)
        assert curve.eta[index] == pytest.approx(launched.eta, rel=0.0, abs=1e-9)
    tabulated = kerr_curve(1.0, 0.0, 10.0, theta_o, n_psi=64, charge=charge)
    launched = launch_from_pinhole(1.0, 0.0, 10.0, theta_o, float(tabulated.x[3]), float(tabulated.y[3]), charge=charge)
    assert tabulated.xi[3] == pytest.approx(launched.xi, rel=0.0, abs=1e-10)
    assert tabulated.eta[3] == pytest.approx(launched.eta, rel=0.0, abs=1e-9)


def test_issue_84_inclined_shadow_sample():
    curve = build_curve(1.0, 0.0, 10.0, pi / 6)
    i = int(np.argmax(curve.x))
    launched = launch_from_pinhole(1.0, 0.0, 10.0, pi / 6, curve.x[i], curve.y[i])
    assert curve.xi[i] == pytest.approx(launched.xi, rel=0.0, abs=1e-12)
    assert curve.eta[i] == pytest.approx(launched.eta, rel=0.0, abs=1e-10)
    assert curve.xi[i] == pytest.approx(-2.59807621, rel=0.0, abs=1e-7)
    assert curve.eta[i] == pytest.approx(20.25, rel=0.0, abs=1e-7)


@pytest.mark.parametrize("charge", [0.0, 0.4])
def test_axial_reference_requires_outer_exterior(charge):
    spin = 0.9 if charge == 0.0 else 0.5
    r_plus = 1.0 + sqrt(1.0 - spin * spin - charge * charge)
    r_minus = 1.0 - sqrt(1.0 - spin * spin - charge * charge)
    with pytest.raises(ReferenceError, match="outer horizon"):
        sky_axial(1.0, spin, 0.1, -1.0, 0.0, 0.0, charge=charge)
    with pytest.raises(ReferenceError, match="outer horizon"):
        sky_axial(1.0, spin, r_minus * 0.5, -1.0, 0.0, 0.0, charge=charge)
    with pytest.raises(ReferenceError, match="outer horizon"):
        sky_axial(1.0, spin, r_plus - 1e-12, -1.0, 0.0, 0.0, charge=charge)
    exterior = sky_axial(1.0, spin, 10.0, -1.0, 0.0, 0.0, charge=charge)
    assert exterior["class"] == "escaped"


def _cartesian_sky(r_o, theta_o, phi_o, n_r, n_theta, n_phi):
    st, ct = np.sin(theta_o), np.cos(theta_o)
    sp, cp = np.sin(phi_o), np.cos(phi_o)
    e_r = np.array([st * cp, st * sp, ct])
    e_th = np.array([ct * cp, ct * sp, -st])
    e_ph = np.array([-sp, cp, 0.0])
    source = -n_r * e_r - n_theta * e_th - n_phi * e_ph
    theta = float(np.arccos(np.clip(source[2], -1.0, 1.0)))
    phi = float(np.arctan2(source[1], source[0]))
    return theta, phi


@pytest.mark.parametrize("n_r", [1.0, -1.0])
def test_flat_central_ray_matches_cartesian(n_r):
    theta_o, phi_o = 1.0, 0.3
    ref = sky(0.0, 0.0, 10.0, theta_o, phi_o, n_r, 0.0, 0.0, dps=30)
    assert ref["class"] == "escaped"
    theta, phi = _cartesian_sky(10.0, theta_o, phi_o, n_r, 0.0, 0.0)
    assert float(ref["theta"]) == pytest.approx(theta, rel=0.0, abs=1e-12)
    dphi = abs((float(ref["phi"]) - phi + pi) % (2 * pi) - pi)
    assert dphi < 1e-12


def test_flat_pinhole_and_axial_central_rays():
    pinhole = sky_pinhole(0.0, 0.0, 10.0, 1.0, 0.0, 0.0, 0.0)
    assert pinhole["class"] == "escaped"
    axial = sky_axial_pinhole(0.0, 0.0, 10.0, 0.0, 0.0)
    assert axial["class"] == "escaped"
    assert float(axial["theta"]) == pytest.approx(pi, rel=0.0, abs=1e-12)
    outward = sky_axial(0.0, 0.0, 10.0, -1.0, 0.0, 0.0)
    assert outward["class"] == "escaped"
    assert float(outward["theta"]) == pytest.approx(0.0, abs=1e-12)
    nearby = sky_pinhole(0.0, 0.0, 10.0, 1.0, 0.0, 1e-8, 0.0)
    assert nearby["class"] == "escaped"
    assert abs(float(nearby["theta"]) - float(pinhole["theta"])) < 1e-6
