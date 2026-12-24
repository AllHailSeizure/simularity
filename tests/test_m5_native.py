"""C++20 equatorial-crossing fast path versus the M5 Python/SciPy reference."""

from math import cos, pi, radians, sin

import numpy as np
import pytest

from simularity.bl.observer.observer import Event, Observer
from simularity.ks.axial import pinhole_view
from simularity.ks.backend import BACKEND_CPP, BACKEND_PYTHON
from simularity.ks.camera import CartesianObserver
from simularity.disc.disc import ThinDisc
from simularity.disc.observables import (
    continuum_bolometric_intensity,
    line_spectrum,
    observed_flux,
    trace_disc_image,
)
from simularity.disc.trace import inner_stop_radius, outer_stop_radius, trace_disc_hit

RTOL = 1e-10
ATOL = 1e-12
HIT_ATOL = 2e-8
IMAGE_RTOL = 1e-7
IMAGE_ATOL = 1e-9


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def _camera(spin, theta_deg, r_o=40.0, model="static"):
    return CartesianObserver.from_bl(Event(1.0, spin, r_o, radians(theta_deg), 0.0), model)


def _assert_hit_parity(python_hit, cpp_hit, *, atol=HIT_ATOL):
    assert python_hit.hit == cpp_hit.hit
    assert python_hit.order == cpp_hit.order
    if not python_hit.hit:
        return
    assert cpp_hit.r == pytest.approx(python_hit.r, rel=0.0, abs=atol)
    assert cpp_hit.phi == pytest.approx(python_hit.phi, rel=0.0, abs=atol)
    assert cpp_hit.g == pytest.approx(python_hit.g, rel=0.0, abs=atol)
    assert cpp_hit.mu_em == pytest.approx(python_hit.mu_em, rel=0.0, abs=atol)


def _trace_pair(observer, direction, disc, *, rtol=RTOL, atol=ATOL):
    python_hit = trace_disc_hit(
        observer, direction, disc, rtol=rtol, atol=atol, backend=BACKEND_PYTHON
    )
    cpp_hit = trace_disc_hit(observer, direction, disc, rtol=rtol, atol=atol, backend=BACKEND_CPP)
    return python_hit, cpp_hit


@pytest.mark.parametrize("a_star", [0.0, 0.7, 0.998, -0.9])
def test_inner_and_outer_stops_match_python(a_star):
    disc = ThinDisc(1.0, a_star, 18.0)
    assert inner_stop_radius(disc) < disc.r_isco
    assert outer_stop_radius(disc, 40.0) > disc.r_out
    camera = _camera(a_star, 60.0)
    direction = _unit([-0.97, 0.24, 0.0])
    python_hit, cpp_hit = _trace_pair(camera, direction, disc)
    _assert_hit_parity(python_hit, cpp_hit)
    assert python_hit.hit


@pytest.mark.parametrize(
    "a_star, theta, direction",
    [
        (0.0, 60.0, [-0.97, 0.24, 0.0]),
        (0.7, 65.0, [-0.95, 0.20, 0.10]),
        (0.998, 70.0, [-0.96, 0.22, 0.08]),
        (-0.9, 75.0, [-0.94, 0.28, -0.06]),
    ],
)
def test_direct_hit_parity(a_star, theta, direction):
    disc = ThinDisc(1.0, a_star, 20.0)
    python_hit, cpp_hit = _trace_pair(_camera(a_star, theta), _unit(direction), disc)
    _assert_hit_parity(python_hit, cpp_hit)


def test_face_on_static_schwarzschild_parity():
    disc = ThinDisc(1.0, 0.0, 20.0)
    camera = CartesianObserver.from_bl(Event(1.0, 0.0, 50.0, 0.0, 0.0), "static")
    for alpha in (0.15, 0.20, 0.30, 0.40):
        direction = _unit([-cos(alpha), sin(alpha), 0.0])
        python_hit, cpp_hit = _trace_pair(camera, direction, disc)
        _assert_hit_parity(python_hit, cpp_hit, atol=5e-12)
        assert python_hit.hit


def test_equatorial_observer_and_exact_equatorial_rays():
    disc = ThinDisc(1.0, 0.0, 20.0)
    observer = Observer(Event(1.0, 0.0, 40.0, 0.5 * pi, 0.0), "static")
    camera = CartesianObserver.from_bl(observer.event, "static")
    equatorial = _unit([-1.0, 0.0, 0.0])
    python_hit, cpp_hit = _trace_pair(camera, equatorial, disc)
    _assert_hit_parity(python_hit, cpp_hit, atol=1e-9)
    assert python_hit.hit
    assert python_hit.r == pytest.approx(disc.r_out, abs=1e-9)
    assert python_hit.mu_em == pytest.approx(0.0, abs=1e-12)

    inclined = _unit([-0.9877, 0.1562, 0.0])
    python_hit, cpp_hit = _trace_pair(camera, inclined, disc)
    _assert_hit_parity(python_hit, cpp_hit)
    assert python_hit.hit
    assert python_hit.order == 0


@pytest.mark.parametrize("r_out", [13.0, 15.5])
def test_exact_equatorial_outer_edge_parity(r_out):
    disc = ThinDisc(1.0, 0.0, r_out)
    camera = CartesianObserver.from_bl(Event(1.0, 0.0, 40.0, 0.5 * pi, 0.0), "static")
    python_hit, cpp_hit = _trace_pair(camera, _unit([-1.0, 0.0, 0.0]), disc)
    _assert_hit_parity(python_hit, cpp_hit, atol=1e-12)
    assert cpp_hit.hit
    assert cpp_hit.r == pytest.approx(disc.r_out, abs=1e-12)


@pytest.mark.parametrize(
    "a_star, r_obs",
    [
        (0.3, 3.045076371622597),
        (-0.5, 3.325665231466419),
    ],
)
def test_exact_equatorial_inner_edge_parity(a_star, r_obs):
    disc = ThinDisc(1.0, a_star, 20.0)
    camera = CartesianObserver.from_bl(Event(1.0, a_star, r_obs, 0.5 * pi, 0.0), "static")
    python_hit, cpp_hit = _trace_pair(camera, _unit([1.0, 0.0, 0.0]), disc)
    _assert_hit_parity(python_hit, cpp_hit, atol=1e-12)
    assert cpp_hit.hit
    assert cpp_hit.r == pytest.approx(disc.r_isco, abs=1e-12)


def test_schwarzschild_turning_point_parity():
    disc = ThinDisc(1.0, 0.0, 15.0)
    observer = Observer(Event(1.0, 0.0, 40.0, radians(75.0), 0.0), "static")
    direction = np.array([-cos(0.129), -sin(0.129), 0.0])
    python_hit, cpp_hit = _trace_pair(observer, direction, disc)
    _assert_hit_parity(python_hit, cpp_hit)
    assert python_hit.hit
    assert python_hit.order == 1


@pytest.mark.parametrize(
    "a_star, direction",
    [
        (0.5, [-0.99334238, -0.10303753, -0.05151876]),
        (-0.9, [-0.9926567, 0.05409747, 0.10819493]),
    ],
)
def test_kerr_turning_point_parity(a_star, direction):
    disc = ThinDisc(1.0, a_star, 15.0)
    observer = Observer(Event(1.0, a_star, 40.0, radians(75.0), 0.0), "static")
    python_hit, cpp_hit = _trace_pair(observer, _unit(direction), disc)
    _assert_hit_parity(python_hit, cpp_hit)
    assert python_hit.hit
    assert python_hit.order >= 1


def test_higher_order_and_captured_parity():
    disc = ThinDisc(1.0, 0.0, 15.0)
    observer = Observer(Event(1.0, 0.0, 40.0, radians(75.0), 0.0), "static")
    for direction in (
        _unit([-0.98877108, 0.14943813, 0.0]),
        _unit([-0.99875026, 0.04997917, 0.0]),
    ):
        python_hit, cpp_hit = _trace_pair(observer, direction, disc)
        _assert_hit_parity(python_hit, cpp_hit)
        assert python_hit.hit


def test_miss_parity():
    disc = ThinDisc(1.0, 0.0, 12.0)
    camera = _camera(0.0, 20.0, r_o=50.0)
    direction = _unit([-0.2, 0.98, 0.0])
    python_hit, cpp_hit = _trace_pair(camera, direction, disc)
    _assert_hit_parity(python_hit, cpp_hit)


def test_moving_and_zamo_parity():
    disc = ThinDisc(1.0, 0.9, 20.0)
    direction = _unit([-0.97, 0.24, 0.0])
    for model, beta in (("zamo", None), ("static", None), ("boost", (0.1, 0.0, 0.15))):
        observer = Observer(Event(1.0, 0.9, 40.0, radians(60.0), 0.0), model, beta)
        python_hit, cpp_hit = _trace_pair(observer, direction, disc)
        _assert_hit_parity(python_hit, cpp_hit)
        assert python_hit.hit


@pytest.mark.parametrize("a_star, theta", [(0.0, 70.0), (0.7, 65.0), (0.998, 70.0), (-0.9, 75.0)])
def test_flux_map_and_line_spectrum_parity(a_star, theta):
    disc = ThinDisc(1.0, a_star, 18.0)
    camera = _camera(a_star, theta, r_o=50.0)
    python_map = trace_disc_image(
        camera, disc, 5, 5, pi / 3.2, rtol=IMAGE_RTOL, atol=IMAGE_ATOL, backend=BACKEND_PYTHON
    )
    cpp_map = trace_disc_image(
        camera,
        disc,
        5,
        5,
        pi / 3.2,
        rtol=IMAGE_RTOL,
        atol=IMAGE_ATOL,
        backend=BACKEND_CPP,
        workers=2,
    )
    assert np.array_equal(python_map.hit, cpp_map.hit)
    assert np.array_equal(python_map.order, cpp_map.order)
    if np.any(python_map.hit):
        assert cpp_map.r[python_map.hit] == pytest.approx(python_map.r[python_map.hit], abs=5e-7)
        assert cpp_map.phi[python_map.hit] == pytest.approx(python_map.phi[python_map.hit], abs=5e-7)
        assert cpp_map.g[python_map.hit] == pytest.approx(python_map.g[python_map.hit], abs=5e-7)
        assert cpp_map.mu_em[python_map.hit] == pytest.approx(
            python_map.mu_em[python_map.hit], abs=5e-7
        )
    python_flux = continuum_bolometric_intensity(python_map, disc)
    cpp_flux = continuum_bolometric_intensity(cpp_map, disc)
    assert cpp_flux == pytest.approx(python_flux, rel=1e-6, abs=1e-10)
    assert observed_flux(cpp_flux, cpp_map.delta_omega) == pytest.approx(
        observed_flux(python_flux, python_map.delta_omega), rel=1e-6, abs=1e-12
    )
    energy = np.linspace(2.5, 9.0, 81)
    python_spectrum = line_spectrum(python_map, energy, q=3.0, smoothing_sigma=0.0)
    cpp_spectrum = line_spectrum(cpp_map, energy, q=3.0, smoothing_sigma=0.0)
    assert cpp_spectrum.energy_flux == pytest.approx(
        python_spectrum.energy_flux, rel=1e-5, abs=1e-10
    )
    assert cpp_spectrum.photon_flux == pytest.approx(
        python_spectrum.photon_flux, rel=1e-5, abs=1e-10
    )


def test_unknown_backend_is_rejected():
    disc = ThinDisc(1.0, 0.0, 18.0)
    camera = _camera(0.0, 60.0)
    with pytest.raises(ValueError, match="backend"):
        trace_disc_hit(camera, camera.pointing(), disc, backend="fortran")


def test_pinhole_ray_parity_on_inclined_camera():
    disc = ThinDisc(1.0, 0.7, 18.0)
    camera = _camera(0.7, 65.0, r_o=50.0)
    direction = pinhole_view(-0.12, 0.08)
    python_hit, cpp_hit = _trace_pair(camera, direction, disc, rtol=IMAGE_RTOL, atol=IMAGE_ATOL)
    _assert_hit_parity(python_hit, cpp_hit, atol=5e-7)
