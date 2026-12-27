"""Python/C++ parity for sky lookup, Doppler/Planck shift, and star quads."""

from __future__ import annotations

import math

import numpy as np
import pytest

from simularity.sky.backend import native_available
from simularity.sky.frames import equatorial_unit_vectors
from simularity.ks.backend import native_module
from simularity.sky.milkyway import sky_map_from_array, synthetic_marker_map
from simularity.sky.project import (
    integrate_intensity,
    observed_omega_grid,
    project_stars_quads,
    unlensed_corner_sky,
    weak_field_corner_sky,
)
from simularity.sky.render import render_physical_sky
from simularity.sky.shift import (
    JOHNSON_V0_LUX,
    scale_sky_xyz,
    shifted_blackbody_xyz,
    star_observed_xyz,
)

pytestmark = pytest.mark.skipif(not native_available(), reason="native sky helpers are required")


def test_milky_way_sample_parity():
    sky = synthetic_marker_map(40.0, -10.0, width=64, height=32, peak=2.0)
    ra = np.array([40.0, 200.0, 0.0, 359.0])
    dec = np.array([-10.0, 40.0, 90.0, -80.0])
    python = sky.sample_xyz(ra, dec, backend="python")
    cpp = sky.sample_xyz(ra, dec, backend="cpp", workers=2)
    np.testing.assert_allclose(cpp, python, rtol=1e-12, atol=1e-12)
    vectors = equatorial_unit_vectors(ra, dec)
    np.testing.assert_allclose(
        sky.sample_xyz_vectors(vectors, backend="cpp"),
        sky.sample_xyz_vectors(vectors, backend="python"),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("coordinate", ["ra", "dec"])
@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("workers", [1, 2])
def test_nonfinite_sky_coordinates_raise(coordinate, invalid, workers):
    sky = synthetic_marker_map(40.0, -10.0, width=16, height=8)
    ra = np.array([0.0, invalid if coordinate == "ra" else 0.0])
    dec = np.array([0.0, invalid if coordinate == "dec" else 0.0])
    for backend in ("python", "cpp"):
        with pytest.raises(ValueError, match="RA and Dec must be finite"):
            sky.sample_xyz(ra, dec, backend=backend, workers=workers)
    # Exercise the underlying binding too, bypassing the Python preflight.
    with pytest.raises(ValueError, match="RA and Dec must be finite"):
        native_module().sample_sky_xyz(sky.pixels, ra, dec, ra_increases_left=True, workers=workers)


def test_milky_way_rounded_wrap_at_south_pole():
    pixels = np.arange(4 * 8 * 3, dtype=float).reshape(4, 8, 3)
    sky = sky_map_from_array(pixels)
    ra = np.nextafter(157.5, np.inf)
    for backend in ("python", "cpp"):
        sampled = sky.sample_xyz(ra, -90.0, backend=backend)
        np.testing.assert_allclose(sampled, pixels[-1, 0], rtol=0.0, atol=1e-12)


def test_doppler_planck_shift_parity():
    background = shifted_blackbody_xyz(3000.0, 1.0, backend="python")
    np.testing.assert_allclose(
        shifted_blackbody_xyz(3000.0, 2.0, backend="cpp"),
        shifted_blackbody_xyz(3000.0, 2.0, backend="python"),
        rtol=1e-10,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        star_observed_xyz(3000.0, 1.4, 1.0, 1e-4, backend="cpp"),
        star_observed_xyz(3000.0, 1.4, 1.0, 1e-4, backend="python"),
        rtol=1e-10,
        atol=1e-12,
    )
    image = np.broadcast_to(background, (4, 5, 3)).copy()
    image[1, 2] *= 0.25
    g = np.linspace(0.8, 1.4, 20).reshape(4, 5)
    python = scale_sky_xyz(image, g, background_teff_k=3000.0, backend="python")
    cpp = scale_sky_xyz(image, g, background_teff_k=3000.0, backend="cpp", workers=2)
    np.testing.assert_allclose(cpp, python, rtol=1e-10, atol=1e-12)
    inferred_python = scale_sky_xyz(image, 1.2, backend="python")
    inferred_cpp = scale_sky_xyz(image, 1.2, backend="cpp")
    np.testing.assert_allclose(inferred_cpp, inferred_python, rtol=1e-8, atol=1e-10)


def test_star_quad_projection_parity():
    size = 16
    fov = math.radians(30.0)
    corners = unlensed_corner_sky(size, fov, math.radians(90.0), 0.0)
    omega = observed_omega_grid(size, fov)
    rng = np.random.default_rng(3)
    stars = rng.normal(size=(128, 3))
    stars /= np.linalg.norm(stars, axis=1, keepdims=True)
    flux = rng.uniform(0.2, 1.5, size=len(stars))
    python = project_stars_quads(stars, flux, corners, omega, backend="python")
    cpp = project_stars_quads(stars, flux, corners, omega, backend="cpp", workers=2)
    np.testing.assert_allclose(cpp, python, rtol=1e-10, atol=1e-12)
    assert integrate_intensity(cpp, omega) == pytest.approx(
        integrate_intensity(python, omega), rel=1e-10
    )

    lensed = weak_field_corner_sky(17, 6.0 * math.sqrt(4.0 / 400.0), 1.0, 400.0)
    omega_lens = observed_omega_grid(17, 6.0 * math.sqrt(4.0 / 400.0))
    source = np.array([[1.0, 0.0, 0.0]])
    python_ring = project_stars_quads(source, np.array([1.0]), lensed, omega_lens, backend="python")
    cpp_ring = project_stars_quads(source, np.array([1.0]), lensed, omega_lens, backend="cpp")
    np.testing.assert_allclose(cpp_ring, python_ring, rtol=1e-10, atol=1e-12)
    python_peak = np.unravel_index(np.argmax(python_ring), python_ring.shape)
    cpp_peak = np.unravel_index(np.argmax(cpp_ring), cpp_ring.shape)
    assert cpp_peak == python_peak


def test_physical_sky_render_parity_small_grid():
    sky = synthetic_marker_map(180.0, 0.0, width=64, height=32, peak=1.2)
    stars = equatorial_unit_vectors([180.0, 190.0], [0.0, 5.0])
    flux = np.array([1.0, 0.4])
    python = render_physical_sky(
        12, math.radians(40.0), sky, stars, flux, g_sky=1.1, backend="python"
    )
    cpp = render_physical_sky(
        12, math.radians(40.0), sky, stars, flux, g_sky=1.1, backend="cpp", workers=2
    )
    np.testing.assert_allclose(cpp["background_xyz"], python["background_xyz"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(cpp["star_intensity"], python["star_intensity"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(cpp["source_omega"], python["source_omega"], rtol=1e-12, atol=1e-14)
    assert cpp["integrated_star_flux"] == pytest.approx(python["integrated_star_flux"], rel=1e-10)
    assert cpp["peak_star_pixel"] == python["peak_star_pixel"]


@pytest.mark.parametrize("backend", ["python", "cpp"])
@pytest.mark.parametrize("theta_o,phi_o", [(math.pi / 2, 0.0), (0.7, 1.1), (0.0, 0.7)])
def test_weak_field_render_keeps_requested_camera_frame(backend, theta_o, phi_o):
    size, fov = 5, math.radians(35.0)
    sky = sky_map_from_array(np.arange(8 * 16 * 3, dtype=float).reshape(8, 16, 3))
    corners = unlensed_corner_sky(size, fov, theta_o, phi_o)
    # An off-centre interior star tests orientation as well as pointing.
    star = corners[1:3, 2:4].mean(axis=(0, 1))
    star /= np.linalg.norm(star)
    stars = np.array([star, -star])
    flux = np.array([1.0, 2.0])
    kw = dict(theta_o=theta_o, phi_o=phi_o, backend=backend, workers=1)
    unlensed = render_physical_sky(size, fov, sky, stars, flux, **kw)
    weak_zero = render_physical_sky(size, fov, sky, stars, flux, lens="weak-field", mass=0.0, **kw)
    for field in ("corner_sky", "centre_sky", "background_xyz", "star_intensity"):
        np.testing.assert_allclose(weak_zero[field], unlensed[field], rtol=1e-11, atol=1e-12)
    assert unlensed["integrated_star_flux"] > 0.9
    assert weak_zero["peak_star_pixel"] == unlensed["peak_star_pixel"]

    # A nonzero mass must deflect directions radially around the same
    # observer axis, while preserving the original camera orientation.
    mass, distance = 1.0, 400.0
    lensed = render_physical_sky(size, fov, sky, stars, flux, lens="weak-field", mass=mass, distance=distance, **kw)
    axis = -equatorial_unit_vectors(math.degrees(phi_o), 90.0 - math.degrees(theta_o))
    cos_theta = np.clip(corners @ axis, -1.0, 1.0)
    angle = np.arccos(cos_theta)
    radial = corners - cos_theta[..., None] * axis
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    beta = angle - (4.0 * mass / distance) / angle
    expected = np.cos(beta)[..., None] * axis + np.sin(beta)[..., None] * radial
    np.testing.assert_allclose(lensed["corner_sky"], expected, rtol=1e-11, atol=1e-12)


def test_weak_field_star_xyz_preserves_lens_magnification():
    sky = synthetic_marker_map(180.0, 0.0, width=32, height=16, peak=0.0, background=0.0)
    source = np.array([[-1.0, 0.0, 0.0]])
    flux = np.array([1.0])
    fov = 6.0 * math.sqrt(4.0 / 400.0)
    unlensed = render_physical_sky(
        17, fov, sky, source, flux, g_sky=1.0, lens="unlensed", backend="python"
    )
    lensed = render_physical_sky(
        17,
        fov,
        sky,
        source,
        flux,
        g_sky=1.0,
        lens="weak-field",
        mass=1.0,
        distance=400.0,
        backend="cpp",
        workers=2,
    )
    hit = lensed["star_intensity"] > 0.0
    assert np.any(hit)
    np.testing.assert_allclose(
        lensed["star_xyz"][..., 1][hit],
        JOHNSON_V0_LUX * lensed["star_intensity"][hit],
        rtol=1e-10,
        atol=1e-18,
    )
    assert 0.0 < float(np.max(unlensed["star_xyz"][..., 1])) < float(np.max(lensed["star_xyz"][..., 1]))
    recovered = float(np.sum(lensed["star_xyz"][..., 1] * lensed["observed_omega"]) / JOHNSON_V0_LUX)
    assert recovered == pytest.approx(lensed["integrated_star_flux"], rel=1e-10)


def test_multiworker_invalid_direction_raises():
    sky = synthetic_marker_map(40.0, -10.0, width=16, height=8)
    vectors = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(ValueError, match="finite nonzero"):
        sky.sample_xyz_vectors(vectors, backend="cpp", workers=2)
    with pytest.raises(ValueError, match="finite nonzero"):
        sky.sample_xyz_vectors(
            np.array([[1.0, 0.0, 0.0], [np.nan, 0.0, 0.0]]),
            backend="cpp",
            workers=2,
        )
    corners = unlensed_corner_sky(8, math.radians(20.0), math.radians(90.0), 0.0)
    omega = observed_omega_grid(8, math.radians(20.0))
    with pytest.raises(ValueError, match="finite nonzero"):
        project_stars_quads(
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
            np.array([1.0, 1.0]),
            corners,
            omega,
            backend="cpp",
            workers=2,
        )
