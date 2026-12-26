"""Python/C++ parity for sky lookup, Doppler/Planck shift, and star quads."""

from __future__ import annotations

import math

import numpy as np
import pytest

from simularity.sky.backend import native_available
from simularity.sky.frames import equatorial_unit_vectors
from simularity.sky.milkyway import synthetic_marker_map
from simularity.sky.project import (
    integrate_intensity,
    observed_omega_grid,
    project_stars_quads,
    unlensed_corner_sky,
    weak_field_corner_sky,
)
from simularity.sky.render import render_physical_sky
from simularity.sky.shift import scale_sky_xyz, shifted_blackbody_xyz, star_observed_xyz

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
