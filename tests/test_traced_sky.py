"""Actual finite-camera ray endpoints and masked star-quad projection."""
import math
import numpy as np
import pytest

from simularity.ks.camera import CartesianObserver
from simularity.ks.geometry import Geometry
from simularity.sky.frames import equatorial_unit_vectors
from simularity.sky.milkyway import SkyMap
from simularity.sky.project import project_stars_quads, quad_solid_angle_grid
from simularity.sky.render import render_traced_sky
from simularity.sky.shift import minkowski_doppler


def test_traced_flat_sky_preserves_direction_flux_and_units():
    observer = CartesianObserver(Geometry(0, 0), 30., 0., 0., "static")
    sky = SkyMap(np.ones((4, 8, 3)))
    result = render_traced_sky(observer, 5, .3, sky, [[-1., 0., 0.]], [1.2], backend="python")
    assert result["centre_valid"].all() and result["star_valid"].all()
    assert np.allclose(result["centre_sky"][2, 2], [-1., 0., 0.], atol=1e-13)
    assert result["centre_sky"][0, 2, 2] > 0  # same top as ks.render
    assert np.allclose(result["g_sky"], 1., atol=1e-13)
    assert np.allclose(result["background_xyz"], 1., atol=1e-13)
    assert np.allclose(result["source_omega"], result["observed_omega"], atol=1e-14)
    assert result["integrated_star_flux"] == pytest.approx(1.2, abs=1e-12)
    assert np.count_nonzero(result["star_intensity"]) == 1
    assert result["star_intensity"][2, 2] > 0


def test_traced_boost_uses_ray_doppler_and_aberration():
    observer = CartesianObserver(Geometry(0, 0), 30., 0., 0., "boost", [0., 0., .3])
    sky = SkyMap(np.ones((4, 8, 3)))
    result = render_traced_sky(observer, 5, .3, sky, [], [], backend="python")
    expected = minkowski_doppler([0., .3, 0.], result["centre_sky"])
    assert result["centre_valid"].all()
    assert np.allclose(result["g_sky"], expected, atol=1e-13)
    assert abs(result["centre_sky"][2, 2, 1]) == pytest.approx(.3, abs=1e-12)
    assert np.ptp(result["g_sky"]) > .05


def test_traced_kerr_shadow_masks_captured_and_mixed_star_cells():
    sky = SkyMap(np.ones((4, 8, 3)))
    observer = CartesianObserver(Geometry(1., 0.), 20., 0., 0., "static")
    result = render_traced_sky(observer, 5, .9, sky, [[-1., 0., 0.]], [1.], backend="python")
    assert not result["centre_valid"][2, 2]
    assert result["ray_class"][2, 2] == "captured"
    assert np.isnan(result["g_sky"][2, 2])
    assert np.all(result["radiance_xyz"][~result["centre_valid"]] == 0)
    assert np.all(result["star_xyz"][~result["star_valid"]] == 0)
    assert np.all(result["source_omega"][~result["star_valid"]] == 0)
    assert result["unresolved_star_omega"] > 0
    assert result["centre_valid"].sum() > result["star_valid"].sum()
    assert np.allclose(result["g_sky"][result["centre_valid"]], 1 / math.sqrt(.9), rtol=1e-12)


def test_masked_native_quad_parity_and_validation():
    pytest.importorskip("simularity.ks._native")
    corner = equatorial_unit_vectors(
        np.array([[0., 1., 2.], [0., 1., 2.]]),
        np.array([[0., 0., 0.], [1., 1., 1.]]),
    )
    corner[:, -1] = np.nan
    mask = np.array([[True, False]])
    stars = equatorial_unit_vectors([.5, 1.5], [.5, .5])
    for backend in ("python", "cpp"):
        omega = quad_solid_angle_grid(corner, backend=backend, valid_pixels=mask)
        flux = project_stars_quads(stars, [1., 2.], corner, omega, backend=backend, valid_pixels=mask)
        assert flux[0, 0] * omega[0, 0] == pytest.approx(1.)
        assert flux[0, 1] == 0 and omega[0, 1] == 0
        with pytest.raises(ValueError, match="valid_pixels"):
            quad_solid_angle_grid(corner, backend=backend, valid_pixels=[[2, 1]])


def test_traced_native_matches_reference_on_small_spinning_camera():
    pytest.importorskip("simularity.ks._native")
    observer = CartesianObserver(Geometry(1., .9), 20., 0., 0., "static")
    sky = SkyMap(np.ones((4, 8, 3)))
    kwargs = dict(observer=observer, size=5, fov=.9, sky_map=sky,
                  star_vectors=[[-1., 0., 0.]], star_flux=[1.], workers=2)
    python = render_traced_sky(**kwargs, backend="python")
    cpp = render_traced_sky(**kwargs, backend="cpp")
    assert np.array_equal(python["ray_class"], cpp["ray_class"])
    assert np.array_equal(python["star_valid"], cpp["star_valid"])
    np.testing.assert_allclose(python["g_sky"], cpp["g_sky"], equal_nan=True, rtol=1e-10)
    np.testing.assert_allclose(python["centre_sky"], cpp["centre_sky"], equal_nan=True, atol=1e-8)
    np.testing.assert_allclose(python["source_omega"], cpp["source_omega"], rtol=1e-7, atol=1e-11)
