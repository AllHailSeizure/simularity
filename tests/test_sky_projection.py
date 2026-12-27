"""Offline physical-sky map, shift, lensing, license, and manifest tests."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from simularity.manifest import validate_manifest
from simularity.sky.exr import read_exr_rgb, write_uncompressed_exr_rgb, write_zip_exr_rgb
from simularity.sky.frames import (
    ICRS_TO_GALACTIC,
    bl_sky_to_icrs,
    equatorial_unit_vectors,
    galactic_to_icrs_matrix,
    icrs_to_galactic,
    icrs_to_galactic_matrix,
)
from simularity.sky.license import (
    is_allowed_sky_map_license,
    require_allowed_sky_map_license,
)
from simularity.sky.manifest import (
    CONFIG_JSON_KEYS,
    physical_sky_manifest,
    validate_physical_sky_manifest,
)
from simularity.sky.milkyway import (
    MILKYWAY_HEIGHT,
    MILKYWAY_LICENSE,
    MILKYWAY_SHA256,
    MILKYWAY_URL,
    MILKYWAY_WIDTH,
    load_milkyway_map,
    milkyway_metadata,
    sky_map_from_array,
    synthetic_marker_map,
)
from simularity.sky.provenance import sha256_file
from simularity.sky.photometry import flux_from_magnitude
from simularity.sky.project import (
    einstein_radius,
    integrate_intensity,
    observed_omega_grid,
    pinhole_corner_directions,
    point_in_spherical_quad,
    point_source_magnification,
    project_stars_quads,
    quad_solid_angle_grid,
    spherical_quad_area,
    unlensed_corner_sky,
    project_weak_field_stars,
)
from simularity.sky.schema import StarCatalog, empty_stars
from simularity.sky.shift import (
    JOHNSON_V0_LUX,
    aberrate_direction,
    combined_sky_radiance_xyz,
    g_sky,
    g_sky_from_photon,
    g_sky_static_schwarzschild,
    liouville_intensity,
    minkowski_doppler,
    scale_sky_xyz,
    shifted_blackbody_xyz,
    star_observed_xyz,
)


def test_icrs_galactic_rotation_is_orthonormal_and_round_trips():
    rotation = icrs_to_galactic_matrix()
    np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-15)
    np.testing.assert_allclose(rotation, ICRS_TO_GALACTIC)
    np.testing.assert_allclose(galactic_to_icrs_matrix(), rotation.T)
    galactic_centre = icrs_to_galactic(equatorial_unit_vectors([266.4051], [-28.936175])[0])
    lon = math.degrees(math.atan2(galactic_centre[1], galactic_centre[0])) % 360.0
    lat = math.degrees(math.asin(float(np.clip(galactic_centre[2], -1.0, 1.0))))
    assert lon == pytest.approx(0.0, abs=0.05) or lon == pytest.approx(360.0, abs=0.05)
    assert lat == pytest.approx(0.0, abs=0.05)


def test_license_accepts_public_domain_and_cc_by_and_rejects_nc():
    assert is_allowed_sky_map_license(MILKYWAY_LICENSE)
    assert is_allowed_sky_map_license("CC BY 4.0")
    assert is_allowed_sky_map_license("CC-BY-4.0")
    assert not is_allowed_sky_map_license("CC BY-NC 4.0")
    assert not is_allowed_sky_map_license("CC BY-NC-SA 3.0")
    with pytest.raises(ValueError, match="NonCommercial"):
        require_allowed_sky_map_license("CC BY-NC 4.0")
    meta = milkyway_metadata()
    assert meta["url"] == MILKYWAY_URL
    assert meta["sha256"] == MILKYWAY_SHA256
    assert meta["license"] == MILKYWAY_LICENSE
    assert "NASA" in meta["credit"]
    assert meta["frame"] == "ICRS"
    assert np.allclose(meta["icrs_to_galactic"], ICRS_TO_GALACTIC)
    assert meta["radiometry"]["xyz_units"] == "cd m^-2"
    with pytest.raises(ValueError, match="NonCommercial"):
        sky_map_from_array(np.ones((4, 8, 3)), provenance={"license": "CC BY-NC 4.0"})


def test_synthetic_map_and_tiny_exr_round_trip(tmp_path):
    sky = synthetic_marker_map(40.0, -10.0, width=32, height=16)
    sample = sky.sample_xyz(40.0, -10.0)
    offset = sky.sample_xyz(200.0, 40.0)
    assert sample[1] > offset[1]
    rgb = np.linspace(0.0, 1.0, 6 * 4 * 3, dtype=np.float32).reshape(4, 6, 3)
    path = write_uncompressed_exr_rgb(tmp_path / "tiny.exr", rgb)
    loaded = read_exr_rgb(path)
    np.testing.assert_allclose(loaded, rgb, atol=1e-3)
    mapped = load_milkyway_map(path=path)
    assert mapped.pixels.shape == (4, 6, 3)
    digest = sha256_file(path)
    assert mapped.provenance["sha256"] == digest
    assert mapped.provenance["sha256"] != MILKYWAY_SHA256
    assert mapped.provenance["width"] == 6
    assert mapped.provenance["height"] == 4
    assert mapped.provenance["width"] != MILKYWAY_WIDTH
    assert mapped.provenance["height"] != MILKYWAY_HEIGHT
    assert mapped.provenance.get("map") == "local_exr"
    assert mapped.provenance.get("star_subtracted") is False
    assert mapped.provenance.get("license") != MILKYWAY_LICENSE
    assert "NASA" not in str(mapped.provenance.get("license", ""))
    labeled = load_milkyway_map(
        path=path, provenance={"license": "CC BY 4.0", "credit": "local fixture"}
    )
    assert labeled.provenance["license"] == "CC BY 4.0"
    assert labeled.provenance["credit"] == "local fixture"
    assert labeled.provenance["sha256"] == digest
    assert labeled.provenance["width"] == 6
    assert labeled.provenance["height"] == 4
    zip_rgb = np.linspace(0.0, 1.0, 20 * 8 * 3, dtype=np.float32).reshape(20, 8, 3)
    zip_path = write_zip_exr_rgb(tmp_path / "tiny_zip.exr", zip_rgb)
    np.testing.assert_allclose(read_exr_rgb(zip_path), zip_rgb, atol=1e-3)
    raw_rgb = np.random.default_rng(0).random((20, 8, 3), dtype=np.float32)
    raw_path = write_zip_exr_rgb(tmp_path / "tiny_zip_raw.exr", raw_rgb)
    np.testing.assert_allclose(read_exr_rgb(raw_path), raw_rgb, atol=1e-3)
    with pytest.raises(FileNotFoundError):
        load_milkyway_map(tmp_path, fetch=False)


def test_flat_spacetime_orientation_and_total_flux_conservation():
    size = 24
    fov = math.radians(40.0)
    theta_o = math.radians(90.0)
    phi_o = 0.0
    corners = unlensed_corner_sky(size, fov, theta_o, phi_o)
    omega = quad_solid_angle_grid(pinhole_corner_directions(size, fov))
    # Optical axis looks toward -e_r, which at θ_o=90°, φ_o=0 is the -x ICRS axis: RA=180°.
    axis = bl_sky_to_icrs(theta_o, phi_o + math.pi)
    stars = empty_stars(1)
    ra, dec = np.rad2deg(math.atan2(axis[1], axis[0])) % 360.0, math.degrees(
        math.asin(float(np.clip(axis[2], -1.0, 1.0)))
    )
    stars["ra_deg"] = [ra]
    stars["dec_deg"] = [dec]
    stars["flux"] = [flux_from_magnitude(0.0)]
    catalog = StarCatalog(stars)
    intensity = project_stars_quads(
        equatorial_unit_vectors(catalog.ra_deg, catalog.dec_deg),
        catalog.flux,
        corners,
        omega,
    )
    recovered = integrate_intensity(intensity, omega)
    assert recovered == pytest.approx(float(catalog.flux[0]), rel=1e-6)
    peak = np.unravel_index(np.argmax(intensity), intensity.shape)
    assert peak[0] == pytest.approx(size // 2, abs=1)
    assert peak[1] == pytest.approx(size // 2, abs=1)

    marker = synthetic_marker_map(ra, dec, width=64, height=32, peak=2.0)
    centre = marker.sample_xyz(ra, dec)
    assert centre[1] > 1.0


def test_star_between_ray_centres_is_not_dropped():
    size = 8
    fov = math.radians(20.0)
    corners = unlensed_corner_sky(size, fov, math.radians(90.0), 0.0)
    omega = quad_solid_angle_grid(pinhole_corner_directions(size, fov))
    # Place the star on a pixel corner so a centre-only nearest-ray splat can miss it.
    corner = corners[size // 2, size // 2]
    intensity = project_stars_quads(corner[None, :], np.array([1.0]), corners, omega)
    assert integrate_intensity(intensity, omega) == pytest.approx(1.0, rel=1e-6)
    assert np.count_nonzero(intensity) >= 1

    quad = np.stack((corners[3, 3], corners[3, 4], corners[4, 4], corners[4, 3]))
    interior = quad.mean(axis=0)
    interior /= np.linalg.norm(interior)
    assert point_in_spherical_quad(interior, quad)
    assert not point_in_spherical_quad(-interior, quad)
    antipode = project_stars_quads((-interior)[None, :], np.array([1.0]), corners, omega)
    assert integrate_intensity(antipode, omega) == pytest.approx(0.0, abs=1e-12)

    rng = np.random.default_rng(1)
    many = rng.normal(size=(256, 3))
    many /= np.linalg.norm(many, axis=1, keepdims=True)
    fluxes = np.ones(len(many))
    projected = project_stars_quads(many, fluxes, corners, omega)
    visible = np.array(
        [any(point_in_spherical_quad(star, np.stack((
            corners[j, i], corners[j, i + 1], corners[j + 1, i + 1], corners[j + 1, i]
        ))) for j in range(size) for i in range(size)) for star in many]
    )
    assert integrate_intensity(projected, omega) == pytest.approx(float(np.count_nonzero(visible)), rel=1e-6)


def _unit(vector):
    vector = np.asarray(vector, dtype=float)
    return vector / np.linalg.norm(vector)


def test_fold_images_in_adjacent_oppositely_wound_quads_keep_full_flux():
    # Two adjacent pixels whose source quads fold onto the same region.
    a = _unit([1.0, -0.02, -0.02])
    b = _unit([1.0, 0.02, -0.02])
    c = _unit([1.0, 0.02, 0.02])
    d = _unit([1.0, -0.02, 0.02])
    corners = np.array([[a, b, a], [d, c, d]])
    quad0 = np.stack((corners[0, 0], corners[0, 1], corners[1, 1], corners[1, 0]))
    quad1 = np.stack((corners[0, 1], corners[0, 2], corners[1, 2], corners[1, 1]))
    star = _unit(quad0.mean(axis=0))
    omega_src = np.array([[spherical_quad_area(quad0), spherical_quad_area(quad1)]])
    # Unit Jacobians: observed solid angle equals source solid angle.
    intensity = project_stars_quads(star[None, :], np.array([1.0]), corners, omega_src)
    assert integrate_intensity(intensity, omega_src) == pytest.approx(2.0, rel=1e-6)
    np.testing.assert_allclose(intensity * omega_src, 1.0, rtol=1e-6)


def test_schwarzschild_einstein_ring_and_point_source_magnification():
    mass = 1.0
    distance = 400.0
    theta_e = einstein_radius(mass, distance)
    assert theta_e == pytest.approx(math.sqrt(4.0 * mass / distance))
    size = 65
    fov = 6.0 * theta_e
    omega = quad_solid_angle_grid(pinhole_corner_directions(size, fov))
    source = np.array([[1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="aligned Einstein-ring"):
        project_weak_field_stars(source, np.array([1.0]), omega, fov, mass, distance)
    with pytest.raises(ValueError, match="aligned Einstein-ring"):
        point_source_magnification(0.)

    for u in (0.4, 1.0, 2.0):
        beta = u * theta_e
        source_u = np.array([[math.cos(beta), math.sin(beta), 0.0]])
        image = project_weak_field_stars(source_u, np.array([1.0]), omega, fov, mass, distance)
        recovered = integrate_intensity(image, omega)
        # Planar small-angle magnification has corrections O(theta_E^2) to
        # the exact angular-map solid-angle Jacobian used by the renderer.
        assert recovered == pytest.approx(point_source_magnification(u), rel=0.01)


def test_static_and_boosted_g_sky_and_aberration():
    r_obs = 10.0
    mass = 1.0
    expected = 1.0 / math.sqrt(1.0 - 2.0 * mass / r_obs)
    assert g_sky_static_schwarzschild(r_obs, mass) == pytest.approx(expected)
    # Launch-normalized photon: E_obs = 1, E_inf = sqrt(1-2M/r).
    e_inf = math.sqrt(1.0 - 2.0 * mass / r_obs)
    p_cov = np.array([-e_inf, 0.0, 0.0, 0.0])
    u_static = np.array([1.0 / e_inf, 0.0, 0.0, 0.0])
    assert g_sky_from_photon(p_cov, u_static) == pytest.approx(expected)
    assert g_sky(1.0, e_inf) == pytest.approx(expected)

    beta = np.array([0.3, 0.0, 0.0])
    toward = np.array([1.0, 0.0, 0.0])
    away = np.array([-1.0, 0.0, 0.0])
    assert minkowski_doppler(beta, toward) > 1.0
    assert minkowski_doppler(beta, away) < 1.0
    gamma = 1.0 / math.sqrt(1.0 - 0.09)
    assert minkowski_doppler(beta, toward) == pytest.approx(gamma * 1.3)
    aberrated = aberrate_direction(beta, np.array([0.0, 1.0, 0.0]))
    # Aberration drags the apparent source toward the velocity.
    assert aberrated[0] > 0.0
    assert np.linalg.norm(aberrated) == pytest.approx(1.0)
    direction = np.array([0.6, 0.8, 0.0])
    unit = direction / np.linalg.norm(direction)
    beta_hat = beta / np.linalg.norm(beta)
    cosine = float(unit @ beta_hat)
    n_par = cosine * beta_hat
    n_perp = unit - n_par
    denom = 1.0 + float(unit @ beta)
    expected = (n_par + beta) / denom + n_perp / (gamma * denom)
    expected /= np.linalg.norm(expected)
    np.testing.assert_allclose(aberrate_direction(beta, direction), expected, atol=1e-12)


def test_liouville_scaling_and_combined_xyz_radiance():
    frequency = 5.45e14
    temperature = 5772.0
    g = 1.2
    shifted = liouville_intensity(frequency, g, temperature)
    unshifted = liouville_intensity(frequency, 1.0, temperature)
    assert shifted != pytest.approx(unshifted)
    xyz = star_observed_xyz(temperature, g, flux=1.0, delta_omega_sr=1e-4)
    assert xyz[1] > 0.0
    unshifted = star_observed_xyz(3000.0, 1.0, flux=1.0, delta_omega_sr=1e-4)
    shifted_star = star_observed_xyz(3000.0, 2.0, flux=1.0, delta_omega_sr=1e-4)
    assert unshifted[1] == pytest.approx(JOHNSON_V0_LUX / 1e-4)
    spectral_ratio = shifted_blackbody_xyz(3000.0, 2.0)[1] / shifted_blackbody_xyz(3000.0, 1.0)[1]
    assert shifted_star[1] / unshifted[1] == pytest.approx(spectral_ratio, rel=1e-9)
    assert shifted_star[1] / unshifted[1] == pytest.approx(72.5, rel=0.02)
    assert shifted_star[1] / unshifted[1] != pytest.approx(16.0, rel=0.05)
    background = shifted_blackbody_xyz(3000.0, 1.0)
    identity = scale_sky_xyz(background, 1.0)
    np.testing.assert_allclose(identity, background, rtol=0.0, atol=0.0)
    scaled = scale_sky_xyz(background, 2.0)
    assert scaled[1] / background[1] == pytest.approx(spectral_ratio, rel=0.02)
    assert scaled[1] / background[1] == pytest.approx(72.5, rel=0.02)
    assert scaled[1] / background[1] != pytest.approx(16.0, rel=0.05)
    np.testing.assert_allclose(scaled / scaled.sum(), shifted_star / shifted_star.sum(), rtol=0.02)
    explicit = scale_sky_xyz(background, 2.0, background_teff_k=3000.0)
    np.testing.assert_allclose(explicit, shifted_star * (background[1] / unshifted[1]), rtol=1e-6)
    combined = combined_sky_radiance_xyz(background, xyz, g)
    np.testing.assert_allclose(combined, scale_sky_xyz(background, g) + xyz)

    image = np.stack([background, 0.5 * background], axis=0)
    image = np.broadcast_to(image[:, None, :], (2, 3, 3)).copy()
    image[1, 2] *= 0.25
    fortran = np.asfortranarray(image)
    transposed = np.transpose(image, (1, 0, 2))
    assert not fortran.flags["C_CONTIGUOUS"]
    assert not transposed.flags["C_CONTIGUOUS"]
    for layout in (fortran, transposed):
        identity_layout = scale_sky_xyz(layout, 1.0)
        np.testing.assert_allclose(identity_layout, layout, rtol=0.0, atol=0.0)
        shifted_layout = scale_sky_xyz(layout, 2.0)
        np.testing.assert_allclose(
            shifted_layout, scale_sky_xyz(np.ascontiguousarray(layout), 2.0)
        )


def test_physical_sky_manifest_contract():
    catalog = {"catalog": "hipparcos", "license": "CC-BY-NC-3.0 IGO"}
    sky_map = milkyway_metadata()
    manifest = physical_sky_manifest(sky_catalog=catalog, sky_map=sky_map)
    validate_physical_sky_manifest(manifest)
    assert manifest["schema_version"] == 1
    assert manifest["capabilities"] == ["geodesic", "physical_sky"]
    assert manifest["fields"]["g_sky"] == {"units": "dimensionless", "color_space": None}
    assert manifest["fields"]["sky_radiance_xyz"] == {
        "units": "cd m^-2",
        "color_space": "CIE_1931_XYZ",
    }
    assert manifest["physical_scale"]["sky_catalog"]["catalog"] == "hipparcos"
    assert manifest["physical_scale"]["sky_map"]["license"] == MILKYWAY_LICENSE
    encoded = json.loads(json.dumps(manifest))
    assert CONFIG_JSON_KEYS.isdisjoint(encoded)
    with pytest.raises(ValueError, match="config_json"):
        physical_sky_manifest(extra_fields={"spin": {"units": "M", "color_space": None}})

    catalog_only = physical_sky_manifest(sky_catalog=catalog)
    map_only = physical_sky_manifest(sky_map=sky_map)
    neither = physical_sky_manifest()
    both = physical_sky_manifest(sky_catalog=catalog, sky_map=sky_map)
    for item in (catalog_only, map_only, neither, both):
        validate_physical_sky_manifest(item)
        validate_manifest(item)
    assert catalog_only["physical_scale"] == {"sky_catalog": catalog}
    assert map_only["physical_scale"] == {"sky_map": sky_map}
    assert "physical_scale" not in neither
    assert both["physical_scale"]["sky_catalog"] == catalog
    assert both["physical_scale"]["sky_map"] == sky_map
