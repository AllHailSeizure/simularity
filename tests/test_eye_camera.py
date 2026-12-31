"""Finite-observer human-eye radiometry, ND visor, glare and archives."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from simularity.instruments.eye import (
    apply_ocular_psf,
    blackbody_bolometric_radiance,
    blackbody_photopic_luminance,
    blackbody_scotopic_luminance,
    liouville_blackbody_wavelength_radiance,
    nd_transmission,
    observe_archive,
    observe_sky,
    observe_thin_disc,
    observed_blackbody_bolometric_radiance,
    observed_blackbody_photopic_luminance,
    observed_blackbody_specific_intensity,
    ocular_psf_kernel,
    photopic_adaptation_fraction,
    planck_spectral_radiance,
    planck_spectral_radiance_frequency,
    resolve_nd,
    retinal_saturation_luminance,
)
from simularity.instruments.eye.cie import (
    observed_temperature,
    photopic_luminous_efficiency,
    scotopic_luminous_efficiency,
)
from simularity.manifest import ManifestError, load_archive, write_archive


def _config(**overrides):
    payload = {
        "schema_version": 1,
        "spin": 0.0,
        "charge": 0.0,
        "r": 40.0,
        "theta": 90.0,
        "phi": 0.0,
        "observer": "zamo",
        "beta": None,
        "size": 4,
        "fov": 60.0,
        "yaw": 0.0,
        "disc": True,
        "disc_r_out": 20.0,
        "backend": "python",
        "rtol": 1e-8,
        "atol": 1e-10,
        "workers": 1,
        "provenance": {"package": "simularity", "version": "0.3.0", "commit": "abc"},
    }
    payload.update(overrides)
    return payload


def _disc_arrays(size=4, *, g=1.0, radius=10.0, camera_radius=40.0):
    shape = (size, size)
    return {
        "hit": np.ones(shape, dtype=bool),
        "r": np.full(shape, radius),
        "phi": np.zeros(shape),
        "g": np.full(shape, g),
        "mu_em": np.full(shape, 0.8),
        "order": np.zeros(shape, dtype=int),
        "x": np.zeros(shape),
        "y": np.zeros(shape),
        "delta_omega": np.full(shape, 1.0e-3),
        "fov": np.full(shape, math.radians(60.0)),
        "g_inf": np.full(shape, g),
        "camera_radius": np.full(shape, camera_radius),
    }


def test_photopic_and_scotopic_efficiency_peaks():
    assert float(photopic_luminous_efficiency(555.0)) == pytest.approx(1.0, abs=2e-3)
    assert float(scotopic_luminous_efficiency(507.0)) == pytest.approx(1.0, abs=2e-2)
    assert float(scotopic_luminous_efficiency(507.0)) > float(scotopic_luminous_efficiency(555.0))


def test_cie_luminance_anchors_for_blackbody_emitters():
    saturation = retinal_saturation_luminance()
    anchors = {
        600.0: blackbody_photopic_luminance(600.0),
        1000.0: blackbody_photopic_luminance(1000.0),
        1800.0: blackbody_photopic_luminance(1800.0),
        1.0e5: blackbody_photopic_luminance(1.0e5),
        1.0e6: blackbody_photopic_luminance(1.0e6),
        1.0e7: blackbody_photopic_luminance(1.0e7),
    }
    # 600 K sits near the rod / scotopic detection threshold.
    assert 1.0e-8 < anchors[600.0] < 1.0e-5
    assert blackbody_scotopic_luminance(600.0) < 1.0e-6
    assert float(photopic_adaptation_fraction(anchors[600.0])) == pytest.approx(0.0)
    # 1000 K is mesopic.
    assert 0.1 < anchors[1000.0] < 10.0
    mesopic_weight = float(photopic_adaptation_fraction(anchors[1000.0]))
    assert 0.0 < mesopic_weight < 1.0
    # 1800 K is the bare-eye retinal saturation threshold.
    assert anchors[1800.0] == pytest.approx(saturation, rel=1e-12)
    assert anchors[1800.0] > 1.0e4
    # 10^5–10^7 K lie far above bare-eye saturation.
    for temperature in (1.0e5, 1.0e6, 1.0e7):
        assert anchors[temperature] > 1.0e10
        assert anchors[temperature] > saturation


def test_nd_presets_and_transmission():
    assert resolve_nd(0) == 0.0
    assert resolve_nd("bare_eye") == 0.0
    assert resolve_nd("sunglasses") == 1.0
    assert resolve_nd("solar_visor") == 5.0
    assert resolve_nd("welding_visor") == 8.0
    assert resolve_nd(2.5) == 2.5
    assert nd_transmission(0) == pytest.approx(1.0)
    assert nd_transmission(1) == pytest.approx(0.1)
    assert nd_transmission(8) == pytest.approx(1.0e-8)
    with pytest.raises(ValueError, match="ND"):
        resolve_nd(8.5)
    with pytest.raises(ValueError, match="preset"):
        resolve_nd("eclipse")


def test_bare_eye_clips_hot_blackbodies_while_solar_visor_recovers_structure():
    temperatures = (1.0e5, 1.0e6, 1.0e7)
    g = np.ones((1, 3))
    T_eff = np.array([[1.0e5, 1.0e6, 1.0e7]])
    bare = observe_thin_disc(g, T_eff=T_eff, nd=0)
    assert np.all(bare.saturated)
    assert np.allclose(bare.rgb, 1.0)
    # Physical radiance is never auto-rescaled.
    for index, temperature in enumerate(temperatures):
        assert bare.luminance_photopic[0, index] == pytest.approx(
            blackbody_photopic_luminance(temperature), rel=1e-12
        )

    visor = observe_thin_disc(g, T_eff=T_eff, nd="welding_visor")
    recovered = visor.luminance_photopic[0]
    assert recovered[0] == pytest.approx(bare.luminance_photopic[0, 0] * 1.0e-8)
    # ND 8 restores radiometric contrast that bare-eye clipping erased.
    assert recovered[2] / recovered[0] == pytest.approx(
        blackbody_photopic_luminance(1.0e7) / blackbody_photopic_luminance(1.0e5),
        rel=1e-12,
    )
    assert recovered[2] > recovered[1] > recovered[0]
    # ND 7–8 bring 10^5 K below saturation; ND 8 brings 10^6 K below.
    nd7 = observe_thin_disc(g, T_eff=T_eff, nd=7)
    nd8 = observe_thin_disc(g, T_eff=T_eff, nd=8)
    assert not bool(nd7.saturated[0, 0])
    assert not bool(nd8.saturated[0, 1])
    nd5 = observe_thin_disc(np.ones((1, 1)), T_eff=np.array([[1.0e5]]), nd=5)
    assert nd5.luminance_photopic[0, 0] == pytest.approx(
        blackbody_photopic_luminance(1.0e5) * 1.0e-5
    )


def test_retinal_saturation_at_1800k_clips_to_white_without_wrapping():
    observation = observe_thin_disc(
        np.array([[1.0, 1.0]]),
        T_eff=np.array([[1000.0, 1800.0]]),
        nd=0,
    )
    assert not bool(observation.saturated[0, 0])
    assert bool(observation.saturated[0, 1])
    assert observation.rgb[0, 1] == pytest.approx([1.0, 1.0, 1.0])
    assert np.all(observation.rgb >= 0.0)
    assert np.all(observation.rgb <= 1.0)
    cooler = observe_thin_disc(np.array([[1.0]]), T_eff=np.array([[1800.0]]), nd=1)
    assert not bool(cooler.saturated[0, 0])
    assert cooler.luminance_photopic[0, 0] == pytest.approx(
        retinal_saturation_luminance() * 0.1
    )


def test_distance_invariance_of_resolved_surface_luminance():
    g = np.full((3, 3), 0.85)
    T_eff = np.full((3, 3), 4500.0)
    near = observe_thin_disc(g, T_eff=T_eff, camera_radius=10.0, nd=0)
    far = observe_thin_disc(g, T_eff=T_eff, camera_radius=1.0e4, nd=0)
    assert near.luminance_photopic == pytest.approx(far.luminance_photopic)
    assert near.xyz == pytest.approx(far.xyz)
    assert near.bolometric_radiance == pytest.approx(far.bolometric_radiance)
    expected = observed_blackbody_photopic_luminance(0.85, 4500.0)
    assert near.luminance_photopic == pytest.approx(expected)


def test_liouville_g4_bolometric_and_g3_spectral_scaling():
    g = 0.7
    temperature = 8000.0
    emit_bolo = blackbody_bolometric_radiance(temperature)
    obs_bolo = observed_blackbody_bolometric_radiance(g, temperature)
    assert obs_bolo == pytest.approx((g ** 4) * emit_bolo, rel=1e-12)

    frequency = np.array([3.0e14, 5.0e14, 7.0e14])
    observed = observed_blackbody_specific_intensity(frequency, g, temperature)
    shifted = (g ** 3) * planck_spectral_radiance_frequency(frequency / g, temperature)
    assert observed == pytest.approx(shifted, rel=1e-12)
    # Blackbody Liouville transport equals a Planck spectrum at T_obs = g T_eff.
    assert observed == pytest.approx(
        planck_spectral_radiance_frequency(frequency, g * temperature),
        rel=1e-10,
    )

    wavelength = np.linspace(380.0, 780.0, 81)
    liouville_lambda = liouville_blackbody_wavelength_radiance(wavelength, g, temperature)
    planck_lambda = planck_spectral_radiance(wavelength, observed_temperature(g, temperature))
    assert liouville_lambda == pytest.approx(planck_lambda, rel=1e-10)

    luminance = observed_blackbody_photopic_luminance(g, temperature)
    assert luminance == pytest.approx(blackbody_photopic_luminance(g * temperature), rel=1e-12)
    # Visible luminance is not a raw g^4 scale of the emitted photopic luminance.
    naive = (g ** 4) * blackbody_photopic_luminance(temperature)
    assert luminance != pytest.approx(naive, rel=1e-3)


def test_ocular_psf_is_non_negative_and_energy_conserving():
    kernel = ocular_psf_kernel((17, 17), math.radians(20.0))
    assert np.all(kernel >= 0.0)
    assert float(np.sum(kernel)) == pytest.approx(1.0, abs=1e-12)
    # Far wings fall approximately as 1/θ^2.
    centre = 8
    near = kernel[centre, centre + 3]
    far = kernel[centre, centre + 6]
    assert far < near
    assert near / far == pytest.approx((6.0 / 3.0) ** 2, rel=0.35)

    impulse = np.zeros((17, 17), dtype=float)
    impulse[8, 8] = 4.0
    glared = apply_ocular_psf(impulse, math.radians(20.0), enabled=True)
    assert np.all(glared >= 0.0)
    assert float(np.sum(glared)) == pytest.approx(4.0, rel=1e-6)
    disabled = apply_ocular_psf(impulse, math.radians(20.0), enabled=False)
    assert disabled == pytest.approx(impulse)

    field = np.ones((9, 9, 3), dtype=float)
    convolved = apply_ocular_psf(field, math.radians(30.0), enabled=True)
    assert convolved.shape == field.shape
    assert np.all(convolved >= 0.0)


def test_observe_thin_disc_and_sky_apply_nd_without_auto_exposure():
    g = np.full((2, 2), 1.0)
    T_eff = np.full((2, 2), 1200.0)
    bare = observe_thin_disc(g, T_eff=T_eff, nd=0, exposure=1.0)
    sunglasses = observe_thin_disc(g, T_eff=T_eff, nd="sunglasses", exposure=1.0)
    assert sunglasses.luminance_photopic == pytest.approx(bare.luminance_photopic * 0.1)
    brighter = observe_thin_disc(g, T_eff=T_eff, nd=0, exposure=2.0)
    assert brighter.exposure == 2.0
    assert brighter.luminance_photopic == pytest.approx(bare.luminance_photopic)

    sky = np.zeros((2, 2, 3), dtype=float)
    sky[..., 0] = 10.0
    sky[..., 1] = 20.0
    sky[..., 2] = 5.0
    observed = observe_sky(sky, nd=2)
    assert observed.xyz == pytest.approx(sky * 0.01)
    assert observed.luminance_photopic == pytest.approx(0.2)


def test_live_mass_accretion_sets_physical_teff_without_display_rescale():
    radius = np.full((2, 2), 10.0)
    g = np.full((2, 2), 1.0)
    observation = observe_thin_disc(
        g,
        radius=radius,
        spin=0.0,
        M_solar=10.0,
        mdot_eddington=0.1,
        nd=0,
    )
    assert np.all(observation.luminance_photopic > 0.0)
    from simularity.instruments.eye.camera import effective_temperature_k

    temperature = effective_temperature_k(
        radius, spin=0.0, M_solar=10.0, mdot_eddington=0.1
    )
    expected = blackbody_photopic_luminance(temperature)
    assert observation.luminance_photopic == pytest.approx(expected, rel=1e-12)


def test_archive_loader_consumes_thin_disc_and_physical_sky(tmp_path):
    disc_path = tmp_path / "disc.npz"
    arrays = _disc_arrays()
    manifest = write_archive(
        disc_path, arrays, _config(), capabilities=["thin_disc"]
    )
    loaded = load_archive(disc_path)
    config_before = json.dumps(loaded.config, sort_keys=True)
    manifest_before = json.dumps(loaded.manifest, sort_keys=True)
    T_eff = np.full((4, 4), 1500.0)
    observation = observe_archive(loaded, T_eff=T_eff, nd="sunglasses")
    assert observation.luminance_photopic == pytest.approx(
        blackbody_photopic_luminance(1500.0) * 0.1
    )
    assert observation.metadata["bolometric_available"] is True
    assert np.all(np.isfinite(observation.bolometric_radiance))
    reloaded = load_archive(disc_path)
    assert json.dumps(reloaded.config, sort_keys=True) == config_before
    assert json.dumps(reloaded.manifest, sort_keys=True) == manifest_before
    assert "nd" not in reloaded.config
    assert "nd" not in reloaded.manifest
    assert "exposure" not in reloaded.manifest
    assert manifest["capabilities"] == ["thin_disc"]

    live = observe_archive(loaded, M_solar=10.0, mdot_eddington=0.1, nd=0)
    assert np.all(live.luminance_photopic >= 0.0)

    sky_path = tmp_path / "sky.npz"
    sky = np.ones((4, 4, 3), dtype=float)
    sky[..., 1] = 12.0
    write_archive(
        sky_path,
        {"g_sky": np.ones((4, 4)), "sky_radiance_xyz": sky},
        _config(disc=False),
        capabilities=["physical_sky"],
        physical_scale={"sky_catalog": {"name": "fixture"}, "sky_map": {"name": "uniform"}},
    )
    sky_loaded = load_archive(sky_path)
    sky_obs = observe_archive(sky_loaded, nd=0)
    assert sky_obs.luminance_photopic == pytest.approx(12.0)
    assert np.all(np.isnan(sky_obs.bolometric_radiance))
    assert sky_obs.metadata["bolometric_available"] is False
    sky_nd = observe_archive(sky_loaded, nd=5, glare=True)
    assert sky_nd.transmission == pytest.approx(1.0e-5)
    assert np.all(sky_nd.xyz >= 0.0)
    assert np.all(np.isnan(sky_nd.bolometric_radiance))


def test_archive_fov_is_always_interpreted_as_degrees(tmp_path):
    sky_path = tmp_path / "sky.npz"
    sky = np.zeros((9, 9, 3), dtype=float)
    sky[4, 4, 1] = 8.0
    write_archive(
        sky_path,
        {"g_sky": np.ones((9, 9)), "sky_radiance_xyz": sky},
        _config(disc=False, fov=1.0, size=9),
        capabilities=["physical_sky"],
        physical_scale={"sky_catalog": {"name": "fixture"}, "sky_map": {"name": "impulse"}},
    )
    loaded = load_archive(sky_path)
    from_archive = observe_archive(loaded, nd=0, glare=True)
    explicit = observe_sky(sky, nd=0, glare=True, fov=math.radians(1.0))
    assert from_archive.xyz == pytest.approx(explicit.xyz)
    wrong_radians = observe_sky(sky, nd=0, glare=True, fov=1.0)
    assert not np.allclose(from_archive.xyz, wrong_radians.xyz)


def test_batched_blackbody_integration_matches_small_images():
    from simularity.instruments.eye.cie import blackbody_xyz_and_scotopic

    temperature = np.linspace(800.0, 4000.0, 32 * 32).reshape(32, 32)
    xyz, scotopic = blackbody_xyz_and_scotopic(temperature)
    assert xyz.shape == temperature.shape + (3,)
    assert scotopic.shape == temperature.shape
    expected_y = np.array(
        [blackbody_photopic_luminance(float(temp)) for temp in temperature.reshape(-1)]
    ).reshape(temperature.shape)
    expected_s = np.array(
        [blackbody_scotopic_luminance(float(temp)) for temp in temperature.reshape(-1)]
    ).reshape(temperature.shape)
    assert xyz[..., 1] == pytest.approx(expected_y)
    assert scotopic == pytest.approx(expected_s)


def test_eye_camera_does_not_use_distant_observer_flux_bridge():
    import simularity.instruments.eye.camera as camera

    assert "simularity.xmm" not in camera.__dict__
    assert not hasattr(camera, "PhysicalBridge")
    source = open(camera.__file__, encoding="utf-8").read()
    assert "simularity.xmm" not in source
    assert "luminosity_distance" not in source


@pytest.mark.parametrize("glare", [False, True])
def test_combined_eye_archive_occludes_sky_before_glare(tmp_path, glare):
    arrays = _disc_arrays()
    arrays["hit"][:, 2:] = False
    # A dark hit still blocks the background, even if no emission is resolved.
    arrays["surface_radiance_xyz"] = np.full((4, 4, 3), [4., 3., 2.])
    arrays["surface_radiance_xyz"][:, 1] = 0.
    arrays["g"][:, 1] = 0.
    arrays["g_sky"] = np.ones((4, 4))
    sky = np.full((4, 4, 3), [8., 12., 5.])
    arrays["sky_radiance_xyz"] = sky
    path = tmp_path / "combined.npz"
    write_archive(
        path, arrays, _config(), capabilities=["thin_disc", "physical_sky"],
        physical_scale={"sky_catalog": {"name": "fixture"}, "sky_map": {"name": "uniform"}},
    )
    loaded = load_archive(path)
    controls = {"nd": 1, "exposure": 2., "glare": glare}
    actual = observe_archive(loaded, **controls)
    composite = sky.copy()
    composite[:, 0] = [4., 3., 2.]
    composite[:, 1] = 0.
    expected = observe_sky(composite, fov=math.radians(60.), **controls)
    assert actual.xyz == pytest.approx(expected.xyz)
    assert actual.luminance_photopic == pytest.approx(expected.luminance_photopic)
    assert actual.luminance_scotopic == pytest.approx(expected.luminance_scotopic)
    assert actual.rgb == pytest.approx(expected.rgb)
    assert np.all(np.isnan(actual.bolometric_radiance))
    assert np.array_equal(loaded.arrays["sky_radiance_xyz"], sky)


def test_loaded_combined_eye_archive_requires_geometric_mask(tmp_path):
    arrays = _disc_arrays()
    arrays["surface_radiance_xyz"] = np.zeros((4, 4, 3))
    arrays["sky_radiance_xyz"] = np.ones((4, 4, 3))
    arrays["g_sky"] = np.ones((4, 4))
    path = tmp_path / "combined.npz"
    write_archive(
        path, arrays, _config(), capabilities=["thin_disc", "physical_sky"],
        physical_scale={"sky_catalog": {"name": "fixture"}, "sky_map": {"name": "uniform"}},
    )
    loaded = load_archive(path)
    # A directly supplied LoadedArchive must not silently become sky-only.
    del loaded.arrays["hit"]
    with pytest.raises(ManifestError, match="hit"):
        observe_archive(loaded)
    loaded.arrays["hit"] = np.ones((1, 4), dtype=bool)
    with pytest.raises(ManifestError, match="hit"):
        observe_archive(loaded)


@pytest.mark.parametrize(
    "y,weight", [(1e-4, 0.0), (math.sqrt(0.005 * 5.0), 0.5), (100., 1.0)]
)
def test_sky_neutral_and_coloured_patches_across_adaptation(y, weight):
    # Matched display brightness, with exposure applied only after adaptation.
    # D65 white and the standard sRGB red XYZ primary, normalized to Y=1.
    white = np.array([0.95047, 1.0, 1.08883])
    red_y = 0.2126729
    red = np.array([0.4124564, red_y, 0.0193339]) / red_y
    xyz = y * np.array([[white, red]])
    target = 0.1
    observation = observe_sky(
        xyz, exposure=target * retinal_saturation_luminance() / y
    )
    assert float(photopic_adaptation_fraction(y)) == pytest.approx(weight)
    np.testing.assert_array_equal(observation.xyz, xyz)
    for physical in (
        observation.luminance_photopic,
        observation.luminance_scotopic,
        observation.luminance_mesopic,
    ):
        np.testing.assert_allclose(physical, y, rtol=1e-14)
    assert not np.any(observation.saturated)
    # Rounded standard XYZ/RGB matrix and primary constants agree to 1e-6.
    np.testing.assert_allclose(observation.rgb[0, 0], target, atol=1e-6, rtol=0)
    expected_colour = weight * np.array([target / red_y, 0., 0.]) + (1 - weight) * target
    np.testing.assert_allclose(observation.rgb[0, 1], expected_colour, atol=1e-6, rtol=0)


def test_rod_only_blackbody_retains_spectral_luminance_not_hue():
    temperatures = np.array([[600., 650.]])
    g = np.ones_like(temperatures)
    physical = observe_thin_disc(g, T_eff=temperatures)
    expected_scotopic = np.array(
        [[blackbody_scotopic_luminance(t) for t in temperatures[0]]]
    )
    expected_photopic = np.array(
        [[blackbody_photopic_luminance(t) for t in temperatures[0]]]
    )
    np.testing.assert_array_equal(photopic_adaptation_fraction(expected_photopic), 0.)
    assert expected_scotopic[0, 1] > expected_scotopic[0, 0] > 0.
    # One gain applies to both pixels, preserving relative scotopic brightness.
    exposure = 0.25 * retinal_saturation_luminance() / expected_scotopic.max()
    exposed = observe_thin_disc(g, T_eff=temperatures, exposure=exposure)
    np.testing.assert_allclose(exposed.luminance_photopic, expected_photopic, rtol=1e-12)
    np.testing.assert_allclose(exposed.luminance_scotopic, expected_scotopic, rtol=1e-12)
    np.testing.assert_allclose(exposed.luminance_mesopic, expected_scotopic, rtol=1e-12)
    for key in (
        "xyz", "luminance_photopic", "luminance_scotopic", "luminance_mesopic",
        "bolometric_radiance", "saturated",
    ):
        np.testing.assert_array_equal(getattr(exposed, key), getattr(physical, key))
    expected = np.repeat(
        (0.25 * expected_scotopic / expected_scotopic.max())[..., None], 3, axis=2
    )
    np.testing.assert_allclose(exposed.rgb, expected, atol=1e-6, rtol=0)
