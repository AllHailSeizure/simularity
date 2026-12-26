"""Downstream display layer: colour, HDR, false colour and Fe Kα maps."""

from math import pi

import numpy as np
import pytest

from simularity.disc.disc import ThinDisc
from simularity.disc.display import (
    BRIGHTNESS_VISIBLE,
    FIDUCIAL_M_SOLAR,
    FIDUCIAL_MDOT_EDDINGTON,
    FIDUCIAL_T_MAX_K,
    blackbody_chromaticity,
    blackbody_bolometric_exitance,
    blackbody_cie_y,
    blackbody_rgb,
    blackbody_xyz,
    cie_xyz_from_spectrum,
    planck_spectral_radiance,
    profile_mdot_for_scaling,
    visible_luminance,
    bolometric_flux_map,
    d65_white_srgb,
    false_color_map,
    fe_ka_band_edges,
    fe_ka_band_maps,
    fe_ka_composite_map,
    hdr_exposure_scale,
    mosaic,
    observed_temperature_map,
    order_map,
    peak_dimensionless_temperature,
    png_is_valid,
    redshift_map,
    resolve_temperature_scale,
    save_png,
    temperature_scale_from_tmax,
    xyz_to_linear_srgb,
    xyz_to_srgb,
)
from simularity.disc.flux import effective_temperature
from simularity.disc.observables import DiscHitMap, pinhole_grid


def _synthetic_hit_map(
    *,
    size=8,
    fov=pi / 5,
    radii=None,
    redshifts=None,
    mus=None,
    hit=None,
    order=None,
):
    xs, ys, omega = pinhole_grid(size, size, fov)
    hit_mask = np.ones((size, size), dtype=bool) if hit is None else np.asarray(hit, dtype=bool)
    radius = np.full((size, size), 10.0) if radii is None else np.asarray(radii, dtype=float)
    redshift = np.full((size, size), 0.9) if redshifts is None else np.asarray(redshifts, dtype=float)
    mu_em = np.full((size, size), 0.7) if mus is None else np.asarray(mus, dtype=float)
    phi = np.zeros((size, size), dtype=float)
    order_map_values = np.zeros((size, size), dtype=int) if order is None else np.asarray(order, dtype=int)
    radius = np.where(hit_mask, radius, np.nan)
    redshift = np.where(hit_mask, redshift, np.nan)
    mu_em = np.where(hit_mask, mu_em, np.nan)
    return DiscHitMap(hit_mask, radius, phi, redshift, mu_em, order_map_values, xs, ys, omega, fov)


def test_d65_xyz_maps_to_srgb_white():
    rgb = d65_white_srgb()
    assert rgb == pytest.approx([1.0, 1.0, 1.0], abs=2e-3)
    linear = xyz_to_linear_srgb([0.95047, 1.0, 1.08883])
    assert linear == pytest.approx([1.0, 1.0, 1.0], abs=2e-3)


def test_xyz_to_srgb_clips_and_rejects_bad_shape():
    assert np.all(xyz_to_srgb([0.0, 0.0, 0.0]) == 0.0)
    with pytest.raises(ValueError, match="trailing"):
        xyz_to_linear_srgb([1.0, 2.0])


def test_blackbody_colour_shift_is_monotonic_in_temperature():
    temperatures = [2500.0, 3500.0, 5000.0, 6500.0, 9000.0, 14000.0]
    chroma_x = [blackbody_chromaticity(temp)[0] for temp in temperatures]
    assert chroma_x == sorted(chroma_x, reverse=True)
    cool = xyz_to_srgb(blackbody_xyz(3000.0))
    hot = xyz_to_srgb(blackbody_xyz(12000.0))
    assert cool[0] > cool[2]
    assert hot[2] >= hot[0] - 0.05
    assert blackbody_xyz(0.0) == pytest.approx([0.0, 0.0, 0.0])
    assert blackbody_xyz(-10.0) == pytest.approx([0.0, 0.0, 0.0])


def test_nonpositive_tmax_is_rejected():
    disc = ThinDisc(1.0, 0.0, 18.0)
    with pytest.raises(ValueError, match="T_max"):
        temperature_scale_from_tmax(disc, 0.0)
    with pytest.raises(ValueError, match="T_max"):
        temperature_scale_from_tmax(disc, -100.0)
    with pytest.raises(ValueError, match="T_max"):
        resolve_temperature_scale(disc, t_max=0.0)
    with pytest.raises(ValueError, match="T_max or both"):
        resolve_temperature_scale(disc, t_max=None)
    with pytest.raises(ValueError, match="not both"):
        resolve_temperature_scale(
            disc, t_max=FIDUCIAL_T_MAX_K, M_solar=10.0, mdot_eddington=0.1
        )
    with pytest.raises(ValueError, match="T_max or both"):
        resolve_temperature_scale(disc, t_max=None, M_solar=10.0)
    with pytest.raises(ValueError, match="M_solar"):
        resolve_temperature_scale(disc, t_max=None, M_solar=0.0, mdot_eddington=0.1)
    with pytest.raises(ValueError, match="mdot_eddington"):
        resolve_temperature_scale(disc, t_max=None, M_solar=10.0, mdot_eddington=-0.1)


def test_fiducial_tmax_sets_peak_observed_temperature_near_g_times_tmax():
    disc = ThinDisc(1.0, 0.5, 18.0)
    hit_map = _synthetic_hit_map(redshifts=np.full((8, 8), 1.0), radii=np.full((8, 8), 10.0))
    scaling = resolve_temperature_scale(disc, t_max=FIDUCIAL_T_MAX_K)
    temperature = observed_temperature_map(hit_map, disc, temperature_scale=scaling["scale"])
    assert np.max(temperature) <= FIDUCIAL_T_MAX_K * 1.05
    hotter = observed_temperature_map(
        _synthetic_hit_map(redshifts=np.full((8, 8), 1.2)),
        disc,
        temperature_scale=scaling["scale"],
    )
    cooler = observed_temperature_map(
        _synthetic_hit_map(redshifts=np.full((8, 8), 0.7)),
        disc,
        temperature_scale=scaling["scale"],
    )
    assert np.mean(hotter) > np.mean(cooler)


def test_temperature_peak_is_independent_of_outer_radius():
    compact = ThinDisc(1.0, 0.0, 20.0)
    extended = ThinDisc(1.0, 0.0, 10000.0)
    compact_peak = peak_dimensionless_temperature(compact)
    extended_peak = peak_dimensionless_temperature(extended)
    assert extended_peak == pytest.approx(compact_peak, rel=1e-8)
    compact_scale = resolve_temperature_scale(compact, t_max=6500.0)
    extended_scale = resolve_temperature_scale(extended, t_max=6500.0)
    inner_radius = 9.55
    compact_inner = compact_scale["scale"] * float(
        effective_temperature(compact.M, compact.a_star, inner_radius)
    )
    extended_inner = extended_scale["scale"] * float(
        effective_temperature(extended.M, extended.a_star, inner_radius)
    )
    assert compact_inner == pytest.approx(6500.0, rel=2e-3)
    assert extended_inner == pytest.approx(compact_inner, rel=1e-8)
    assert extended_inner == pytest.approx(6500.0, rel=2e-3)


def test_hdr_auto_and_manual_exposure():
    luminance = np.array([[0.0, 1.0], [2.0, 4.0]])
    mask = np.array([[False, True], [True, True]])
    auto = hdr_exposure_scale(luminance, mask, auto=True, percentile=100.0, target=0.8)
    assert auto == pytest.approx(0.8 / 4.0)
    manual = hdr_exposure_scale(luminance, mask, exposure=2.5, auto=True)
    assert manual == pytest.approx(2.5)
    unity = hdr_exposure_scale(luminance, mask, auto=False)
    assert unity == pytest.approx(1.0)
    with pytest.raises(ValueError, match="non-negative"):
        hdr_exposure_scale(luminance, mask, exposure=-0.1)
    empty = hdr_exposure_scale(luminance, np.zeros_like(mask), auto=True)
    assert empty == pytest.approx(1.0)


def test_blackbody_rgb_defaults_to_physical_visible_scale():
    disc = ThinDisc(1.0, 0.0, 18.0)
    hit_map = _synthetic_hit_map()
    frame = blackbody_rgb(hit_map, disc)
    scaling = frame.metadata["scaling"]
    assert scaling["mode"] == "mass_accretion"
    assert scaling["M_solar"] == pytest.approx(FIDUCIAL_M_SOLAR)
    assert scaling["mdot_eddington"] == pytest.approx(FIDUCIAL_MDOT_EDDINGTON)
    assert scaling["t_max"] > 1.0e6
    assert frame.metadata["brightness_mode"] == BRIGHTNESS_VISIBLE
    assert frame.metadata["brightness"] == "visible_cie_y_planck_chromaticity"
    explicit = blackbody_rgb(
        hit_map,
        disc,
        M_solar=FIDUCIAL_M_SOLAR,
        mdot_eddington=FIDUCIAL_MDOT_EDDINGTON,
        brightness="visible",
    )
    assert explicit.rgb == pytest.approx(frame.rgb)
    assert explicit.metadata["scaling"]["t_max"] == pytest.approx(scaling["t_max"])


def test_blackbody_rgb_explicit_tmax_override_and_bolometric_path():
    disc = ThinDisc(1.0, 0.0, 18.0)
    hit_map = _synthetic_hit_map()
    override = blackbody_rgb(hit_map, disc, t_max=FIDUCIAL_T_MAX_K)
    assert override.metadata["scaling"]["mode"] == "t_max"
    assert override.metadata["scaling"]["t_max"] == pytest.approx(FIDUCIAL_T_MAX_K)
    assert override.metadata["brightness_mode"] == BRIGHTNESS_VISIBLE
    bolometric = blackbody_rgb(
        hit_map, disc, t_max=FIDUCIAL_T_MAX_K, brightness="bolometric"
    )
    assert bolometric.metadata["brightness_mode"] == "bolometric"
    assert bolometric.metadata["brightness"] == "bolometric_intensity_planck_chromaticity"
    physical_bolo = blackbody_rgb(hit_map, disc, brightness="bolometric")
    assert physical_bolo.metadata["scaling"]["mode"] == "mass_accretion"
    assert physical_bolo.metadata["brightness_mode"] == "bolometric"
    assert not np.array_equal(override.rgb, blackbody_rgb(hit_map, disc).rgb)


def test_blackbody_rgb_rejects_contradictory_and_invalid_scale_arguments():
    disc = ThinDisc(1.0, 0.0, 18.0)
    hit_map = _synthetic_hit_map()
    with pytest.raises(ValueError, match="not both"):
        blackbody_rgb(
            hit_map, disc, t_max=FIDUCIAL_T_MAX_K, M_solar=10.0, mdot_eddington=0.1
        )
    with pytest.raises(ValueError, match="T_max or both"):
        blackbody_rgb(hit_map, disc, M_solar=10.0)
    with pytest.raises(ValueError, match="T_max or both"):
        blackbody_rgb(hit_map, disc, mdot_eddington=0.1)
    with pytest.raises(ValueError, match="T_max"):
        blackbody_rgb(hit_map, disc, t_max=0.0)
    with pytest.raises(ValueError, match="M_solar"):
        blackbody_rgb(hit_map, disc, M_solar=-1.0, mdot_eddington=0.1)
    with pytest.raises(ValueError, match="brightness"):
        blackbody_rgb(hit_map, disc, brightness="eye")


def test_blackbody_rgb_manual_exposure_changes_brightness():
    disc = ThinDisc(1.0, 0.0, 18.0)
    hit_map = _synthetic_hit_map()
    dim = blackbody_rgb(hit_map, disc, exposure=0.25, auto_exposure=False)
    bright = blackbody_rgb(hit_map, disc, exposure=4.0, auto_exposure=False)
    assert bright.rgb.mean() > dim.rgb.mean()
    auto = blackbody_rgb(hit_map, disc, auto_exposure=True)
    assert auto.metadata["auto_exposure"] is True
    assert auto.rgb.shape == (8, 8, 3)
    assert auto.rgb.max() > 0


def test_zero_nan_and_non_hit_pixels_stay_black():
    disc = ThinDisc(1.0, 0.0, 18.0)
    hit = np.zeros((8, 8), dtype=bool)
    hit[2:6, 2:6] = True
    redshifts = np.full((8, 8), 0.95)
    redshifts[3, 3] = np.nan
    radii = np.full((8, 8), 10.0)
    radii[4, 4] = np.nan
    hit_map = _synthetic_hit_map(hit=hit, redshifts=redshifts, radii=radii)
    frame = blackbody_rgb(hit_map, disc)
    assert np.all(frame.rgb[~hit] == 0)
    assert np.all(frame.rgb[3, 3] == 0)
    assert np.all(frame.rgb[4, 4] == 0)
    flux = bolometric_flux_map(hit_map, disc)
    assert np.all(flux.rgb[~hit] == 0)
    gmap = redshift_map(hit_map)
    assert np.all(gmap.rgb[3, 3] == 0)


def test_false_colour_and_order_maps():
    values = np.array([[0.0, 1.0], [2.0, np.nan]])
    mask = np.array([[True, True], [True, False]])
    frame = false_color_map(values, mask, log=False)
    assert frame.rgb.shape == (2, 2, 3)
    assert np.all(frame.rgb[1, 1] == 0)
    assert not np.all(frame.rgb[0, 1] == 0)
    log_frame = false_color_map(np.array([[0.0, 1.0e-3], [1.0e-1, 1.0]]), log=True)
    assert log_frame.metadata["log"] is True
    hit = np.ones((4, 4), dtype=bool)
    order = np.array(
        [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [2, 2, 0, 0],
            [2, 2, 0, 0],
        ]
    )
    painted = order_map(_synthetic_hit_map(size=4, hit=hit, order=order))
    assert tuple(painted.rgb[0, 0]) != tuple(painted.rgb[0, 2])
    missed = order_map(_synthetic_hit_map(size=4, hit=np.zeros((4, 4), dtype=bool)))
    assert np.all(missed.rgb == 0)


def test_physical_temperature_is_invariant_under_geometric_mass_scale():
    unit = ThinDisc(1.0, 0.0, 20.0)
    scaled = ThinDisc(4.0, 0.0, 80.0)
    unit_scale = resolve_temperature_scale(
        unit, t_max=None, M_solar=10.0, mdot_eddington=0.1
    )
    scaled_scale = resolve_temperature_scale(
        scaled, t_max=None, M_solar=10.0, mdot_eddington=0.1
    )
    assert scaled_scale["t_max"] == pytest.approx(unit_scale["t_max"])
    unit_map = _synthetic_hit_map(radii=np.full((8, 8), 10.0), redshifts=np.full((8, 8), 0.95))
    scaled_map = _synthetic_hit_map(radii=np.full((8, 8), 40.0), redshifts=np.full((8, 8), 0.95))
    unit_temperature = observed_temperature_map(
        unit_map, unit, temperature_scale=unit_scale["scale"]
    )
    scaled_temperature = observed_temperature_map(
        scaled_map, scaled, temperature_scale=scaled_scale["scale"]
    )
    assert scaled_temperature == pytest.approx(unit_temperature)
    unit_rgb = blackbody_rgb(
        unit_map, unit, t_max=None, M_solar=10.0, mdot_eddington=0.1
    )
    scaled_rgb = blackbody_rgb(
        scaled_map, scaled, t_max=None, M_solar=10.0, mdot_eddington=0.1
    )
    assert scaled_rgb.metadata["scaling"]["t_max"] == pytest.approx(
        unit_rgb.metadata["scaling"]["t_max"]
    )
    assert scaled_rgb.rgb == pytest.approx(unit_rgb.rgb)


def test_fe_ka_band_maps_separate_red_wing_and_blue_horn():
    redshifts = np.full((6, 6), 0.8)
    redshifts[:, 3:] = 1.2
    hit_map = _synthetic_hit_map(size=6, redshifts=redshifts)
    bands = fe_ka_band_maps(hit_map)
    red = bands["red_wing"]
    blue = bands["blue_horn"]
    assert np.sum(red[:, :3]) > np.sum(red[:, 3:])
    assert np.sum(blue[:, 3:]) > np.sum(blue[:, :3])
    composite = fe_ka_composite_map(hit_map)
    assert composite.rgb[..., 0][:, :3].mean() > composite.rgb[..., 2][:, :3].mean()
    assert composite.rgb[..., 2][:, 3:].mean() > composite.rgb[..., 0][:, 3:].mean()
    empty = fe_ka_composite_map(_synthetic_hit_map(size=4, hit=np.zeros((4, 4), dtype=bool)))
    assert np.all(empty.rgb == 0)


@pytest.mark.parametrize("redshift", [1.0, 1.2])
def test_fe_ka_band_maps_accept_entirely_blueshifted_or_unshifted_hits(redshift):
    hit_map = _synthetic_hit_map(size=6, redshifts=np.full((6, 6), redshift))
    edges = fe_ka_band_edges(hit_map)
    red_lo, red_hi = edges["red_wing"]
    blue_lo, blue_hi = edges["blue_horn"]
    assert red_lo < red_hi
    assert blue_lo < blue_hi
    bands = fe_ka_band_maps(hit_map)
    assert bands["red_wing"].shape == hit_map.shape
    assert bands["blue_horn"].shape == hit_map.shape
    if redshift > 1.0:
        assert np.all(bands["red_wing"] == 0.0)
        assert np.sum(bands["blue_horn"]) > 0.0
    composite = fe_ka_composite_map(hit_map)
    assert composite.rgb.shape == hit_map.shape + (3,)
    assert np.any(composite.rgb != 0)


def test_png_roundtrip_and_mosaic(tmp_path):
    rgb = np.zeros((5, 7, 3), dtype=np.uint8)
    rgb[1:4, 2:5] = (12, 34, 56)
    path = tmp_path / "tile.png"
    save_png(path, rgb)
    assert png_is_valid(path)
    assert path.stat().st_size > 0
    canvas = mosaic([rgb, rgb, rgb], columns=2)
    assert canvas.shape[0] > 5 and canvas.shape[1] > 7
    bad = tmp_path / "missing.png"
    assert png_is_valid(bad) is False
    with pytest.raises(ValueError, match="HxWx3"):
        save_png(tmp_path / "bad.png", np.zeros((4, 4)))


def test_mass_accretion_scale_is_physical_and_hotter_than_fiducial():
    disc = ThinDisc(1.0, 0.0, 18.0)
    physical = resolve_temperature_scale(
        disc, t_max=None, M_solar=10.0, mdot_eddington=0.1
    )
    fiducial = resolve_temperature_scale(disc, t_max=FIDUCIAL_T_MAX_K)
    assert physical["t_max"] > 1.0e6
    assert fiducial["t_max"] == pytest.approx(FIDUCIAL_T_MAX_K)
    assert physical["scale"] > fiducial["scale"]


def test_physical_temperature_ignores_geometric_mdot_and_tracks_eddington_rate():
    disc = ThinDisc(1.0, 0.7, 20.0)
    unit = resolve_temperature_scale(
        disc, t_max=None, M_solar=10.0, mdot_eddington=0.1, mdot=1.0
    )
    scaled = resolve_temperature_scale(
        disc, t_max=None, M_solar=10.0, mdot_eddington=0.1, mdot=16.0
    )
    assert unit["t_max"] == pytest.approx(scaled["t_max"], rel=1e-12, abs=0.0)
    assert unit["mdot"] == 1.0
    assert scaled["mdot"] == 1.0
    hit_map = _synthetic_hit_map(radii=np.full((8, 8), 10.0), redshifts=np.full((8, 8), 0.95))
    unit_map = observed_temperature_map(
        hit_map,
        disc,
        temperature_scale=unit["scale"],
        mdot=profile_mdot_for_scaling(unit, 1.0),
    )
    scaled_map = observed_temperature_map(
        hit_map,
        disc,
        temperature_scale=scaled["scale"],
        mdot=profile_mdot_for_scaling(scaled, 16.0),
    )
    assert scaled_map == pytest.approx(unit_map)
    hotter = resolve_temperature_scale(
        disc, t_max=None, M_solar=10.0, mdot_eddington=1.6, mdot=1.0
    )
    assert hotter["t_max"] == pytest.approx(2.0 * unit["t_max"], rel=1e-12, abs=0.0)
    hotter_map = observed_temperature_map(
        hit_map, disc, temperature_scale=hotter["scale"], mdot=1.0
    )
    assert hotter_map == pytest.approx(2.0 * unit_map)
    rgb_unit = blackbody_rgb(
        hit_map, disc, t_max=None, M_solar=10.0, mdot_eddington=0.1, mdot=1.0
    )
    rgb_scaled = blackbody_rgb(
        hit_map, disc, t_max=None, M_solar=10.0, mdot_eddington=0.1, mdot=16.0
    )
    assert rgb_scaled.metadata["scaling"]["t_max"] == pytest.approx(
        rgb_unit.metadata["scaling"]["t_max"], rel=1e-12, abs=0.0
    )
    fiducial = resolve_temperature_scale(disc, t_max=FIDUCIAL_T_MAX_K, mdot=16.0)
    assert fiducial["mode"] == "t_max"
    assert fiducial["t_max"] == pytest.approx(FIDUCIAL_T_MAX_K)
    assert fiducial["mdot"] == 16.0


def test_visible_luminance_and_bolometric_brightness_diverge_at_fixed_exposure():
    wave = np.arange(380.0, 781.0, 5.0)

    def cie_y(temperature):
        return cie_xyz_from_spectrum(wave, planck_spectral_radiance(wave, temperature))[1]

    assert cie_y(6500.0) / cie_y(3250.0) == pytest.approx(53.04, rel=2e-3)
    assert cie_y(1.0e7) / cie_y(5.0e6) == pytest.approx(2.003, rel=2e-3)
    disc = ThinDisc(1.0, 0.0, 18.0)
    peak_radius = 9.55
    hit_map = _synthetic_hit_map(
        radii=np.full((8, 8), peak_radius),
        redshifts=np.full((8, 8), 1.0),
    )
    for cool_t, hot_t, visible_ratio in ((3250.0, 6500.0, 53.04), (5.0e6, 1.0e7, 2.003)):
        cool_bolo = blackbody_rgb(
            hit_map,
            disc,
            t_max=cool_t,
            brightness="bolometric",
            exposure=1.0,
            auto_exposure=False,
        )
        hot_bolo = blackbody_rgb(
            hit_map,
            disc,
            t_max=hot_t,
            brightness="bolometric",
            exposure=1.0,
            auto_exposure=False,
        )
        cool_vis = blackbody_rgb(
            hit_map,
            disc,
            t_max=cool_t,
            brightness="visible",
            exposure=1.0,
            auto_exposure=False,
        )
        hot_vis = blackbody_rgb(
            hit_map,
            disc,
            t_max=hot_t,
            brightness="visible",
            exposure=1.0,
            auto_exposure=False,
        )
        mask = hit_map.hit
        # Geometric bolometric intensity is independent of the kelvin fiducial.
        # Equal-angular-factor source doubling is recovered from CIE Y and T^4.
        intensity = cool_bolo.luminance[mask]
        assert hot_bolo.luminance[mask] == pytest.approx(intensity)
        bolo_cool = intensity * (cool_t ** 4)
        bolo_hot = intensity * (hot_t ** 4)
        assert np.mean(bolo_hot / bolo_cool) == pytest.approx(16.0, rel=1e-12, abs=0.0)
        visible_cool = visible_luminance(cool_t, bolo_cool)
        visible_hot = visible_luminance(hot_t, bolo_hot)
        assert np.mean(visible_hot / visible_cool) == pytest.approx(visible_ratio, rel=2e-3)
        assert cool_bolo.metadata["brightness"] == "bolometric_intensity_planck_chromaticity"
        assert cool_vis.metadata["brightness"] == "visible_cie_y_planck_chromaticity"
        scale = float(cool_vis.metadata["scaling"]["scale"])
        sigma = blackbody_bolometric_exitance(1.0)
        assert cool_vis.luminance[mask] == pytest.approx(
            visible_luminance(
                cool_vis.metadata["t_obs_min"], intensity * scale ** 4 * sigma
            ),
            rel=1e-6,
        )
        assert np.mean(hot_vis.luminance[mask] / cool_vis.luminance[mask]) == pytest.approx(
            visible_ratio, rel=5e-3
        )
        assert blackbody_cie_y(hot_t) / blackbody_cie_y(cool_t) == pytest.approx(
            visible_ratio, rel=2e-3
        )
    y_6500 = blackbody_cie_y(6500.0)
    bolo_6500 = blackbody_bolometric_exitance(6500.0) / np.pi
    assert y_6500 / bolo_6500 == pytest.approx(0.140, rel=2e-2)
    physical_cool = blackbody_rgb(
        hit_map,
        ThinDisc(1.0, 0.7, 20.0),
        t_max=None,
        M_solar=10.0,
        mdot_eddington=0.1,
        brightness="visible",
        exposure=1.0,
        auto_exposure=False,
    )
    physical_hot = blackbody_rgb(
        hit_map,
        ThinDisc(1.0, 0.7, 20.0),
        t_max=None,
        M_solar=10.0,
        mdot_eddington=1.6,
        brightness="visible",
        exposure=1.0,
        auto_exposure=False,
    )
    physical_ratio = np.mean(physical_hot.luminance[hit_map.hit] / physical_cool.luminance[hit_map.hit])
    assert physical_hot.metadata["scaling"]["t_max"] == pytest.approx(
        2.0 * physical_cool.metadata["scaling"]["t_max"], rel=1e-12, abs=0.0
    )
    assert physical_ratio == pytest.approx(2.0, rel=5e-2)
    assert physical_ratio > 1.0
    with pytest.raises(ValueError, match="brightness"):
        blackbody_rgb(hit_map, disc, brightness="eye")


def test_visible_mode_isotropic_pixel_matches_blackbody_cie_y():
    disc = ThinDisc(1.0, 0.0, 18.0)
    peak_radius = 9.55
    for redshift in (1.0, 0.8):
        hit_map = _synthetic_hit_map(
            radii=np.full((8, 8), peak_radius),
            redshifts=np.full((8, 8), redshift),
        )
        scaling = resolve_temperature_scale(disc, t_max=FIDUCIAL_T_MAX_K)
        temperature = observed_temperature_map(
            hit_map, disc, temperature_scale=scaling["scale"]
        )
        frame = blackbody_rgb(
            hit_map,
            disc,
            t_max=FIDUCIAL_T_MAX_K,
            brightness="visible",
            exposure=1.0,
            auto_exposure=False,
        )
        expected = np.array(
            [blackbody_cie_y(float(temp)) for temp in temperature[hit_map.hit]],
            dtype=float,
        )
        assert frame.luminance[hit_map.hit] == pytest.approx(expected, rel=1e-6)

    physical_disc = ThinDisc(1.0, 0.7, 20.0)
    physical_map = _synthetic_hit_map(
        radii=np.full((8, 8), 9.55),
        redshifts=np.full((8, 8), 1.0),
    )
    physical = resolve_temperature_scale(
        physical_disc, t_max=None, M_solar=10.0, mdot_eddington=0.1
    )
    physical_temperature = observed_temperature_map(
        physical_map, physical_disc, temperature_scale=physical["scale"], mdot=1.0
    )
    physical_frame = blackbody_rgb(
        physical_map,
        physical_disc,
        t_max=None,
        M_solar=10.0,
        mdot_eddington=0.1,
        brightness="visible",
        exposure=1.0,
        auto_exposure=False,
    )
    physical_expected = np.array(
        [blackbody_cie_y(float(temp)) for temp in physical_temperature[physical_map.hit]],
        dtype=float,
    )
    assert physical_frame.luminance[physical_map.hit] == pytest.approx(
        physical_expected, rel=1e-6
    )
