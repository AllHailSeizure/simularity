"""Page–Thorne flux, Liouville transport and Fe Kα spectral observables."""

from math import expm1, pi, radians

import numpy as np
import pytest
from scipy.integrate import quad

from simularity.bl.geodesic.camera import pinhole_xy
from simularity.bl.observer.observer import Event
from simularity.ks.axial import pinhole_view
from simularity.ks.camera import CartesianObserver
from simularity.disc.disc import ThinDisc, r_isco
from simularity.disc.flux import (
    effective_temperature,
    newtonian_flux_scale,
    page_thorne_f,
    page_thorne_f_quadrature,
    radiative_flux,
    radiative_flux_quadrature,
)
from simularity.disc.observables import (
    FE_KA_REST_KEV,
    DiscHitMap,
    angular_emission_factor,
    continuum_bolometric_intensity,
    continuum_spectrum,
    energy_band_map,
    line_bolometric_intensity,
    line_spectrum,
    liouville_bolometric_intensity,
    liouville_specific_intensity,
    observed_flux,
    pinhole_grid,
    pinhole_spacing,
    pixel_solid_angle,
    planck_band_fraction,
    planck_energy_shape,
    planck_specific_intensity,
    trace_disc_image,
)
from simularity.disc.trace import trace_disc_hit

RTOL = 1e-7
ATOL = 1e-9


def _synthetic_hit_map(
    *,
    size=6,
    fov=pi / 5,
    radii=None,
    redshifts=None,
    mus=None,
):
    xs, ys, omega = pinhole_grid(size, size, fov)
    hit = np.ones((size, size), dtype=bool)
    radius = np.full((size, size), 10.0) if radii is None else np.asarray(radii, dtype=float)
    redshift = np.full((size, size), 0.9) if redshifts is None else np.asarray(redshifts, dtype=float)
    mu_em = np.full((size, size), 0.7) if mus is None else np.asarray(mus, dtype=float)
    phi = np.zeros((size, size), dtype=float)
    order = np.zeros((size, size), dtype=int)
    return DiscHitMap(hit, radius, phi, redshift, mu_em, order, xs, ys, omega, fov)


def _camera(spin, theta_deg, r_o=50.0):
    return CartesianObserver.from_bl(Event(1.0, spin, r_o, radians(theta_deg), 0.0), "static")


def _pixel_hit(spin, theta_deg, x, y, disc):
    return trace_disc_hit(_camera(spin, theta_deg), pinhole_view(x, y), disc, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("a_star", [0.0, 0.5, 0.9, 0.998, -0.9])
def test_flux_vanishes_exactly_at_isco(a_star):
    inner = r_isco(1.0, a_star)
    assert radiative_flux(1.0, a_star, inner) == 0.0
    assert radiative_flux(1.0, a_star, 0.5 * inner) == 0.0
    assert effective_temperature(1.0, a_star, inner) == 0.0
    assert page_thorne_f(1.0, a_star, inner) == 0.0


@pytest.mark.parametrize("a_star", [0.0, 0.7, 0.998, -0.9])
def test_newtonian_inverse_cube_asymptotics(a_star):
    ratios = []
    scaled = []
    for radius in (1.0e4, 3.0e4, 1.0e5, 3.0e5):
        flux = radiative_flux(1.0, a_star, radius)
        newton = newtonian_flux_scale(1.0, radius)
        ratios.append(flux / newton)
        scaled.append(flux * radius ** 3)
    assert ratios[0] < ratios[1] < ratios[2] < ratios[3]
    assert scaled[-1] == pytest.approx(scaled[-2], rel=0.01)
    assert ratios[-1] == pytest.approx(1.0, rel=0.015)


def test_closed_form_matches_quadrature_at_high_spin():
    a_star = 0.998
    inner = r_isco(1.0, a_star)
    radii = [
        inner + 1.0e-8,
        inner + 1.0e-6,
        inner + 1.0e-4,
        inner + 0.01,
        inner + 0.1,
        2.0,
        6.0,
        12.0,
        30.0,
    ]
    for radius in radii:
        closed = radiative_flux(1.0, a_star, radius)
        quadrature = radiative_flux_quadrature(1.0, a_star, radius)
        assert closed > 0.0
        assert quadrature > 0.0
        assert closed == pytest.approx(quadrature, rel=2e-6, abs=1e-18)
        assert page_thorne_f(1.0, a_star, radius) == pytest.approx(
            page_thorne_f_quadrature(1.0, a_star, radius), rel=2e-6, abs=1e-18
        )


def test_high_spin_flux_positive_outside_isco():
    a_star = 0.998
    inner = r_isco(1.0, a_star)
    offsets = np.geomspace(1.0e-10, 40.0, 80)
    radii = inner + offsets
    flux = radiative_flux(1.0, a_star, radii)
    assert np.all(flux > 0.0)
    near = inner * (1.0 + np.geomspace(1.0e-14, 1.0e-6, 25))
    near_flux = radiative_flux(1.0, a_star, near)
    assert np.all(near_flux > 0.0)


def test_temperature_follows_flux_fourth_root():
    radii = np.array([r_isco(1.0, 0.3), 8.0, 12.0, 20.0])
    flux = radiative_flux(1.0, 0.3, radii)
    temperature = effective_temperature(1.0, 0.3, radii)
    assert temperature == pytest.approx(np.power(flux, 0.25), rel=0.0, abs=0.0)


def test_liouville_transport_powers():
    g = np.array([0.5, 1.0, 1.4])
    specific = liouville_specific_intensity(g, 2.0)
    bolometric = liouville_bolometric_intensity(g, 2.0)
    assert specific == pytest.approx(2.0 * g ** 3)
    assert bolometric == pytest.approx(2.0 * g ** 4)


def test_pinhole_solid_angle_matches_camera_lattice():
    width, height, fov = 5, 4, pi / 3
    xs, ys, omega = pinhole_grid(width, height, fov)
    dx, dy = pinhole_spacing(width, fov)
    for j, i in np.ndindex(height, width):
        x, y = pinhole_xy(i, j, width, height, fov)
        assert xs[j, i] == pytest.approx(x)
        assert ys[j, i] == pytest.approx(y)
        expected = dx * dy / (1.0 + x * x + y * y) ** 1.5
        assert omega[j, i] == pytest.approx(expected)
        assert pixel_solid_angle(x, y, dx, dy) == pytest.approx(expected)
    equal_area = np.full_like(omega, dx * dy)
    assert not np.allclose(omega, equal_area)


def test_line_spectrum_conserves_image_flux_with_solid_angle():
    redshifts = np.linspace(0.55, 1.25, 36).reshape(6, 6)
    hit_map = _synthetic_hit_map(redshifts=redshifts)
    intensity = line_bolometric_intensity(hit_map, q=3.0, angular_law="isotropic")
    image_flux = observed_flux(intensity, hit_map.delta_omega)
    energy = np.linspace(0.4 * FE_KA_REST_KEV, 1.4 * FE_KA_REST_KEV, 801)
    spectrum = line_spectrum(hit_map, energy, q=3.0, angular_law="isotropic")
    assert spectrum.integrated_energy_flux == pytest.approx(image_flux, rel=1e-12, abs=1e-14)
    assert spectrum.photon_flux == pytest.approx(spectrum.energy_flux / spectrum.energy)
    equal_area = observed_flux(intensity, np.full_like(hit_map.delta_omega, hit_map.delta_omega[0, 0]))
    assert equal_area != pytest.approx(image_flux, rel=1e-3)


def test_continuum_spectrum_conserves_image_flux():
    disc = ThinDisc(1.0, 0.5, 20.0)
    radii = np.linspace(disc.r_isco + 0.4, 16.0, 36).reshape(6, 6)
    redshifts = np.linspace(0.7, 1.1, 36).reshape(6, 6)
    hit_map = _synthetic_hit_map(radii=radii, redshifts=redshifts)
    intensity = continuum_bolometric_intensity(hit_map, disc, angular_law="isotropic")
    image_flux = observed_flux(intensity, hit_map.delta_omega)
    energy = np.linspace(1.0e-4, 8.0, 1200)
    spectrum = continuum_spectrum(
        hit_map, disc, energy, temperature_scale=1.0, angular_law="isotropic"
    )
    assert spectrum.integrated_energy_flux == pytest.approx(image_flux, rel=2e-3)
    assert spectrum.photon_flux == pytest.approx(spectrum.energy_flux / spectrum.energy)


def test_planck_wien_tail_decays_and_stays_within_bolometric_total():
    energy = np.linspace(1.0, 2.0, 51)
    intensity = planck_specific_intensity(energy, 1.0e-9, 1.0)
    band_flux = float(np.trapezoid(intensity, energy))
    assert np.all(np.isfinite(intensity))
    assert np.all(intensity >= 0.0)
    assert np.max(intensity) == pytest.approx(0.0, abs=1e-30)
    assert band_flux == pytest.approx(0.0, abs=1e-30)
    assert band_flux <= 1.0

    # x = E/T = 100 sits in the Wien tail. The old 80-clip grew as E^3.
    tail_energy = 2.0
    tail_temperature = 0.02
    x = tail_energy / tail_temperature
    expected = tail_energy ** 3 * np.exp(-x) / (1.0 - np.exp(-x))
    shape = float(planck_energy_shape(tail_energy, tail_temperature))
    assert shape == pytest.approx(expected, rel=1e-12)
    assert shape < tail_energy ** 3 / np.expm1(80.0)

    peak = np.linspace(1.0e-4, 8.0, 1200)
    peak_intensity = planck_specific_intensity(peak, 0.07, 1.0)
    peak_flux = float(np.trapezoid(peak_intensity, peak))
    assert peak_flux == pytest.approx(1.0, rel=2e-3)
    assert peak_flux <= 1.0 + 1e-12


def test_cold_continuum_band_does_not_exceed_bolometric_flux():
    disc = ThinDisc(1.0, 0.5, 20.0)
    hit_map = _synthetic_hit_map(size=4, fov=pi / 6)
    intensity = continuum_bolometric_intensity(hit_map, disc, angular_law="isotropic")
    bolo_flux = observed_flux(intensity, hit_map.delta_omega)
    temperature_scale = 1.0e-9 / float(
        np.max(effective_temperature(disc.M, disc.a_star, hit_map.r))
    )
    energy = np.linspace(1.0, 2.0, 51)
    spectrum = continuum_spectrum(
        hit_map,
        disc,
        energy,
        temperature_scale=temperature_scale,
        angular_law="isotropic",
    )
    band = energy_band_map(
        hit_map,
        1.0,
        2.0,
        disc=disc,
        kind="continuum",
        temperature_scale=temperature_scale,
        angular_law="isotropic",
    )
    assert bolo_flux > 0.0
    assert np.all(spectrum.energy_flux == pytest.approx(0.0, abs=1e-30))
    assert spectrum.integrated_energy_flux == pytest.approx(0.0, abs=1e-30)
    assert spectrum.integrated_energy_flux <= bolo_flux
    assert np.all(band == pytest.approx(0.0, abs=1e-30))
    assert float(np.sum(band)) <= bolo_flux


def _planck_x_shape(x):
    if x <= 0.0:
        return 0.0
    if x <= 80.0:
        return x ** 3 / expm1(x)
    if x >= 700.0:
        return 0.0
    decay = np.exp(-x)
    return x ** 3 * decay / (1.0 - decay)


def _quad_band_fraction(x_min, x_max):
    total = pi ** 4 / 15.0
    lo = max(float(x_min), 0.0)
    hi = min(float(x_max), 700.0)
    if not hi > lo:
        return 0.0
    value, _ = quad(_planck_x_shape, lo, hi, epsabs=0.0, epsrel=1e-12, limit=1000)
    return value / total


def _scaled_continuum_map(temperature, redshift=1.0, radius=10.0):
    disc = ThinDisc(1.0, 0.5, 20.0)
    hit_map = _synthetic_hit_map(
        size=3,
        radii=np.full((3, 3), radius),
        redshifts=np.full((3, 3), redshift),
        fov=pi / 6,
    )
    native = float(effective_temperature(disc.M, disc.a_star, radius))
    scale = temperature / native
    bolo = continuum_bolometric_intensity(hit_map, disc, angular_law="isotropic")
    pixel_bolo = bolo * hit_map.delta_omega
    return disc, hit_map, scale, pixel_bolo


def test_continuum_band_resolves_thermal_peak():
    temperature = 0.01
    energy_min, energy_max = 0.02, 10.0
    disc, hit_map, scale, pixel_bolo = _scaled_continuum_map(temperature, redshift=1.0)
    band = energy_band_map(
        hit_map,
        energy_min,
        energy_max,
        disc=disc,
        kind="continuum",
        temperature_scale=scale,
        angular_law="isotropic",
    )
    x_min = energy_min / temperature
    x_max = energy_max / temperature
    expected = _quad_band_fraction(x_min, x_max)
    fraction = band / pixel_bolo
    assert expected == pytest.approx(0.819, abs=5.0e-4)
    assert planck_band_fraction(x_min, x_max) == pytest.approx(expected, rel=1e-12, abs=1e-14)
    assert np.all(fraction == pytest.approx(expected, rel=1e-12, abs=1e-14))
    assert np.all(fraction == pytest.approx(0.819, abs=5.0e-4))
    assert np.all(band >= 0.0)
    assert np.all(band <= pixel_bolo * (1.0 + 1e-12))
    assert float(np.sum(band)) <= float(np.sum(pixel_bolo))


def test_continuum_band_narrow_and_wide_limits():
    temperature = 0.01
    disc, hit_map, scale, pixel_bolo = _scaled_continuum_map(temperature, redshift=1.0)

    narrow = energy_band_map(
        hit_map,
        0.028,
        0.029,
        disc=disc,
        kind="continuum",
        temperature_scale=scale,
        angular_law="isotropic",
    )
    narrow_expected = _quad_band_fraction(0.028 / temperature, 0.029 / temperature)
    assert np.all(narrow / pixel_bolo == pytest.approx(narrow_expected, rel=1e-10, abs=1e-14))
    assert np.all(narrow < 0.05 * pixel_bolo)
    assert np.all(narrow <= pixel_bolo * (1.0 + 1e-12))

    wide = energy_band_map(
        hit_map,
        1.0e-6,
        1.0e3,
        disc=disc,
        kind="continuum",
        temperature_scale=scale,
        angular_law="isotropic",
    )
    wide_expected = _quad_band_fraction(1.0e-6 / temperature, 1.0e3 / temperature)
    assert wide_expected == pytest.approx(1.0, abs=1e-12)
    assert np.all(wide / pixel_bolo == pytest.approx(wide_expected, rel=1e-12, abs=1e-14))
    assert np.all(wide <= pixel_bolo * (1.0 + 1e-12))
    assert float(np.sum(wide)) == pytest.approx(float(np.sum(pixel_bolo)), rel=1e-12)

    redshifted = _scaled_continuum_map(temperature, redshift=0.8)
    disc_g, hit_g, scale_g, pixel_g = redshifted
    band_g = energy_band_map(
        hit_g,
        0.02,
        10.0,
        disc=disc_g,
        kind="continuum",
        temperature_scale=scale_g,
        angular_law="isotropic",
    )
    expected_g = _quad_band_fraction(0.02 / (0.8 * temperature), 10.0 / (0.8 * temperature))
    assert np.all(band_g / pixel_g == pytest.approx(expected_g, rel=1e-12, abs=1e-14))
    assert np.all(band_g <= pixel_g * (1.0 + 1e-12))


def test_wien_tail_band_fraction_avoids_cumulative_cancellation():
    far = planck_band_fraction(50.0, 100.0)
    far_expected = _quad_band_fraction(50.0, 100.0)
    assert far_expected == pytest.approx(3.94444e-18, rel=1e-5)
    assert far == pytest.approx(far_expected, rel=1e-10, abs=0.0)
    assert far > 0.0

    near = planck_band_fraction(45.0, 46.0)
    near_expected = _quad_band_fraction(45.0, 46.0)
    assert near == pytest.approx(near_expected, rel=1e-10, abs=0.0)

    close = planck_band_fraction(50.0, 50.0 + 1.0e-8)
    close_expected = _quad_band_fraction(50.0, 50.0 + 1.0e-8)
    assert close == pytest.approx(close_expected, rel=1e-10, abs=0.0)
    assert close > 0.0

    temperature = 0.01
    disc, hit_map, scale, pixel_bolo = _scaled_continuum_map(temperature, redshift=1.0)
    # x = E / T = 50–100 for this cold continuum band.
    band = energy_band_map(
        hit_map,
        0.50,
        1.00,
        disc=disc,
        kind="continuum",
        temperature_scale=scale,
        angular_law="isotropic",
    )
    assert np.all(band / pixel_bolo == pytest.approx(far_expected, rel=1e-10, abs=0.0))
    assert np.all(band > 0.0)
    assert np.all(band <= pixel_bolo * (1.0 + 1e-12))


def test_line_band_map_selects_redshift_window():
    redshifts = np.array(
        [
            [0.60, 0.70, 0.80],
            [0.90, 1.00, 1.10],
            [1.15, 1.20, 1.30],
        ]
    )
    hit_map = _synthetic_hit_map(size=3, redshifts=redshifts, fov=pi / 6)
    band = energy_band_map(hit_map, 5.5, 6.6, kind="line", rest_energy=FE_KA_REST_KEV)
    observed = redshifts * FE_KA_REST_KEV
    inside = (observed >= 5.5) & (observed <= 6.6)
    intensity = line_bolometric_intensity(hit_map)
    assert np.all(band[~inside] == 0.0)
    assert band[inside] == pytest.approx(intensity[inside] * hit_map.delta_omega[inside])
    assert np.sum(band) > 0.0


def test_out_of_range_line_centres_are_excluded_from_spectrum():
    hit_map = _synthetic_hit_map(size=3, redshifts=np.ones((3, 3)), fov=pi / 6)
    energy = np.linspace(1.0, 2.0, 51)
    raw = line_spectrum(hit_map, energy, rest_energy=FE_KA_REST_KEV, smoothing_sigma=0.0)
    smooth = line_spectrum(hit_map, energy, rest_energy=FE_KA_REST_KEV, smoothing_sigma=0.05)
    assert np.all(raw.energy_flux == 0.0)
    assert np.all(raw.photon_flux == 0.0)
    assert raw.integrated_energy_flux == 0.0
    assert np.all(smooth.energy_flux == 0.0)
    assert np.all(smooth.photon_flux == 0.0)
    assert smooth.integrated_energy_flux == 0.0
    band = energy_band_map(hit_map, 1.0, 2.0, kind="line", rest_energy=FE_KA_REST_KEV)
    assert np.all(band == 0.0)


def test_partial_range_spectrum_matches_energy_band_map():
    redshifts = np.array(
        [
            [0.60, 0.70, 0.80],
            [0.90, 1.00, 1.10],
            [1.15, 1.20, 1.30],
        ]
    )
    hit_map = _synthetic_hit_map(size=3, redshifts=redshifts, fov=pi / 6)
    energy_min, energy_max = 5.5, 6.6
    band = energy_band_map(
        hit_map, energy_min, energy_max, kind="line", rest_energy=FE_KA_REST_KEV
    )
    energy = np.linspace(energy_min, energy_max, 221)
    raw = line_spectrum(hit_map, energy, rest_energy=FE_KA_REST_KEV, smoothing_sigma=0.0)
    smooth = line_spectrum(hit_map, energy, rest_energy=FE_KA_REST_KEV, smoothing_sigma=0.04)
    band_flux = float(np.sum(band))
    observed = redshifts * FE_KA_REST_KEV
    assert band_flux > 0.0
    assert np.any((observed < energy_min) | (observed > energy_max))
    assert raw.integrated_energy_flux == pytest.approx(band_flux, rel=1e-12, abs=1e-14)
    assert smooth.integrated_energy_flux == pytest.approx(band_flux, rel=1e-12, abs=1e-14)
    # Lines below the partial grid must not pile onto the left endpoint.
    left_only = line_spectrum(
        _synthetic_hit_map(size=3, redshifts=np.full((3, 3), 0.60), fov=pi / 6),
        energy,
        rest_energy=FE_KA_REST_KEV,
    )
    assert np.all(left_only.energy_flux == 0.0)
    right_only = line_spectrum(
        _synthetic_hit_map(size=3, redshifts=np.full((3, 3), 1.30), fov=pi / 6),
        energy,
        rest_energy=FE_KA_REST_KEV,
    )
    assert np.all(right_only.energy_flux == 0.0)


def test_isotropic_and_limb_darkened_line_profiles_differ():
    mus = np.linspace(0.15, 0.95, 36).reshape(6, 6)
    redshifts = np.linspace(0.6, 1.2, 36).reshape(6, 6)
    hit_map = _synthetic_hit_map(redshifts=redshifts, mus=mus)
    energy = np.linspace(3.5, 8.0, 451)
    isotropic = line_spectrum(hit_map, energy, angular_law="isotropic", smoothing_sigma=0.04)
    darkened = line_spectrum(hit_map, energy, angular_law="limb_darkened", smoothing_sigma=0.04)
    assert angular_emission_factor(0.2, "isotropic") == pytest.approx(1.0)
    assert angular_emission_factor(0.2, "limb_darkened") == pytest.approx(1.0 + 2.06 * 0.2)
    assert isotropic.integrated_energy_flux != pytest.approx(darkened.integrated_energy_flux, rel=1e-3)
    iso_peak = isotropic.energy[np.argmax(isotropic.energy_flux)]
    dark_peak = darkened.energy[np.argmax(darkened.energy_flux)]
    assert iso_peak > 0.0 and dark_peak > 0.0


def _with_hit_map(hit_map, *, hit=None, delta_omega=None):
    return DiscHitMap(
        hit_map.hit if hit is None else hit,
        hit_map.r,
        hit_map.phi,
        hit_map.g,
        hit_map.mu_em,
        hit_map.order,
        hit_map.x,
        hit_map.y,
        hit_map.delta_omega if delta_omega is None else delta_omega,
        hit_map.fov,
    )


def test_smoothing_preserves_component_flux_and_linearity():
    energy = np.linspace(1.0, 10.0, 901)
    assert energy[1] - energy[0] == pytest.approx(0.01)
    size = 4
    redshifts = np.full((size, size), 1.0 / FE_KA_REST_KEV)
    redshifts[:, size // 2 :] = 1.0
    combined = _synthetic_hit_map(size=size, redshifts=redshifts, fov=pi / 6)
    left = np.isclose(combined.g * FE_KA_REST_KEV, 1.0)
    right = ~left
    omega = combined.delta_omega.copy()
    left_flux = line_spectrum(
        _with_hit_map(combined, hit=left), energy, smoothing_sigma=0.0
    ).integrated_energy_flux
    right_flux = line_spectrum(
        _with_hit_map(combined, hit=right), energy, smoothing_sigma=0.0
    ).integrated_energy_flux
    omega[left] /= left_flux
    omega[right] /= right_flux
    map_ab = _with_hit_map(combined, delta_omega=omega)
    map_a = _with_hit_map(combined, hit=left, delta_omega=omega)
    map_b = _with_hit_map(combined, hit=right, delta_omega=omega)
    raw_a = line_spectrum(map_a, energy, smoothing_sigma=0.0)
    raw_b = line_spectrum(map_b, energy, smoothing_sigma=0.0)
    smooth_a = line_spectrum(map_a, energy, smoothing_sigma=0.2)
    smooth_b = line_spectrum(map_b, energy, smoothing_sigma=0.2)
    smooth_ab = line_spectrum(map_ab, energy, smoothing_sigma=0.2)
    assert raw_a.integrated_energy_flux == pytest.approx(1.0, rel=1e-12, abs=1e-14)
    assert raw_b.integrated_energy_flux == pytest.approx(1.0, rel=1e-12, abs=1e-14)
    assert smooth_a.integrated_energy_flux == pytest.approx(1.0, rel=1e-12, abs=1e-14)
    assert smooth_b.integrated_energy_flux == pytest.approx(1.0, rel=1e-12, abs=1e-14)
    assert smooth_ab.energy_flux == pytest.approx(
        smooth_a.energy_flux + smooth_b.energy_flux, rel=1e-12, abs=1e-14
    )
    assert smooth_ab.integrated_energy_flux == pytest.approx(2.0, rel=1e-12, abs=1e-14)


def test_smoothing_suppresses_blue_horn_comb_aliasing():
    size = 8
    redshifts = np.full((size, size), 0.82)
    redshifts[2:6, 5:] = 1.18
    redshifts[3, 6] = 1.181
    redshifts[4, 6] = 1.182
    hit_map = _synthetic_hit_map(size=size, redshifts=redshifts, fov=pi / 4)
    coarse = np.linspace(4.8, 8.0, 65)
    raw = line_spectrum(hit_map, coarse, smoothing_sigma=0.0)
    smooth = line_spectrum(hit_map, coarse, smoothing_sigma=0.05)
    blue = coarse > 7.3
    raw_comb = np.max(np.abs(np.diff(raw.energy_flux[blue])))
    smooth_comb = np.max(np.abs(np.diff(smooth.energy_flux[blue])))
    assert raw_comb > 3.0 * smooth_comb
    fine = np.linspace(4.8, 8.0, 257)
    fine_smooth = line_spectrum(hit_map, fine, smoothing_sigma=0.05)
    coarse_peak = coarse[np.argmax(smooth.energy_flux)]
    fine_peak = fine[np.argmax(fine_smooth.energy_flux)]
    assert coarse_peak == pytest.approx(fine_peak, abs=0.08)
    assert smooth.integrated_energy_flux == pytest.approx(raw.integrated_energy_flux, rel=1e-12)


@pytest.fixture(scope="module")
def schwarzschild_moderate_image():
    disc = ThinDisc(1.0, 0.0, 18.0)
    return disc, trace_disc_image(_camera(0.0, 35.0), disc, 7, 7, pi / 3.2, rtol=RTOL, atol=ATOL)


@pytest.fixture(scope="module")
def schwarzschild_inclined_image():
    disc = ThinDisc(1.0, 0.0, 18.0)
    return disc, trace_disc_image(_camera(0.0, 70.0), disc, 7, 7, pi / 3.2, rtol=RTOL, atol=ATOL)


@pytest.fixture(scope="module")
def kerr_inclined_image():
    disc = ThinDisc(1.0, 0.998, 18.0)
    return disc, trace_disc_image(_camera(0.998, 70.0), disc, 7, 7, pi / 3.2, rtol=RTOL, atol=ATOL)


def test_traced_line_spectrum_matches_literature_trends(
    schwarzschild_moderate_image,
    schwarzschild_inclined_image,
    kerr_inclined_image,
):
    energy = np.linspace(2.2, 9.4, 721)
    profiles = {}
    for name, (_disc, hit_map) in {
        "moderate": schwarzschild_moderate_image,
        "inclined": schwarzschild_inclined_image,
        "kerr": kerr_inclined_image,
    }.items():
        assert np.any(hit_map.hit)
        g_min = float(np.min(hit_map.g[hit_map.hit]))
        g_max = float(np.max(hit_map.g[hit_map.hit]))
        spectrum = line_spectrum(
            hit_map, energy, q=3.0, angular_law="limb_darkened", smoothing_sigma=0.05
        )
        red_cut = g_min * FE_KA_REST_KEV
        blue_cut = g_max * FE_KA_REST_KEV
        below = energy < red_cut - 0.20
        above = energy > blue_cut + 0.20
        near_red = (energy >= red_cut - 0.05) & (energy <= red_cut + 0.35)
        near_blue = (energy >= blue_cut - 0.35) & (energy <= blue_cut + 0.05)
        profiles[name] = {
            "g_min": g_min,
            "g_max": g_max,
            "peak": float(energy[np.argmax(spectrum.energy_flux)]),
            "spectrum": spectrum,
            "map": hit_map,
        }
        assert below.any() and above.any()
        assert np.max(spectrum.energy_flux[below]) < 1.0e-3 * np.max(spectrum.energy_flux)
        assert np.max(spectrum.energy_flux[above]) < 1.0e-3 * np.max(spectrum.energy_flux)
        assert np.max(spectrum.energy_flux[near_red]) > 0.0
        assert np.max(spectrum.energy_flux[near_blue]) > 0.0

    # Coarse 7² maps need not sample the innermost Kerr annulus. Targeted
    # pinhole rays recover the literature spin and inclination trends.
    moderate_blue = _pixel_hit(0.0, 35.0, -0.15, 0.0, ThinDisc(1.0, 0.0, 18.0))
    inclined_blue = _pixel_hit(0.0, 70.0, -0.15, 0.0, ThinDisc(1.0, 0.0, 18.0))
    assert moderate_blue.hit and inclined_blue.hit
    assert inclined_blue.g > moderate_blue.g
    schwarzschild_red = _pixel_hit(0.0, 70.0, 0.15, 0.0, ThinDisc(1.0, 0.0, 18.0))
    kerr_red = _pixel_hit(0.998, 70.0, 0.08, 0.0, ThinDisc(1.0, 0.998, 18.0))
    assert schwarzschild_red.hit and kerr_red.hit
    assert kerr_red.r < schwarzschild_red.r
    assert kerr_red.g < schwarzschild_red.g
    assert kerr_red.g * FE_KA_REST_KEV < schwarzschild_red.g * FE_KA_REST_KEV


def test_traced_image_flux_conservation(schwarzschild_inclined_image):
    _disc, hit_map = schwarzschild_inclined_image
    intensity = line_bolometric_intensity(hit_map, q=3.0, angular_law="isotropic")
    image_flux = observed_flux(intensity, hit_map.delta_omega)
    energy = np.linspace(2.5, 9.0, 651)
    spectrum = line_spectrum(hit_map, energy, q=3.0, angular_law="isotropic")
    assert image_flux > 0.0
    assert spectrum.integrated_energy_flux == pytest.approx(image_flux, rel=1e-10)


def test_flux_domain_errors():
    with pytest.raises(ValueError, match="a_star"):
        radiative_flux(1.0, 1.0, 10.0)
    with pytest.raises(ValueError, match="mass"):
        radiative_flux(0.0, 0.0, 10.0)
    with pytest.raises(ValueError, match="positive radius"):
        radiative_flux(1.0, 0.0, -1.0)
    with pytest.raises(ValueError, match="angular law"):
        angular_emission_factor(0.5, "invalid")
