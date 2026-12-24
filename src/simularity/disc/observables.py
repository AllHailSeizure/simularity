"""Relativistic intensity transport and spectral observables.

Hit maps follow the record ``(hit, r, phi, g, mu_em, order)``. Image
coordinates are the Boyer–Lindquist pinhole pair ``(x, y)`` from ``pinhole_xy``.
Pixel solid angles use the true pinhole measure

    ΔΩ_ij = Δx Δy / (1 + x^2 + y^2)^{3/2},

not equal image-plane area. Specific intensity obeys Liouville transport
``I_{ν,obs} = g^3 I_{ν,emit}`` and ``I_obs = g^4 I_emit``. Line spectra
export both specific energy flux ``F(E)`` and photon-count flux
``N(E) = F(E) / E``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.bl.geodesic.camera import pinhole_xy
from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
from simularity.ks.backend import BACKEND_CPP, default_workers, native_module, native_observer, require_backend
from simularity.ks.camera import pinhole_view
from simularity.disc.disc import ThinDisc
from simularity.disc.flux import effective_temperature, radiative_flux
from simularity.disc.trace import as_cartesian_observer, trace_disc_hit

FE_KA_REST_KEV = 6.4
LAOR_LIMB_DARKENING = 2.06
_PLANCK_WIEN_SWITCH = 80.0
# float64 exp(-x) underflows near x ≈ 745. Zero the occupation once the
# Wien factor is already far below any representable spectral contribution.
_PLANCK_WIEN_CUTOFF = 700.0
# ∫_0^∞ x^3 / (e^x - 1) dx = π^4 / 15.
_PLANCK_X_INTEGRAL = math.pi ** 4 / 15.0
_PLANCK_CUMULATIVE_SWITCH = 2.0
_PLANCK_NARROW_WIDTH = 1.0
_PLANCK_GL_NODES, _PLANCK_GL_WEIGHTS = np.polynomial.legendre.leggauss(64)


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("observable parameters must be finite")


def pixel_solid_angle(x, y, dx: float, dy: float):
    """Pinhole pixel solid angle ``Δx Δy / (1 + x^2 + y^2)^{3/2}``."""
    _finite(dx, dy)
    if dx <= 0.0 or dy <= 0.0:
        raise ValueError("pixel sizes must be positive")
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    return dx * dy / np.power(1.0 + x_arr * x_arr + y_arr * y_arr, 1.5)


def pinhole_spacing(width: int, fov: float) -> tuple[float, float]:
    """Pixel widths ``(Δx, Δy)`` matching ``simularity.bl.geodesic.camera.pinhole_xy``."""
    if width < 1:
        raise ValueError("expected a positive image width")
    _finite(fov)
    if not 0.0 < fov < math.pi:
        raise ValueError("expected 0 < fov < pi")
    half = math.tan(0.5 * fov)
    spacing = 2.0 * half / width
    return spacing, spacing


def pinhole_grid(
    width: int,
    height: int,
    fov: float,
    *,
    pixel_shift: tuple[float, float] = (0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(x, y, ΔΩ)`` on the Boyer–Lindquist pinhole lattice, shape ``(height, width)``.

    ``pixel_shift`` offsets every pixel centre by a fraction of the pixel
    spacing ``(Δx, Δy)``. The default ``(0, 0)`` is the standard lattice.
    """
    if height < 1:
        raise ValueError("expected a positive image height")
    dx, dy = pinhole_spacing(width, fov)
    shift_x, shift_y = (float(pixel_shift[0]), float(pixel_shift[1]))
    _finite(shift_x, shift_y)
    xs = np.empty((height, width), dtype=float)
    ys = np.empty((height, width), dtype=float)
    for j, i in np.ndindex(height, width):
        x, y = pinhole_xy(i, j, width, height, fov)
        xs[j, i] = x + shift_x * dx
        ys[j, i] = y + shift_y * dy
    return xs, ys, pixel_solid_angle(xs, ys, dx, dy)


def liouville_specific_intensity(g, intensity_emit):
    """Observed specific intensity ``I_{ν,obs} = g^3 I_{ν,emit}``."""
    g_arr = np.asarray(g, dtype=float)
    emit = np.asarray(intensity_emit, dtype=float)
    return np.power(g_arr, 3) * emit


def liouville_bolometric_intensity(g, intensity_emit):
    """Observed bolometric intensity ``I_obs = g^4 I_emit``."""
    g_arr = np.asarray(g, dtype=float)
    emit = np.asarray(intensity_emit, dtype=float)
    return np.power(g_arr, 4) * emit


def angular_emission_factor(mu_em, law: str = "isotropic") -> np.ndarray:
    """Rest-frame angular factor ``f(μ_em)``.

    ``isotropic`` returns ``1``. ``limb_darkened`` returns Laor's
    ``1 + 2.06 μ_em``. Continuum intensities later renormalise these
    factors so the hemispheric flux remains ``F(r)``.
    """
    mu = np.clip(np.asarray(mu_em, dtype=float), 0.0, 1.0)
    if law == "isotropic":
        return np.ones_like(mu)
    if law == "limb_darkened":
        return 1.0 + LAOR_LIMB_DARKENING * mu
    raise ValueError("angular law must be 'isotropic' or 'limb_darkened'")


def _hemisphere_intensity_norm(law: str) -> float:
    """``2 ∫_0^1 f(μ) μ dμ``, equal to 1 for isotropic emission."""
    if law == "isotropic":
        return 1.0
    if law == "limb_darkened":
        return 2.0 * (0.5 + LAOR_LIMB_DARKENING / 3.0)
    raise ValueError("angular law must be 'isotropic' or 'limb_darkened'")


def line_emissivity(r, q: float = 3.0):
    """Power-law rest-frame line emissivity ``ε(r) ~ r^{-q}``."""
    _finite(q)
    radius = np.asarray(r, dtype=float)
    if np.any(radius <= 0.0):
        raise ValueError("line emissivity requires positive radius")
    return np.power(radius, -q)


def planck_energy_shape(energy, temperature):
    """Un-normalised Planck shape ``E^3 / (exp(E/T) - 1)`` with ``k = 1``.

    Moderate ``x = E/T`` uses ``1 / expm1(x)``. The Wien tail uses
    ``exp(-x) / (1 - exp(-x))``, or zero once ``x`` is large enough that
    the exponential underflows, so the spectrum decays instead of
    overflowing or growing as ``E^3``.
    """
    energy_arr = np.asarray(energy, dtype=float)
    temp = np.asarray(temperature, dtype=float)
    energy_b, temp_b = np.broadcast_arrays(energy_arr, temp)
    out = np.zeros(energy_b.shape, dtype=float)
    valid = (temp_b > 0.0) & (energy_b > 0.0)
    if not np.any(valid):
        return out
    scaled = np.zeros_like(out)
    np.divide(energy_b, temp_b, out=scaled, where=valid)

    occupation_inv = np.zeros_like(out)
    moderate = valid & (scaled <= _PLANCK_WIEN_SWITCH)
    occupation = np.zeros_like(out)
    np.expm1(scaled, out=occupation, where=moderate)
    np.divide(1.0, occupation, out=occupation_inv, where=moderate & (occupation > 0.0))

    tail = valid & (scaled > _PLANCK_WIEN_SWITCH) & (scaled < _PLANCK_WIEN_CUTOFF)
    decay = np.zeros_like(out)
    np.exp(-scaled, out=decay, where=tail)
    np.divide(decay, 1.0 - decay, out=occupation_inv, where=tail)

    cube = np.zeros_like(out)
    np.power(energy_b, 3.0, out=cube, where=valid & (scaled < _PLANCK_WIEN_CUTOFF))
    np.multiply(cube, occupation_inv, out=out, where=valid)
    return out


def _planck_x_shape(x):
    """Dimensionless Planck shape ``x^3 / (e^x - 1)``."""
    scaled = np.asarray(x, dtype=float)
    out = np.zeros_like(scaled, dtype=float)
    valid = (scaled > 0.0) & (scaled < _PLANCK_WIEN_CUTOFF)
    if not np.any(valid):
        return out
    values = scaled[valid]
    occupation_inv = np.empty_like(values)
    moderate = values <= _PLANCK_WIEN_SWITCH
    occupation_inv[moderate] = 1.0 / np.expm1(values[moderate])
    decay = np.exp(-values[~moderate])
    occupation_inv[~moderate] = decay / (1.0 - decay)
    out[valid] = np.power(values, 3) * occupation_inv
    return out


def _planck_tail_integral(x: float) -> float:
    """``∫_x^∞ t^3 / (e^t - 1) dt`` from the Bose–Einstein series."""
    if x <= 0.0:
        return _PLANCK_X_INTEGRAL
    if x >= _PLANCK_WIEN_CUTOFF:
        return 0.0
    total = 0.0
    n = 1
    while n <= 256:
        nx = n * x
        if nx >= 745.0:
            break
        inv_n = 1.0 / n
        term = math.exp(-nx) * (
            x ** 3 * inv_n
            + 3.0 * x ** 2 * inv_n ** 2
            + 6.0 * x * inv_n ** 3
            + 6.0 * inv_n ** 4
        )
        total += term
        if n > 4 and term <= 1.0e-18 * max(total, 1.0e-30):
            break
        n += 1
    return total


def _planck_interval_integral(lo: float, hi: float) -> float:
    """``∫_lo^hi t^3 / (e^t - 1) dt`` by Gauss–Legendre quadrature."""
    if not hi > lo:
        return 0.0
    mid = 0.5 * (hi + lo)
    half = 0.5 * (hi - lo)
    nodes = mid + half * _PLANCK_GL_NODES
    return half * float(np.dot(_PLANCK_GL_WEIGHTS, _planck_x_shape(nodes)))


def _planck_low_integral(x: float) -> float:
    """``∫_0^x t^3 / (e^t - 1) dt`` by Gauss–Legendre quadrature."""
    if x <= 0.0:
        return 0.0
    return _planck_interval_integral(0.0, x)


def _planck_cumulative(x: float) -> float:
    """``∫_0^x t^3 / (e^t - 1) dt``."""
    if x <= 0.0:
        return 0.0
    if x >= _PLANCK_WIEN_CUTOFF:
        return _PLANCK_X_INTEGRAL
    if x < _PLANCK_CUMULATIVE_SWITCH:
        return _planck_low_integral(x)
    return _PLANCK_X_INTEGRAL - _planck_tail_integral(x)


def planck_band_fraction(x_min: float, x_max: float) -> float:
    """Fraction of the bolometric Planck integral inside ``[x_min, x_max]``."""
    _finite(x_min, x_max)
    lo = max(float(x_min), 0.0)
    hi = min(float(x_max), _PLANCK_WIEN_CUTOFF)
    if not hi > lo:
        return 0.0
    if hi - lo <= _PLANCK_NARROW_WIDTH:
        # A narrow interval, including a short Wien-tail slice, is integrated
        # directly so subtracting two nearly equal tail values cannot cancel.
        integral = _planck_interval_integral(lo, hi)
    elif lo >= _PLANCK_CUMULATIVE_SWITCH:
        # Both bounds sit in the Wien tail, where the cumulative integrals
        # have already rounded to the bolometric total. Subtract the tails
        # directly so a representable band fraction is not cancelled away.
        integral = _planck_tail_integral(lo) - _planck_tail_integral(hi)
    else:
        integral = _planck_cumulative(hi) - _planck_cumulative(lo)
    fraction = integral / _PLANCK_X_INTEGRAL
    return min(max(fraction, 0.0), 1.0)


def planck_specific_intensity(energy, temperature, bolometric_intensity):
    """Blackbody ``I_E`` normalised so ``∫ I_E dE = I_bolo``."""
    temp = float(temperature)
    bolo = float(bolometric_intensity)
    energy_arr = np.asarray(energy, dtype=float)
    if temp <= 0.0 or bolo == 0.0:
        return np.zeros_like(energy_arr, dtype=float)
    norm = temp ** 4 * _PLANCK_X_INTEGRAL
    return bolo * planck_energy_shape(energy_arr, temp) / norm


@dataclass(frozen=True)
class DiscHitMap:
    """Pinhole hit map with disc hit fields and camera solid angles.

    ``g_inf`` carries the exact asymptotic Killing redshift of each hit
    (M6.1). It is ``None`` only for maps built before M6 or by hand;
    ``trace_disc_image`` always fills it. ``camera_radius`` is the
    camera's geometric Kerr radius and ``r`` is the geometric hit
    radius, both in the same length units as ``geometric_mass``.
    ``geometric_mass`` is the traced spacetime mass ``M``. The
    physical-units bridge converts with the dimensionless ratios
    ``r / M`` and ``r_o / M``. Maps cached before this field existed
    omit ``geometric_mass``; loaders treat that absence as the legacy
    ``M = 1`` convention after validating any stored mass.
    """

    hit: np.ndarray
    r: np.ndarray
    phi: np.ndarray
    g: np.ndarray
    mu_em: np.ndarray
    order: np.ndarray
    x: np.ndarray
    y: np.ndarray
    delta_omega: np.ndarray
    fov: float
    g_inf: np.ndarray | None = None
    camera_radius: float | None = None
    status: np.ndarray | None = None
    geometric_mass: float | None = None

    @property
    def shape(self) -> tuple[int, int]:
        return self.hit.shape

    def unresolved_count(self) -> int:
        """Pixels whose integration did not establish a hit or a physical miss."""
        if self.status is None:
            return 0
        resolved = np.isin(self.status, ("hit", "miss"))
        return int(np.count_nonzero(~resolved))


@dataclass(frozen=True)
class Spectrum:
    """Observed specific flux on an energy grid.

    ``energy_flux`` is ``F(E)``. ``photon_flux`` is ``N(E) = F(E) / E``.
    """

    energy: np.ndarray
    energy_flux: np.ndarray
    photon_flux: np.ndarray

    @property
    def integrated_energy_flux(self) -> float:
        return float(np.trapezoid(self.energy_flux, self.energy))


def trace_disc_image(
    observer,
    disc: ThinDisc,
    width: int,
    height: int,
    fov: float,
    *,
    yaw: float = 0.0,
    rtol: float = VALIDATION_RTOL,
    atol: float = VALIDATION_ATOL,
    handoff_r: float | None = None,
    backend: str = "python",
    workers: int | None = None,
    pixel_shift: tuple[float, float] = (0.0, 0.0),
) -> DiscHitMap:
    """Trace a pinhole image and return the disc hit arrays."""
    backend = require_backend(backend)
    camera = as_cartesian_observer(observer)
    if camera.geometry.M != disc.M:
        raise ValueError("camera and disc must share one geometric mass")
    xs, ys, omega = pinhole_grid(width, height, fov, pixel_shift=pixel_shift)
    hit = np.zeros((height, width), dtype=bool)
    radius = np.full((height, width), np.nan)
    phi = np.full((height, width), np.nan)
    redshift = np.full((height, width), np.nan)
    mu_em = np.full((height, width), np.nan)
    order = np.zeros((height, width), dtype=int)
    if backend == BACKEND_CPP:
        native = native_module()
        directions = np.empty((height * width, 3), dtype=float)
        index = 0
        for j, i in np.ndindex(height, width):
            directions[index] = pinhole_view(float(xs[j, i]), float(ys[j, i]), yaw=yaw)
            index += 1
        batch = native.trace_disc_batch(
            native_observer(camera),
            directions,
            disc.M,
            disc.a_star,
            disc.r_out,
            workers=default_workers(workers),
            rtol=rtol,
            atol=atol,
            handoff_r=handoff_r,
        )
        hit = np.asarray(batch["hit"], dtype=bool).reshape(height, width)
        radius = np.asarray(batch["r"], dtype=float).reshape(height, width)
        phi = np.asarray(batch["phi"], dtype=float).reshape(height, width)
        redshift = np.asarray(batch["g"], dtype=float).reshape(height, width)
        redshift_inf = np.asarray(batch["g_inf"], dtype=float).reshape(height, width)
        mu_em = np.asarray(batch["mu_em"], dtype=float).reshape(height, width)
        order = np.asarray(batch["order"], dtype=int).reshape(height, width)
        status = np.asarray(batch["status"], dtype="U16").reshape(height, width)
        return DiscHitMap(
            hit,
            radius,
            phi,
            redshift,
            mu_em,
            order,
            xs,
            ys,
            omega,
            float(fov),
            redshift_inf,
            float(camera.r),
            status,
            float(disc.M),
        )
    redshift_inf = np.full((height, width), np.nan)
    status = np.full((height, width), "miss", dtype="U16")
    for j, i in np.ndindex(height, width):
        record = trace_disc_hit(
            camera,
            pinhole_view(float(xs[j, i]), float(ys[j, i]), yaw=yaw),
            disc,
            rtol=rtol,
            atol=atol,
            handoff_r=handoff_r,
            backend=backend,
        )
        order[j, i] = record.order
        status[j, i] = record.status
        if not record.hit:
            continue
        hit[j, i] = True
        radius[j, i] = record.r
        phi[j, i] = record.phi
        redshift[j, i] = record.g
        redshift_inf[j, i] = record.g_inf
        mu_em[j, i] = record.mu_em
    return DiscHitMap(
        hit,
        radius,
        phi,
        redshift,
        mu_em,
        order,
        xs,
        ys,
        omega,
        float(fov),
        redshift_inf,
        float(camera.r),
        status,
        float(disc.M),
    )


def resolve_geometric_mass(hit_map: DiscHitMap) -> float:
    """Return the hit map's geometric mass, defaulting legacy maps to ``M = 1``.

    Cached maps written before ``geometric_mass`` existed were traced at
    unit geometric mass. A missing field therefore means ``M = 1``. Any
    stored mass must be finite and positive.
    """
    if hit_map.geometric_mass is None:
        return 1.0
    mass = float(hit_map.geometric_mass)
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError("hit map geometric mass must be positive")
    return mass


def _require_hit_map(hit_map: DiscHitMap) -> None:
    shape = hit_map.hit.shape
    for name in ("r", "phi", "g", "mu_em", "order", "x", "y", "delta_omega"):
        if getattr(hit_map, name).shape != shape:
            raise ValueError("hit-map arrays must share one image shape")
    if hit_map.g_inf is not None and hit_map.g_inf.shape != shape:
        raise ValueError("hit-map arrays must share one image shape")
    if hit_map.status is not None and hit_map.status.shape != shape:
        raise ValueError("hit-map arrays must share one image shape")


def require_resolved_hit_map(hit_map: DiscHitMap) -> None:
    """Refuse a map that still contains unresolved disc integrations."""
    _require_hit_map(hit_map)
    unresolved = hit_map.unresolved_count()
    if unresolved:
        raise RuntimeError(
            f"disc hit map has {unresolved} unresolved pixels; refusing to use an incomplete map"
        )


def continuum_bolometric_intensity(
    hit_map: DiscHitMap,
    disc: ThinDisc,
    *,
    mdot: float = 1.0,
    angular_law: str = "isotropic",
) -> np.ndarray:
    """Observed bolometric continuum intensity ``g^4 I_emit``."""
    _require_hit_map(hit_map)
    intensity = np.zeros(hit_map.shape, dtype=float)
    if not np.any(hit_map.hit):
        return intensity
    flux = np.zeros(hit_map.shape, dtype=float)
    flux[hit_map.hit] = radiative_flux(disc.M, disc.a_star, hit_map.r[hit_map.hit], mdot=mdot)
    angular = angular_emission_factor(hit_map.mu_em, angular_law)
    emit = flux / math.pi * angular / _hemisphere_intensity_norm(angular_law)
    intensity[hit_map.hit] = liouville_bolometric_intensity(hit_map.g[hit_map.hit], emit[hit_map.hit])
    return intensity


def line_bolometric_intensity(
    hit_map: DiscHitMap,
    *,
    q: float = 3.0,
    angular_law: str = "isotropic",
) -> np.ndarray:
    """Observed bolometric line intensity ``g^4 ε(r) f(μ_em)``."""
    _require_hit_map(hit_map)
    intensity = np.zeros(hit_map.shape, dtype=float)
    if not np.any(hit_map.hit):
        return intensity
    emit = line_emissivity(hit_map.r[hit_map.hit], q) * angular_emission_factor(
        hit_map.mu_em[hit_map.hit], angular_law
    )
    intensity[hit_map.hit] = liouville_bolometric_intensity(hit_map.g[hit_map.hit], emit)
    return intensity


def observed_flux(intensity, delta_omega) -> float:
    """Integrate an intensity map against the pinhole solid angle."""
    return float(np.sum(np.asarray(intensity, dtype=float) * np.asarray(delta_omega, dtype=float)))


def _energy_grid(energy) -> np.ndarray:
    grid = np.asarray(energy, dtype=float)
    if grid.ndim != 1 or grid.size < 2:
        raise ValueError("energy grid must be a one-dimensional array of length >= 2")
    if np.any(~np.isfinite(grid)) or np.any(grid <= 0.0) or np.any(np.diff(grid) <= 0.0):
        raise ValueError("energy grid must be finite, positive and strictly increasing")
    return grid


def _trapezoid_weights(energy: np.ndarray) -> np.ndarray:
    """Trapezoidal quadrature weights for a strictly increasing grid."""
    weights = np.empty_like(energy, dtype=float)
    weights[0] = 0.5 * (energy[1] - energy[0])
    weights[-1] = 0.5 * (energy[-1] - energy[-2])
    if energy.size > 2:
        weights[1:-1] = 0.5 * (energy[2:] - energy[:-2])
    return weights


def _smooth_spectrum(energy: np.ndarray, flux: np.ndarray, sigma: float) -> np.ndarray:
    """Redistribute each source node with a unit-integral Gaussian.

    The kernel centred on ``E_src`` is normalised with the grid's
    trapezoidal weights so ``∫ K(E_out; E_src) dE_out = 1``. Each source
    then contributes its integrated flux ``F(E_src) ΔE_src``, which keeps
    the smoother linear and preserves every component's integral without
    a global rescaling of the combined spectrum.
    """
    if sigma <= 0.0:
        return flux
    measure = _trapezoid_weights(energy)
    source = flux * measure
    smoothed = np.zeros_like(flux)
    for index, centre in enumerate(energy):
        weight = source[index]
        if weight == 0.0:
            continue
        kernel = np.exp(-0.5 * np.square((energy - centre) / sigma))
        norm = float(np.dot(kernel, measure))
        if norm <= 0.0:
            continue
        smoothed += weight * (kernel / norm)
    return smoothed


def _deposit_line(energy: np.ndarray, centres: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Deposit integrated line weights onto an energy grid as a density.

    Centres outside ``[energy[0], energy[-1]]`` are excluded. Each remaining
    delta is split linearly across the neighbouring nodes. Dividing by the
    trapezoidal measure of each node makes ``∫ F(E) dE`` recover the
    deposited in-range weight exactly.
    """
    density = np.zeros_like(energy)
    if centres.size == 0:
        return density
    # Drop lines outside the requested grid. Clipping those centres would
    # pile their flux onto the nearest endpoint and invent a band-edge peak.
    in_range = (centres >= energy[0]) & (centres <= energy[-1])
    centres = centres[in_range]
    weights = weights[in_range]
    if centres.size == 0:
        return density
    indexes = np.searchsorted(energy, centres, side="right") - 1
    indexes = np.clip(indexes, 0, energy.size - 2)
    left = energy[indexes]
    right = energy[indexes + 1]
    span = right - left
    frac = (centres - left) / span
    deposited = np.zeros_like(energy)
    np.add.at(deposited, indexes, weights * (1.0 - frac))
    np.add.at(deposited, indexes + 1, weights * frac)
    measure = _trapezoid_weights(energy)
    np.divide(deposited, measure, out=density, where=measure > 0.0)
    return density


def line_spectrum(
    hit_map: DiscHitMap,
    energy,
    *,
    rest_energy: float = FE_KA_REST_KEV,
    q: float = 3.0,
    angular_law: str = "isotropic",
    smoothing_sigma: float = 0.0,
) -> Spectrum:
    """Broadened line spectrum ``F(E)`` and ``N(E) = F(E)/E``.

    Each hit contributes integrated energy flux ``g^4 ε f(μ) ΔΩ`` at
    ``E = g E_rest``. Photon counts follow from ``N(E) = F(E) / E``.
    """
    _require_hit_map(hit_map)
    _finite(rest_energy, q, smoothing_sigma)
    if rest_energy <= 0.0:
        raise ValueError("rest energy must be positive")
    grid = _energy_grid(energy)
    weights = np.zeros(hit_map.shape, dtype=float)
    centres = np.zeros(hit_map.shape, dtype=float)
    if np.any(hit_map.hit):
        intensity = line_bolometric_intensity(hit_map, q=q, angular_law=angular_law)
        weights = intensity * hit_map.delta_omega
        centres = hit_map.g * rest_energy
    mask = hit_map.hit & np.isfinite(centres)
    density = _deposit_line(grid, centres[mask], weights[mask])
    density = _smooth_spectrum(grid, density, smoothing_sigma)
    photon = density / grid
    return Spectrum(grid, density, photon)


def continuum_spectrum(
    hit_map: DiscHitMap,
    disc: ThinDisc,
    energy,
    *,
    mdot: float = 1.0,
    temperature_scale: float = 1.0,
    angular_law: str = "isotropic",
) -> Spectrum:
    """Novikov–Thorne continuum ``F(E)`` and ``N(E) = F(E)/E``."""
    _require_hit_map(hit_map)
    _finite(mdot, temperature_scale)
    if temperature_scale <= 0.0:
        raise ValueError("temperature scale must be positive")
    grid = _energy_grid(energy)
    flux = np.zeros_like(grid)
    bolo = continuum_bolometric_intensity(hit_map, disc, mdot=mdot, angular_law=angular_law)
    temperature = np.zeros(hit_map.shape, dtype=float)
    if np.any(hit_map.hit):
        temperature[hit_map.hit] = temperature_scale * effective_temperature(
            disc.M, disc.a_star, hit_map.r[hit_map.hit], mdot=mdot
        )
    for j, i in np.ndindex(hit_map.shape):
        if not hit_map.hit[j, i] or bolo[j, i] == 0.0:
            continue
        g = float(hit_map.g[j, i])
        emit_bolo = bolo[j, i] / (g ** 4)
        # I_E,obs(E) = g^3 I_E,emit(E/g); bolometric normalisation uses I_emit.
        emitted = planck_specific_intensity(grid / g, float(temperature[j, i]), emit_bolo)
        flux += liouville_specific_intensity(g, emitted) * hit_map.delta_omega[j, i]
    return Spectrum(grid, flux, flux / grid)


def energy_band_map(
    hit_map: DiscHitMap,
    energy_min: float,
    energy_max: float,
    *,
    disc: ThinDisc | None = None,
    kind: str = "line",
    rest_energy: float = FE_KA_REST_KEV,
    q: float = 3.0,
    angular_law: str = "isotropic",
    mdot: float = 1.0,
    temperature_scale: float = 1.0,
    energy_samples: int = 64,
) -> np.ndarray:
    """Per-pixel observed flux contribution inside ``[E_min, E_max]``.

    Line maps keep a pixel only when ``g E_rest`` lies in the band.
    Continuum maps integrate the observed Planck intensity in the
    dimensionless variable ``x = E / (g T_emit)``.
    """
    _require_hit_map(hit_map)
    _finite(energy_min, energy_max, rest_energy, q, mdot, temperature_scale)
    if not energy_min < energy_max:
        raise ValueError("energy band requires E_min < E_max")
    if energy_min <= 0.0:
        raise ValueError("energy band requires positive energies")
    contribution = np.zeros(hit_map.shape, dtype=float)
    if kind == "line":
        if rest_energy <= 0.0:
            raise ValueError("rest energy must be positive")
        intensity = line_bolometric_intensity(hit_map, q=q, angular_law=angular_law)
        observed = hit_map.g * rest_energy
        inside = hit_map.hit & (observed >= energy_min) & (observed <= energy_max)
        contribution[inside] = intensity[inside] * hit_map.delta_omega[inside]
        return contribution
    if kind != "continuum":
        raise ValueError("band map kind must be 'line' or 'continuum'")
    if disc is None:
        raise ValueError("continuum band maps require a disc")
    if energy_samples < 8:
        raise ValueError("continuum band maps require at least 8 energy samples")
    # Continuum bands integrate in x = E / (g T); energy_samples is retained
    # for call compatibility with the earlier linear-grid API.
    bolo = continuum_bolometric_intensity(hit_map, disc, mdot=mdot, angular_law=angular_law)
    temperature = np.zeros(hit_map.shape, dtype=float)
    if np.any(hit_map.hit):
        temperature[hit_map.hit] = temperature_scale * effective_temperature(
            disc.M, disc.a_star, hit_map.r[hit_map.hit], mdot=mdot
        )
    for j, i in np.ndindex(hit_map.shape):
        if not hit_map.hit[j, i] or bolo[j, i] == 0.0:
            continue
        g = float(hit_map.g[j, i])
        temp = float(temperature[j, i])
        if g <= 0.0 or temp <= 0.0:
            continue
        fraction = planck_band_fraction(energy_min / (g * temp), energy_max / (g * temp))
        contribution[j, i] = bolo[j, i] * fraction * hit_map.delta_omega[j, i]
    return contribution


def line_redshift_range(hit_map: DiscHitMap) -> tuple[float, float]:
    """Minimum and maximum observed redshift factors on disc hits."""
    if not np.any(hit_map.hit):
        raise ValueError("hit map contains no disc hits")
    values = hit_map.g[hit_map.hit]
    return float(np.min(values)), float(np.max(values))
