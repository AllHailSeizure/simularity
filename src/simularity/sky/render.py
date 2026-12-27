"""Outer-boundary physical-sky render: Milky Way lookup, g_sky shift, star quads."""

from __future__ import annotations

import math

import numpy as np

from simularity.sky.backend import default_workers, require_backend
from simularity.sky.frames import radec_from_unit_vectors
from simularity.sky.milkyway import SkyMap
from simularity.sky.project import (
    einstein_radius,
    integrate_intensity,
    observed_omega_grid,
    project_stars_quads,
    quad_solid_angle_grid,
    unlensed_corner_sky,
    weak_field_corner_sky,
)
from simularity.sky.shift import scale_sky_xyz, star_observed_xyz


def pixel_centre_directions(corner_sky) -> np.ndarray:
    """Unit sky directions at pixel centres from a corner grid."""
    corners = np.asarray(corner_sky, dtype=float)
    if corners.ndim != 3 or corners.shape[2] != 3:
        raise ValueError("corner_sky must have shape (H+1, W+1, 3)")
    centres = 0.25 * (
        corners[:-1, :-1] + corners[:-1, 1:] + corners[1:, 1:] + corners[1:, :-1]
    )
    norms = np.linalg.norm(centres, axis=-1, keepdims=True)
    if np.any(norms <= 0.0):
        raise ValueError("pixel centre directions must be finite and nonzero")
    return centres / norms


def _weak_field_observer_basis(theta_o: float, phi_o: float) -> np.ndarray:
    # weak_field_corner_sky uses local (1, -x, y) pinhole directions.
    # flat_sky traces backward along (-e_r + x e_phi - y e_theta).
    # Map all three camera axes, not just the optical axis, to preserve roll.
    st, ct = math.sin(theta_o), math.cos(theta_o)
    sp, cp = math.sin(phi_o), math.cos(phi_o)
    return np.array(
        [
            [-st * cp, -st * sp, -ct],  # -e_r
            [sp, -cp, 0.0],           # -e_phi
            [-ct * cp, -ct * sp, st],  # -e_theta
        ],
        dtype=float,
    )


def render_physical_sky(
    size: int,
    fov: float,
    sky_map: SkyMap,
    star_vectors,
    star_flux,
    *,
    theta_o: float = 0.5 * math.pi,
    phi_o: float = 0.0,
    g_sky=1.0,
    background_teff_k=None,
    star_teff_k=5772.0,
    lens: str = "unlensed",
    mass: float = 1.0,
    distance: float = 400.0,
    backend: str | None = None,
    workers: int | None = None,
) -> dict:
    """Sample the Milky Way, apply the sky shift, and project catalog stars.

    ``lens="unlensed"`` uses flat-spacetime outer-boundary directions.
    ``lens="weak-field"`` uses the Schwarzschild source-plane map.
    """
    if size < 1:
        raise ValueError("size must be positive")
    backend = require_backend(backend)
    workers = default_workers(workers)
    if lens == "unlensed":
        corners = unlensed_corner_sky(size, fov, theta_o, phi_o)
    elif lens == "weak-field":
        if mass == 0.0:
            # Exactly recover the unlensed directions, including the
            # numerically ambiguous right ascension of a polar pixel.
            einstein_radius(mass, distance)  # still validate lens parameters
            corners = unlensed_corner_sky(size, fov, theta_o, phi_o)
        else:
            corners = weak_field_corner_sky(size, fov, mass, distance)
            corners = corners @ _weak_field_observer_basis(theta_o, phi_o)
    else:
        raise ValueError("lens must be 'unlensed' or 'weak-field'")
    centres = pixel_centre_directions(corners)
    background = sky_map.sample_xyz_vectors(centres, backend=backend, workers=workers)
    shifted = scale_sky_xyz(
        background,
        g_sky,
        background_teff_k=background_teff_k,
        backend=backend,
        workers=workers,
    )
    omega_obs = observed_omega_grid(size, fov)
    omega_src = quad_solid_angle_grid(corners, backend=backend, workers=workers)
    star_intensity = project_stars_quads(
        star_vectors,
        star_flux,
        corners,
        omega_obs,
        backend=backend,
        workers=workers,
    )
    star_xyz = np.zeros((size, size, 3), dtype=float)
    teff = np.broadcast_to(np.asarray(star_teff_k, dtype=float), (size, size))
    g_arr = np.broadcast_to(np.asarray(g_sky, dtype=float), (size, size))
    hit = star_intensity > 0.0
    if np.any(hit):
        # Convert deposited catalog intensity into CIE XYZ. The observed
        # pixel flux is intensity * omega_obs, so this preserves the lens
        # magnification already present in star_intensity.
        rows, cols = np.nonzero(hit)
        for j, i in zip(rows.tolist(), cols.tolist()):
            star_xyz[j, i] = star_observed_xyz(
                float(teff[j, i]),
                float(g_arr[j, i]),
                flux=float(star_intensity[j, i] * omega_obs[j, i]),
                delta_omega_sr=float(omega_obs[j, i]),
                backend=backend,
            )
    radiance = shifted + star_xyz
    ra, dec = radec_from_unit_vectors(centres)
    peak = np.unravel_index(int(np.argmax(star_intensity)), star_intensity.shape)
    return {
        "size": int(size),
        "fov": float(fov),
        "backend": backend,
        "workers": workers,
        "lens": lens,
        "corner_sky": corners,
        "centre_sky": centres,
        "ra_deg": ra,
        "dec_deg": dec,
        "background_xyz": shifted,
        "star_intensity": star_intensity,
        "star_xyz": star_xyz,
        "radiance_xyz": radiance,
        "observed_omega": omega_obs,
        "source_omega": omega_src,
        "integrated_star_flux": integrate_intensity(star_intensity, omega_obs),
        "peak_star_pixel": (int(peak[0]), int(peak[1])),
        "peak_star_radec_deg": (float(ra[peak]), float(dec[peak])),
    }
