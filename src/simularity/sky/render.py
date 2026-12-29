"""Outer-boundary physical-sky render: Milky Way lookup, g_sky shift, star quads."""

from __future__ import annotations

import math
from numbers import Real

import numpy as np

from simularity.sky.backend import default_workers, require_backend
from simularity.sky.frames import radec_from_unit_vectors
from simularity.sky.milkyway import SkyMap
from simularity.sky.project import (
    einstein_radius,
    integrate_intensity,
    observed_omega_grid,
    project_stars_quads,
    project_weak_field_stars,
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
    ``lens="weak-field"`` uses the Schwarzschild angular lens map, with
    explicit two-branch stellar image roots in the forward source hemisphere.
    Exactly aligned nonzero point sources require a finite-source model.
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
    omega_obs = observed_omega_grid(size, fov, backend=backend, workers=workers)
    omega_src = quad_solid_angle_grid(corners, backend=backend, workers=workers)
    if lens == "weak-field" and mass != 0.:
        # Transform the source catalog into the local +x optical-axis frame.
        # Point roots are independent of any sampled corner-map singularity.
        local_stars = np.asarray(star_vectors, dtype=float).reshape(-1, 3) @ _weak_field_observer_basis(theta_o, phi_o).T
        star_intensity = project_weak_field_stars(local_stars, star_flux, omega_obs, fov, mass, distance)
    else:
        star_intensity = project_stars_quads(
            star_vectors, star_flux, corners, omega_obs, backend=backend, workers=workers,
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


def render_traced_sky(
    observer,
    size: int,
    fov: float,
    sky_map: SkyMap,
    star_vectors,
    star_flux,
    *,
    outward: bool = False,
    yaw: float = 0.0,
    background_teff_k=None,
    star_teff_k=5772.0,
    star_temperatures_k=None,
    max_refinement_depth: int = 0,
    refinement_distortion: float = .15,
    refinement_jacobian_rtol: float | None = None,
    refinement_ray_budget: int = 2000000,
    image_root_ray_budget: int = 0,
    image_root_residual_tol: float = 1e-8,
    image_root_jacobian_rtol: float = .005,
    rtol: float | None = None,
    atol: float | None = None,
    backend: str | None = None,
    workers: int | None = None,
) -> dict:
    """Trace sky centre and corner rays using the actual finite observer.

    Image row zero is the top, consistent with the Cartesian renderer.
    Escaped centre rays sample the asymptotic sky and their own Killing-energy
    frequency factor. Captured or unresolved rays are not sampled. Star
    deposition uses only escaped, regular source quads, preserving their
    solid-angle Jacobians. Mixed, folded, and underresolved quads are exposed
    by `star_valid`; they need further spatial refinement, not an invented
    direction or a background sample. Stellar colour uses the supplied scalar
    or pixel-temperature model by default. Supply star_temperatures_k (one
    entry per catalog star) for independent spectral composition, and
    max_refinement_depth > 0 to adaptively subdivide mixed/distorted cells.
    Set refinement_jacobian_rtol to a positive relative spread threshold
    to also refine locally variable triangle-average magnifications.
    This estimates variation, not a guaranteed point-source error bound.
    The adaptive result exposes raw per-catalog-star flux/image count;
    compare these against independent references and successive refinements.
    A positive image_root_ray_budget additionally verifies selected image
    roots by actual rays and centered local Jacobians. The separate budget
    is reserved in bounded batches, ordered by an estimated flux-variation
    proxy; unused completed-batch reservation is returned to the budget.
    Unattempted images retain the geometric approximation; attempted
    failures are omitted and explicitly reported, never called verified.
    Verified image records include continuous pixel-edge x/y coordinates,
    parity, magnification, g, angular residual, derivative disagreement and
    raw magnified catalog flux for independent per-image comparisons.
    Refinement is confined to local seeds from geometrically accepted
    triangles, with actual residual, parity and two-scale Jacobian checks.
    The adaptive path reports resolved, captured and unresolved subpixel
    solid angles; unresolved area is not silently counted as zero flux.
    In adaptive mode star_valid marks wholly resolved escaped parent pixels;
    partially resolved pixels can carry stellar radiance. Background remains
    a centre-ray sample, and the reconstructed Planck stellar spectra use
    5772 K for invalid or absent catalog temperatures.
    """
    from simularity.bl.geodesic.settings import VALIDATION_ATOL, VALIDATION_RTOL
    from simularity.ks.backend import trace_batch
    from simularity.ks.camera import pinhole_view
    from simularity.sky.frames import bl_sky_to_icrs
    from simularity.sky.project import point_in_spherical_quad

    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size < 1 or not 0 < fov < math.pi:
        raise ValueError("expected positive integer size and 0 < fov < pi")
    if (isinstance(max_refinement_depth, bool) or not isinstance(max_refinement_depth, (int, np.integer))
            or not 0 <= max_refinement_depth <= 12):
        raise ValueError("max_refinement_depth must be an integer in [0, 12]")
    if not np.isfinite(refinement_distortion) or not 0 < refinement_distortion < 1:
        raise ValueError("refinement_distortion must be in (0, 1)")
    if refinement_jacobian_rtol is not None and (
            isinstance(refinement_jacobian_rtol,(bool,np.bool_)) or not isinstance(refinement_jacobian_rtol,Real)
            or not np.isfinite(refinement_jacobian_rtol) or refinement_jacobian_rtol<=0):
        raise ValueError("refinement_jacobian_rtol must be positive and finite or None")
    if (isinstance(image_root_ray_budget,(bool,np.bool_)) or not isinstance(image_root_ray_budget,(int,np.integer))
            or image_root_ray_budget<0):
        raise ValueError("image_root_ray_budget must be a nonnegative integer")
    for name,value in (("image_root_residual_tol",image_root_residual_tol),
                       ("image_root_jacobian_rtol",image_root_jacobian_rtol)):
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,Real) or not np.isfinite(value) or value<=0:
            raise ValueError(f"{name} must be positive and finite")
    adaptive = (max_refinement_depth > 0 or star_temperatures_k is not None
                or refinement_jacobian_rtol is not None or image_root_ray_budget>0)
    if adaptive and (isinstance(refinement_ray_budget, bool) or not isinstance(refinement_ray_budget, (int, np.integer))
            or refinement_ray_budget < size*size+(size+1)**2):
        raise ValueError("refinement_ray_budget must accommodate the base ray grid")
    if adaptive:
        flux_shape = np.asarray(star_flux).shape
        if star_temperatures_k is None:
            if np.ndim(star_teff_k) != 0:
                raise ValueError("adaptive projection requires scalar star_teff_k or per-star star_temperatures_k")
            temperatures = np.full(np.asarray(star_flux).size, star_teff_k, dtype=float)
        else:
            temperatures = np.asarray(star_temperatures_k, dtype=float)
            if temperatures.shape != flux_shape or temperatures.ndim != 1:
                raise ValueError("star_temperatures_k must match the 1-D star_flux array")
    backend = require_backend(backend)
    workers = default_workers(workers)
    half = math.tan(0.5 * fov)
    edges = np.linspace(-half, half, size + 1)
    mids = (edges[:-1] + edges[1:]) * 0.5

    def local_grid(values):
        return np.asarray([pinhole_view(x, y, outward=outward, yaw=yaw)
                           for y in values[::-1] for x in values])

    centres_local = local_grid(mids)
    corners_local = local_grid(edges)
    directions = np.concatenate((centres_local, corners_local), axis=0)
    batch = trace_batch(observer, directions, backend=backend, workers=workers,
                        rtol=VALIDATION_RTOL if rtol is None else rtol,
                        atol=VALIDATION_ATOL if atol is None else atol)
    theta, phi = np.asarray(batch["theta"]), np.asarray(batch["phi"])
    energy = np.asarray(batch["E"])
    classes = np.asarray(batch["ray_class"], dtype="U10").copy()
    valid = ((classes == "escaped") & np.isfinite(theta) & np.isfinite(phi)
             & np.isfinite(energy) & (energy > 0))
    # The native tracer may supply a failure string even on a nominal escape.
    failed = np.asarray([bool(item) for item in batch.get("failure", [None] * len(classes))])
    valid &= ~failed
    classes[(classes == "escaped") & ~valid] = "unresolved"
    sky = np.full((len(directions), 3), np.nan)
    sky[valid] = bl_sky_to_icrs(theta[valid], phi[valid])
    shift = np.full(len(directions), np.nan)
    shift[valid] = 1.0 / energy[valid]
    n = size * size
    centre_sky = sky[:n].reshape(size, size, 3)
    corner_sky = sky[n:].reshape(size + 1, size + 1, 3)
    centre_valid = valid[:n].reshape(size, size)
    corner_valid = valid[n:].reshape(size + 1, size + 1)
    g = shift[:n].reshape(size, size)
    star_valid = (centre_valid & corner_valid[:-1, :-1] & corner_valid[:-1, 1:]
                  & corner_valid[1:, :-1] & corner_valid[1:, 1:])
    # Reject locally folded source quads or those that do not contain the
    # independently traced centre. Do not assign a large arbitrary flux to
    # a centre/corner interpolation failure near the critical curve.
    for j, i in zip(*np.nonzero(star_valid)):
        quad = np.array([corner_sky[j, i], corner_sky[j, i + 1],
                         corner_sky[j + 1, i + 1], corner_sky[j + 1, i]])
        signed = [float(np.dot(quad[k], np.cross(quad[(k+1)%4], quad[(k+2)%4]))) for k in range(4)]
        if min(signed) < 0 < max(signed) or not point_in_spherical_quad(centre_sky[j, i], quad):
            star_valid[j, i] = False

    omega_obs = quad_solid_angle_grid(corners_local.reshape(size + 1, size + 1, 3),
                                     backend=backend, workers=workers)
    omega_src = quad_solid_angle_grid(corner_sky, backend=backend, workers=workers,
                                     valid_pixels=star_valid)
    star_valid &= np.isfinite(omega_src) & (omega_src > 0)
    omega_src[~star_valid] = 0.0
    star_intensity = np.zeros((size,size)) if adaptive else project_stars_quads(
        star_vectors, star_flux, corner_sky, omega_obs,
        backend=backend, workers=workers, valid_pixels=star_valid,
    )
    background = np.zeros((size, size, 3))
    if np.any(centre_valid):
        background_temperature = None if background_teff_k is None else np.broadcast_to(
            np.asarray(background_teff_k, dtype=float), (size, size))[centre_valid]
        background[centre_valid] = scale_sky_xyz(
            sky_map.sample_xyz_vectors(centre_sky[centre_valid], backend=backend, workers=workers),
            g[centre_valid], background_teff_k=background_temperature,
            backend=backend, workers=workers,
        )
    star_xyz = np.zeros((size, size, 3))
    teff = np.broadcast_to(np.asarray(star_teff_k, dtype=float), (size, size)) if not adaptive else None
    for j, i in zip(*np.nonzero(star_valid & (star_intensity > 0))):
        star_xyz[j, i] = star_observed_xyz(
            float(teff[j, i]), float(g[j, i]),
            flux=float(star_intensity[j, i] * omega_obs[j, i]),
            delta_omega_sr=float(omega_obs[j, i]), backend=backend,
        )
    adaptive_result = {}
    if adaptive:
        from simularity.sky.adaptive import Ray, adaptive_stars

        scale = 2**(max_refinement_depth+1)
        base_keys = [(i*scale+scale//2,j*scale+scale//2) for j in range(size) for i in range(size)]
        base_keys += [(i*scale,j*scale) for j in range(size+1) for i in range(size+1)]
        base = {key: Ray(directions[k], sky[k], shift[k], classes[k]) for k,key in enumerate(base_keys)}

        def trace_extra(keys, lattice_scale):
            result = {key:base[key] for key in keys if key in base}
            missing = [key for key in keys if key not in base]
            if missing:
                local = np.array([pinhole_view(-half+2*half*x/(size*lattice_scale),
                                               half-2*half*y/(size*lattice_scale),
                                               outward=outward,yaw=yaw) for x,y in missing])
                data = trace_batch(observer, local, backend=backend, workers=workers,
                                   rtol=VALIDATION_RTOL if rtol is None else rtol,
                                   atol=VALIDATION_ATOL if atol is None else atol)
                failures = data.get("failure",[None]*len(missing))
                for k,key in enumerate(missing):
                    kind = str(data["ray_class"][k])
                    t,p,e = data["theta"][k],data["phi"][k],data["E"][k]
                    valid_ray = (kind == "escaped" and not failures[k] and np.isfinite([t,p,e]).all() and e>0)
                    if kind=="escaped" and not valid_ray:
                        kind="unresolved"
                    source = bl_sky_to_icrs(t,p) if valid_ray else np.full(3,np.nan)
                    result[key]=Ray(local[k],source,1/e if valid_ray else np.nan,kind)
            return result

        adaptive_result = adaptive_stars(size,max_refinement_depth,trace_extra,
                                         star_vectors,star_flux,temperatures,omega_obs,
                                         distortion=refinement_distortion,jacobian_rtol=refinement_jacobian_rtol,backend=backend,
                                         ray_budget=refinement_ray_budget,root_ray_budget=image_root_ray_budget,
                                         root_residual_tol=image_root_residual_tol,
                                         root_jacobian_rtol=image_root_jacobian_rtol)
        star_intensity=adaptive_result["star_intensity"]
        star_xyz=adaptive_result["star_xyz"]
        omega_src=adaptive_result["source_omega"]
        star_valid=adaptive_result["star_coverage"] >= 1-1e-10
    ra, dec = radec_from_unit_vectors(centre_sky)
    return {
        "size": int(size), "fov": float(fov), "backend": backend,
        "lens": "traced", "corner_sky": corner_sky, "centre_sky": centre_sky,
        "ra_deg": ra, "dec_deg": dec, "g_sky": g,
        "ray_class": classes[:n].reshape(size, size),
        # Preserve native angles from the same centre rays rather than
        # reconstructing them from unit vectors (which loses polar azimuth).
        "theta": np.where(valid[:n], theta[:n], np.nan).reshape(size, size),
        "phi": np.where(valid[:n], phi[:n], np.nan).reshape(size, size),
        "corner_ray_class": classes[n:].reshape(size+1, size+1),
        "centre_valid": centre_valid, "star_valid": star_valid,
        "background_xyz": background, "star_intensity": star_intensity,
        "star_xyz": star_xyz, "radiance_xyz": background + star_xyz,
        "observed_omega": omega_obs, "source_omega": omega_src,
        "integrated_star_flux": integrate_intensity(star_intensity, omega_obs),
        "unresolved_star_omega": float(np.sum(omega_obs[centre_valid & ~star_valid])),
        **adaptive_result,
    }
