"""Flux-conserving lensed star projection and Schwarzschild lensing helpers.

Point-source stars are deposited with pixel-quad solid-angle Jacobians
so a star that falls between discrete ray centres still contributes
its magnified flux. Magnification is ``μ = dΩ_obs / dΩ_src``.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

from simularity.sky.schema import StarCatalog, unit_vectors


def einstein_radius(mass: float, distance: float) -> float:
    """Weak-field Einstein radius ``sqrt(4 M / D)`` in geometric units."""
    mass = float(mass)
    distance = float(distance)
    if mass < 0.0 or distance <= 0.0:
        raise ValueError("mass must be non-negative and distance positive")
    return math.sqrt(4.0 * mass / distance)


def point_source_magnification(u):
    """Schwarzschild point-source magnification ``(u^2 + 2) / (u sqrt(u^2 + 4))``."""
    u = np.asarray(u, dtype=float)
    if np.any(u == 0.0):
        raise ValueError("aligned Einstein-ring sources have divergent point magnification")
    mag = (u * u + 2.0) / (u * np.sqrt(u * u + 4.0))
    if mag.ndim == 0:
        return float(mag)
    return mag


def spherical_triangle_area(a, b, c) -> float:
    """Solid angle of a spherical triangle from unit vertices."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)
    # Difference vectors retain precision for tiny triangles. A nonzero
    # determinant and negative denominator describe a valid area > pi;
    # only a degenerate great-circle triangle lacks a unique interior.
    numerator = abs(float(np.dot(a, np.cross(b - a, c - a))))
    denominator = 1.0 + float(np.dot(a, b) + np.dot(b, c) + np.dot(c, a))
    if numerator == 0.0 or (denominator <= 8.0 * np.finfo(float).eps and (
        np.array_equal(a, -b) or np.array_equal(b, -c) or np.array_equal(c, -a)
    )):
        # An antipodal edge has no unique minor arc.
        return 0.0
    return 2.0 * math.atan2(numerator, denominator)


def spherical_quad_area(corners) -> float:
    """Solid angle of a spherical quad split into two triangles."""
    corners = np.asarray(corners, dtype=float)
    if corners.shape != (4, 3):
        raise ValueError("quad corners must have shape (4, 3)")
    return spherical_triangle_area(corners[0], corners[1], corners[2]) + spherical_triangle_area(
        corners[0], corners[2], corners[3]
    )


def _triangle_contains(a, b, c, point) -> bool:
    """True when ``point`` lies in the spherical triangle with the same winding."""
    n_ab = np.cross(a, b)
    n_bc = np.cross(b, c)
    n_ca = np.cross(c, a)
    s_ab = float(np.dot(n_ab, point))
    s_bc = float(np.dot(n_bc, point))
    s_ca = float(np.dot(n_ca, point))
    if float(np.dot(n_ab, c)) < 0.0:
        s_ab = -s_ab
    if float(np.dot(n_bc, a)) < 0.0:
        s_bc = -s_bc
    if float(np.dot(n_ca, b)) < 0.0:
        s_ca = -s_ca
    return s_ab >= -1e-15 and s_bc >= -1e-15 and s_ca >= -1e-15


def point_in_spherical_quad(point, corners) -> bool:
    """True when a unit vector lies inside a spherical quad."""
    corners = np.asarray(corners, dtype=float)
    point = np.asarray(point, dtype=float)
    return _triangle_contains(corners[0], corners[1], corners[2], point) or _triangle_contains(
        corners[0], corners[2], corners[3], point
    )


def pixel_solid_angle_pinhole(x, y, dx, dy) -> float:
    """Observed solid angle of a rectilinear pinhole pixel."""
    x = float(x)
    y = float(y)
    # dΩ = dx dy / (1 + x^2 + y^2)^{3/2} for the tangent-plane camera.
    return abs(dx * dy) / (1.0 + x * x + y * y) ** 1.5


def pinhole_corner_directions(size: int, fov: float) -> np.ndarray:
    """Unit camera-frame directions at pixel corners, shape ``(size+1, size+1, 3)``."""
    if size < 1:
        raise ValueError("size must be positive")
    half = math.tan(0.5 * fov)
    edges = np.linspace(-half, half, size + 1)
    xx, yy = np.meshgrid(edges, edges)
    directions = np.stack((np.ones_like(xx), -xx, yy), axis=-1)
    directions /= np.linalg.norm(directions, axis=-1, keepdims=True)
    return directions


def weak_field_source_direction(image_direction, mass: float, distance: float) -> np.ndarray:
    """Sample the weak-field angular map for diffuse background visualization.

    At its nonzero-mass singular axis the returned axis is only a sampling
    placeholder, not a physical image. Use :func:`project_weak_field_stars`
    for point sources rather than interpolating this map across the singularity.
    """
    image = np.asarray(image_direction, dtype=float)
    image = image / np.linalg.norm(image)
    theta_e = einstein_radius(mass, distance)
    # Optical axis is +x in the local camera convention used by the tests.
    axis = np.array([1.0, 0.0, 0.0])
    # Image-plane angles relative to the optical axis.
    cos_th = float(np.clip(np.dot(image, axis), -1.0, 1.0))
    theta = math.acos(cos_th)
    if theta < 1e-15:
        return axis.copy()
    radial = image - cos_th * axis
    radial /= np.linalg.norm(radial)
    beta = theta - (theta_e * theta_e) / theta
    source = math.cos(beta) * axis + math.sin(beta) * radial
    return source / np.linalg.norm(source)


def project_weak_field_stars(star_vectors, star_flux, observed_omega, fov: float,
                             mass: float, distance: float) -> np.ndarray:
    """Project the two physical point-lens image branches, in camera coordinates.

    This is the weak-field angular lens equation beta=theta-theta_E**2/theta,
    not a strong-field geodesic solver. Sources lie in the forward hemisphere
    of its local source plane (+x optical axis); directions behind that plane
    are outside this approximation. Each visible image is deposited into the
    finite pinhole pixel containing its root with solid-angle magnification
    |sin(theta)/sin(beta) * dtheta/dbeta|. An exactly aligned nonzero point
    source has divergent magnification and needs a finite-source model.
    """
    theta_e = einstein_radius(mass, distance)
    omega = np.asarray(observed_omega, dtype=float)
    if (omega.ndim != 2 or omega.shape[0] != omega.shape[1] or not omega.size
            or np.any(~np.isfinite(omega)) or np.any(omega <= 0.)
            or not 0. < fov < math.pi):
        raise ValueError("positive square pixel areas and fov in (0, pi) required")
    size = omega.shape[0]
    vectors = np.asarray(star_vectors, dtype=float).reshape(-1, 3)
    flux = np.asarray(star_flux, dtype=float).reshape(-1)
    norms = np.linalg.norm(vectors, axis=1)
    if (len(vectors) != len(flux) or np.any(~np.isfinite(norms)) or np.any(norms <= 0.)
            or np.any(~np.isfinite(flux)) or np.any(flux < 0.)):
        raise ValueError("star vectors and nonnegative flux must match and be finite")
    vectors = vectors / norms[:, None]
    if theta_e == 0.:
        return project_stars_quads(vectors, flux, pinhole_corner_directions(size, fov), omega)
    forward = (vectors[:, 0] > 0.) & (flux > 0.)
    vectors, flux = vectors[forward], flux[forward]
    rho = np.linalg.norm(vectors[:, 1:], axis=1)
    if np.any(rho <= 8. * np.finfo(float).eps):
        raise ValueError("aligned Einstein-ring point source has divergent magnification; finite source required")
    beta = np.arctan2(rho, vectors[:, 0])
    radial = vectors[:, 1:] / rho[:, None]
    discriminant = np.hypot(beta, 2. * theta_e)
    positive = (beta + discriminant) / 2.
    # Avoid cancellation in the faint secondary root at large beta/theta_E.
    negative = -(theta_e * theta_e) / positive
    half = math.tan(fov / 2.)
    edges = np.linspace(-half, half, size + 1)
    integrated = np.zeros_like(omega)
    for theta in (positive, negative):
        visible = np.abs(theta) < math.pi / 2.
        t = theta[visible]
        tangent = np.tan(t)[:, None] * radial[visible]
        col = np.searchsorted(edges, -tangent[:, 0], side="right") - 1
        row = np.searchsorted(edges, tangent[:, 1], side="right") - 1
        inside = (col >= 0) & (col < size) & (row >= 0) & (row < size)
        magnification = np.abs(np.sin(t) * t / (rho[visible] * discriminant[visible]))
        np.add.at(integrated, (row[inside], col[inside]), flux[visible][inside] * magnification[inside])
    return integrated / omega


def _valid_pixel_mask(valid_pixels, shape):
    if valid_pixels is None:
        return None
    mask = np.asarray(valid_pixels)
    if mask.shape != shape or not np.all((mask == 0) | (mask == 1)):
        raise ValueError("valid_pixels must be a boolean or 0/1 pixel-grid mask")
    return np.ascontiguousarray(mask, dtype=bool)


class _SingularWeakFieldCornerGrid(np.ndarray):
    """Array marker: diffuse map crossing the weak-field optical singularity."""


def project_stars_quads(
    star_vectors,
    star_flux,
    corner_sky,
    observed_omega,
    *,
    backend: str | None = None,
    workers: int | None = None,
    valid_pixels=None,
) -> np.ndarray:
    """Deposit catalog flux onto pixels with source-quad Jacobians.

    ``corner_sky`` has shape ``(H+1, W+1, 3)`` and stores the asymptotic
    sky direction of each pixel corner. A star inside a pixel's source
    quad contributes ``flux / dΩ_src`` to that pixel's intensity, so the
    observed pixel flux is ``μ * flux``. This generic interpolation assumes
    valid continuous source quads; weak-field point-lens maps have a singular
    axis and require :func:`project_weak_field_stars` instead.
    """
    if isinstance(corner_sky, _SingularWeakFieldCornerGrid):
        raise ValueError("singular weak-field corner grid cannot project point stars; use project_weak_field_stars")
    star_vectors = np.asarray(star_vectors, dtype=float)
    star_flux = np.asarray(star_flux, dtype=float)
    corner_sky = np.asarray(corner_sky, dtype=float)
    observed_omega = np.asarray(observed_omega, dtype=float)
    if corner_sky.ndim != 3 or corner_sky.shape[2] != 3:
        raise ValueError("corner_sky must have shape (H+1, W+1, 3)")
    height = corner_sky.shape[0] - 1
    width = corner_sky.shape[1] - 1
    valid = _valid_pixel_mask(valid_pixels, (height, width))
    if observed_omega.shape != (height, width):
        raise ValueError("observed_omega must match the pixel grid")
    from simularity.sky.backend import BACKEND_CPP, default_workers, require_backend

    backend = require_backend(backend)
    if backend == BACKEND_CPP:
        from simularity.ks.backend import native_module

        stars = np.ascontiguousarray(star_vectors.reshape(-1, 3), dtype=float)
        flux = np.ascontiguousarray(star_flux.reshape(-1), dtype=float)
        if stars.shape[0] != flux.shape[0]:
            raise ValueError("star_vectors and star_flux must have the same length")
        return np.asarray(
            native_module().project_stars_quads(
                stars,
                flux,
                np.ascontiguousarray(corner_sky, dtype=float),
                workers=default_workers(workers),
                valid_pixels=valid,
            ),
            dtype=float,
        )
    intensity = np.zeros((height, width), dtype=float)
    omega_src = np.zeros((height, width), dtype=float)
    quads = np.empty((height, width, 4, 3), dtype=float)
    centres = []
    radii = []
    pixel_index = []
    for j in range(height):
        for i in range(width):
            if valid is not None and not valid[j, i]:
                continue
            corners = np.stack(
                (
                    corner_sky[j, i],
                    corner_sky[j, i + 1],
                    corner_sky[j + 1, i + 1],
                    corner_sky[j + 1, i],
                )
            )
            quads[j, i] = corners
            omega_src[j, i] = spherical_quad_area(corners)
            if omega_src[j, i] <= 0.0:
                continue
            centre = corners.mean(axis=0)
            norm = float(np.linalg.norm(centre))
            if norm <= 0.0:
                continue
            centre = centre / norm
            dots = np.clip(corners @ centre, -1.0, 1.0)
            radius = float(np.max(np.arccos(dots)))
            centres.append(centre)
            radii.append(radius)
            pixel_index.append((j, i))

    hits_by_star: list[list[tuple[int, int]]] = [[] for _ in range(len(star_flux))]
    if centres and len(star_flux):
        tree = cKDTree(np.asarray(centres, dtype=float))
        max_radius = max(radii)
        # Chord length for the largest pixel bounding radius, plus a small margin.
        search_chord = 2.0 * math.sin(0.5 * min(max_radius + 1e-6, math.pi))
        for star_index, vector in enumerate(star_vectors):
            unit = np.asarray(vector, dtype=float)
            unit = unit / np.linalg.norm(unit)
            for candidate in tree.query_ball_point(unit, search_chord):
                j, i = pixel_index[int(candidate)]
                if point_in_spherical_quad(unit, quads[j, i]):
                    hits_by_star[star_index].append((j, i))

    for star_index, flux in enumerate(star_flux):
        hits = hits_by_star[star_index]
        if not hits:
            continue
        star = np.asarray(star_vectors[star_index], dtype=float)
        star = star / np.linalg.norm(star)
        for component in _image_components(hits, star, quads):
            share = float(flux) / float(len(component))
            for j, i in component:
                intensity[j, i] += share / omega_src[j, i]
    return intensity


def _quad_winding(corners) -> int:
    """Sign of the spherical quad orientation."""
    corners = np.asarray(corners, dtype=float)
    signed = float(np.dot(corners[0], np.cross(corners[1], corners[2])))
    signed += float(np.dot(corners[0], np.cross(corners[2], corners[3])))
    return 1 if signed >= 0.0 else -1


def _on_short_arc(a, b, point, eps: float) -> bool:
    ab = math.acos(float(np.clip(np.dot(a, b), -1.0, 1.0)))
    ap = math.acos(float(np.clip(np.dot(a, point), -1.0, 1.0)))
    pb = math.acos(float(np.clip(np.dot(point, b), -1.0, 1.0)))
    return ap + pb <= ab + eps


def point_strictly_inside_spherical_quad(point, corners, eps: float = 1e-10) -> bool:
    """True when a unit vector lies inside a quad and not on its boundary."""
    corners = np.asarray(corners, dtype=float)
    point = np.asarray(point, dtype=float)
    if not point_in_spherical_quad(point, corners):
        return False
    for k in range(4):
        a = corners[k]
        b = corners[(k + 1) % 4]
        normal = np.cross(a, b)
        norm = float(np.linalg.norm(normal))
        if norm <= 0.0:
            continue
        if abs(float(np.dot(normal, point))) / norm <= eps and _on_short_arc(a, b, point, eps):
            return False
    return True


def _image_components(hits, star, quads) -> list[list[tuple[int, int]]]:
    """Split shared-boundary hits, and keep strictly interior fold images separate."""
    interior: list[tuple[int, int]] = []
    boundary: list[tuple[int, int]] = []
    windings: dict[tuple[int, int], int] = {}
    for j, i in hits:
        pixel = (int(j), int(i))
        windings[pixel] = _quad_winding(quads[pixel])
        if point_strictly_inside_spherical_quad(star, quads[pixel]):
            interior.append(pixel)
        else:
            boundary.append(pixel)
    components = [[pixel] for pixel in interior]
    components.extend(_connected_components(boundary, windings))
    return components


def _connected_components(hits, windings=None) -> list[list[tuple[int, int]]]:
    """Group shared-boundary hits of the same winding into one image."""
    remaining = {(int(j), int(i)) for j, i in hits}
    components: list[list[tuple[int, int]]] = []
    while remaining:
        start = remaining.pop()
        stack = [start]
        component = [start]
        while stack:
            j, i = stack.pop()
            for dj in (-1, 0, 1):
                for di in (-1, 0, 1):
                    neighbour = (j + dj, i + di)
                    if neighbour not in remaining:
                        continue
                    if windings is not None and windings[neighbour] != windings[(j, i)]:
                        continue
                    remaining.remove(neighbour)
                    stack.append(neighbour)
                    component.append(neighbour)
        components.append(component)
    return components


def catalog_vectors_and_flux(catalog: StarCatalog) -> tuple[np.ndarray, np.ndarray]:
    """ICRS unit vectors and catalog fluxes."""
    return unit_vectors(catalog.ra_deg, catalog.dec_deg), np.asarray(catalog.flux, dtype=float)


def unlensed_corner_sky(size: int, fov: float, theta_o: float, phi_o: float = 0.0) -> np.ndarray:
    """Flat-spacetime sky directions at pixel corners."""
    from simularity.bl.geodesic.flatsky import flat_sky
    from simularity.sky.frames import bl_sky_to_icrs

    half = math.tan(0.5 * fov)
    edges = np.linspace(-half, half, size + 1)
    corners = np.empty((size + 1, size + 1, 3), dtype=float)
    for j, y in enumerate(edges):
        for i, x in enumerate(edges):
            theta, phi = flat_sky(x, y, theta_o, phi_o)
            corners[j, i] = bl_sky_to_icrs(theta, phi)
    return corners


def quad_solid_angle_grid(corner_directions, *, backend: str | None = None, workers: int | None = None, valid_pixels=None) -> np.ndarray:
    """Observed or source solid angles from a corner-direction grid."""
    corners = np.asarray(corner_directions, dtype=float)
    if corners.ndim != 3 or corners.shape[2] != 3:
        raise ValueError("corner directions must have shape (H+1, W+1, 3)")
    height = corners.shape[0] - 1
    width = corners.shape[1] - 1
    valid = _valid_pixel_mask(valid_pixels, (height, width))
    from simularity.sky.backend import BACKEND_CPP, default_workers, require_backend

    backend = require_backend(backend)
    if backend == BACKEND_CPP:
        from simularity.ks.backend import native_module

        return np.asarray(
            native_module().quad_solid_angle_grid(
                np.ascontiguousarray(corners, dtype=float),
                workers=default_workers(workers),
                valid_pixels=valid,
            ),
            dtype=float,
        )
    omega = np.zeros((height, width), dtype=float)
    for j in range(height):
        for i in range(width):
            if valid is not None and not valid[j, i]:
                continue
            omega[j, i] = spherical_quad_area(
                np.stack(
                    (
                        corners[j, i],
                        corners[j, i + 1],
                        corners[j + 1, i + 1],
                        corners[j + 1, i],
                    )
                )
            )
    return omega


def observed_omega_grid(size: int, fov: float, *, backend: str | None = None,
                        workers: int | None = None) -> np.ndarray:
    """Exact finite pinhole pixel solid angles, not midpoint Jacobians."""
    return quad_solid_angle_grid(
        pinhole_corner_directions(size, fov), backend=backend, workers=workers
    )


def integrate_intensity(intensity, omega) -> float:
    """Integrate pixel intensity against observed solid angle."""
    return float(np.sum(np.asarray(intensity, dtype=float) * np.asarray(omega, dtype=float)))


def weak_field_corner_sky(
    size: int, fov: float, mass: float, distance: float, optical_axis=None
) -> np.ndarray:
    """Sample source-plane directions for the weak-field diffuse sky map.

    The corner map crosses a singular optical axis for nonzero mass; it is
    not a continuous source tessellation for point-star deposition. Use
    :func:`project_weak_field_stars` with local camera-frame source vectors.
    Nonzero-mass grids carry an ndarray subclass marker so direct calls to
    :func:`project_stars_quads` reject this unsupported combination. Coercing
    to a plain array loses that marker; it does not make the map continuous.
    """
    axis = np.array([1.0, 0.0, 0.0] if optical_axis is None else optical_axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    camera = pinhole_corner_directions(size, fov)
    # pinhole_corner_directions uses +x as the optical axis already.
    corners = np.empty_like(camera)
    for j in range(size + 1):
        for i in range(size + 1):
            corners[j, i] = weak_field_source_direction(camera[j, i], mass, distance)
    if not np.allclose(axis, [1.0, 0.0, 0.0]):
        # Rotate the default +x axis onto the requested optical axis.
        z = np.array([1.0, 0.0, 0.0])
        v = np.cross(z, axis)
        c = float(np.dot(z, axis))
        if np.linalg.norm(v) < 1e-15:
            rot = np.eye(3) if c > 0.0 else np.diag([-1.0, 1.0, -1.0])
        else:
            vx = np.array(
                [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]]
            )
            rot = np.eye(3) + vx + vx @ vx * (1.0 / (1.0 + c))
        corners = corners @ rot.T
    return corners.view(_SingularWeakFieldCornerGrid) if mass != 0. else corners


def image_plane_angles(size: int, fov: float) -> tuple[np.ndarray, np.ndarray]:
    """Pixel-centre image-plane angles for a square pinhole."""
    half = math.tan(0.5 * fov)
    centres = (np.arange(size) + 0.5) * (2.0 * half / size) - half
    xx, yy = np.meshgrid(centres, centres)
    return xx, yy
