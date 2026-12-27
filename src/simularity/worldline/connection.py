"""Levi-Civita connection, tidal tensor and Killing–Yano data in Kerr–Schild.

All tensors use ingoing Cartesian Kerr–Schild coordinates ``(T, x, y, z)``
and the metric signature ``(-, +, +, +)``. Christoffel symbols come from
the analytic metric derivatives of :mod:`simularity.ks.geometry`. The
Riemann tensor is a finite-difference derivative of those symbols that
stays off the singular disk ``r = 0``; the tidal eigenvalues of a freely
falling Schwarzschild observer recover ``-2M/r³``, ``+M/r³``, ``+M/r³``.
"""

from __future__ import annotations

import math

import numpy as np

from simularity.ks.geometry import (
    Geometry,
    inverse_metric,
    kerr_radius,
    metric,
    metric_and_derivatives,
)

ETA = np.diag([-1.0, 1.0, 1.0, 1.0])


def _as_position(position) -> tuple[float, float, float, float]:
    coords = np.asarray(position, dtype=float)
    if coords.shape != (4,):
        raise ValueError("position must be (T, x, y, z)")
    if not np.all(np.isfinite(coords)):
        raise ValueError("position must be finite")
    return float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])


def christoffel(geometry: Geometry, x: float, y: float, z: float) -> np.ndarray:
    """Christoffel symbols ``Γ^μ_{αβ}`` with shape ``(4, 4, 4)``."""
    _, dg = metric_and_derivatives(geometry, x, y, z)
    ginv = inverse_metric(geometry, x, y, z)
    # term[α, β, ν] = ∂_α g_{νβ} + ∂_β g_{να} − ∂_ν g_{αβ}
    term = np.einsum("anb->abn", dg) + np.einsum("bna->abn", dg) - np.einsum("nab->abn", dg)
    return 0.5 * np.einsum("mn,abn->mab", ginv, term)


def covariant_derivative_along(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    direction: np.ndarray,
    vector: np.ndarray,
    *,
    component_derivative: np.ndarray | None = None,
) -> np.ndarray:
    """Coordinate components of ``∇_direction vector``.

    Supply the directional derivative of the coordinate components
    (X^a ∂_a V^μ) for a varying field. If omitted, the vector components
    are assumed locally constant and only the connection term is returned.
    """
    gamma = christoffel(geometry, x, y, z)
    direction = np.asarray(direction, dtype=float)
    vector = np.asarray(vector, dtype=float)
    result = np.einsum("mab,a,b->m", gamma, direction, vector)
    if component_derivative is not None:
        derivative = np.asarray(component_derivative, dtype=float)
        if derivative.shape != (4,) or not np.isfinite(derivative).all():
            raise ValueError("component derivative must have four finite components")
        result += derivative
    return result


def _local_geometric_length(geometry: Geometry, x: float, y: float, z: float) -> float:
    """Characteristic length of the local Kerr–Schild geometry."""
    lengths = [
        abs(x),
        abs(y),
        abs(z),
        abs(geometry.M),
        abs(geometry.a),
        abs(geometry.charge),
    ]
    try:
        lengths.append(kerr_radius(x, y, z, geometry.a))
    except ValueError:
        pass
    scale = max(lengths)
    if not math.isfinite(scale) or scale <= 0.0:
        raise ValueError("local geometric length must be positive")
    return scale


def _finite_difference_step(geometry: Geometry, x: float, y: float, z: float) -> float:
    h = 1.0e-5 * _local_geometric_length(geometry, x, y, z)
    # The mass/coordinate scale is not the connection's local variation
    # scale close to the ring. In the equatorial plane at small r, the
    # Cartesian distance to the ring is ~r**2/(2*abs(a)), not r.
    # The central stencil has O(h**2) truncation error, so cap its default
    # spacing at a small fraction of that distance. This also handles the
    # Schwarzschild origin (the zero-radius ring).
    ring_distance = math.hypot(math.hypot(x, y) - abs(geometry.a), z)
    if ring_distance > 0.0:
        h = min(h, 3.0e-4 * ring_distance)
    return h


def _connection_is_regular(geometry: Geometry, x: float, y: float, z: float) -> bool:
    """True where the Kerr–Schild connection is defined."""
    if geometry.flat:
        return all(math.isfinite(v) for v in (x, y, z))
    try:
        return kerr_radius(x, y, z, geometry.a) > 0.0
    except ValueError:
        return False


def _shift(x: float, y: float, z: float, axis: int, delta: float) -> tuple[float, float, float]:
    coords = [x, y, z]
    coords[axis] += delta
    return coords[0], coords[1], coords[2]


def _christoffel_derivative(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    axis: int,
    step: float,
    gamma0: np.ndarray,
) -> np.ndarray:
    """``∂_axis Γ`` with a stencil that stays off the singular Kerr disk."""
    # On the positive-r chart, crossing the interior disk by varying z
    # is not a regular central stencil, even if neither endpoint is on
    # the disk itself. Keep both endpoints on the same side.
    if axis == 2 and z != 0.0 and math.hypot(x, y) <= abs(geometry.a):
        step = min(step, 3.0e-4 * abs(z))
    h = float(step)
    scale = _local_geometric_length(geometry, x, y, z)
    min_step = 1.0e-12 * scale
    for _ in range(24):
        plus = _shift(x, y, z, axis, h)
        minus = _shift(x, y, z, axis, -h)
        plus_ok = _connection_is_regular(geometry, *plus)
        minus_ok = _connection_is_regular(geometry, *minus)
        if plus_ok and minus_ok:
            return (christoffel(geometry, *plus) - christoffel(geometry, *minus)) / (2.0 * h)
        if h <= min_step:
            break
        h *= 0.5
    # One-sided second-order stencil on whichever side remains regular.
    h = float(step)
    for _ in range(24):
        plus = _shift(x, y, z, axis, h)
        plus2 = _shift(x, y, z, axis, 2.0 * h)
        minus = _shift(x, y, z, axis, -h)
        minus2 = _shift(x, y, z, axis, -2.0 * h)
        if _connection_is_regular(geometry, *plus) and _connection_is_regular(geometry, *plus2):
            return (
                -3.0 * gamma0
                + 4.0 * christoffel(geometry, *plus)
                - christoffel(geometry, *plus2)
            ) / (2.0 * h)
        if _connection_is_regular(geometry, *minus) and _connection_is_regular(geometry, *minus2):
            return (
                3.0 * gamma0
                - 4.0 * christoffel(geometry, *minus)
                + christoffel(geometry, *minus2)
            ) / (2.0 * h)
        if h <= min_step:
            break
        h *= 0.5
    raise ValueError("Riemann stencil cannot avoid the singular Kerr disk")


def riemann_up(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    *,
    step: float | None = None,
) -> np.ndarray:
    """Riemann tensor ``R^ρ_{σμν}`` with shape ``(4, 4, 4, 4)``.

    The sign convention is
    ``R^ρ_{σμν} = ∂_μ Γ^ρ_{νσ} − ∂_ν Γ^ρ_{μσ} + Γ^ρ_{μλ} Γ^λ_{νσ} − Γ^ρ_{νλ} Γ^λ_{μσ}``.
    Default finite-difference steps resolve the local distance to the ring.
    Stencils shrink or switch to one-sided differences so
    they stay off the singular disk ``r = 0``.
    """
    if geometry.flat:
        return np.zeros((4, 4, 4, 4))
    h = _finite_difference_step(geometry, x, y, z) if step is None else float(step)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError("Riemann finite-difference step must be positive")
    gamma0 = christoffel(geometry, x, y, z)
    dgamma = np.zeros((4, 4, 4, 4))
    for axis in range(3):
        dgamma[axis + 1] = _christoffel_derivative(geometry, x, y, z, axis, h, gamma0)
    # R^ρ_σμν = ∂_μ Γ^ρ_νσ − ∂_ν Γ^ρ_μσ + Γ^ρ_μλ Γ^λ_νσ − Γ^ρ_νλ Γ^λ_μσ
    # dgamma[λ, ρ, α, β] = ∂_λ Γ^ρ_{αβ}; result axes are (ρ, σ, μ, ν).
    d_mu = np.einsum("mrns->rsmn", dgamma)
    d_nu = np.einsum("nrms->rsmn", dgamma)
    quad_mu = np.einsum("rml,lns->rsmn", gamma0, gamma0)
    quad_nu = np.einsum("rnl,lms->rsmn", gamma0, gamma0)
    return d_mu - d_nu + quad_mu - quad_nu


def riemann_cov(
    geometry: Geometry,
    x: float,
    y: float,
    z: float,
    *,
    step: float | None = None,
) -> np.ndarray:
    """Covariant Riemann tensor ``R_{μνρσ}``."""
    g = metric(geometry, x, y, z)
    return np.einsum("ml,lnrs->mnrs", g, riemann_up(geometry, x, y, z, step=step))


def tidal_tensor(
    geometry: Geometry,
    position,
    four_velocity,
    spatial_tetrad,
    *,
    step: float | None = None,
) -> np.ndarray:
    """Observer-frame tidal tensor ``E_{ij} = R_{μανβ} e_i^μ u^α e_j^ν u^β``."""
    _, x, y, z = _as_position(position)
    u = np.asarray(four_velocity, dtype=float)
    frame = np.asarray(spatial_tetrad, dtype=float)
    if u.shape != (4,):
        raise ValueError("four-velocity must have four components")
    if frame.shape != (3, 4):
        raise ValueError("spatial tetrad must have shape (3, 4)")
    rcov = riemann_cov(geometry, x, y, z, step=step)
    tidal = np.einsum("im,a,jn,b,manb->ij", frame, u, frame, u, rcov)
    return 0.5 * (tidal + tidal.T)


def tidal_eigenvalues(
    geometry: Geometry,
    position,
    four_velocity,
    spatial_tetrad,
    *,
    step: float | None = None,
) -> np.ndarray:
    """Eigenvalues of the observer-frame tidal tensor, sorted ascending."""
    tidal = tidal_tensor(geometry, position, four_velocity, spatial_tetrad, step=step)
    return np.linalg.eigvalsh(tidal)


def killing_yano_covariant(geometry: Geometry, x: float, y: float, z: float) -> np.ndarray:
    """Killing–Yano tensor ``f_{μν}`` of Kerr–Newman in Cartesian Kerr–Schild.

    The only nonzero independent components are
    ``f_{Tz} = −a``, ``f_{xy} = z``, ``f_{xz} = −y`` and ``f_{yz} = x``.
    Charge does not enter. The tensor is regular at the horizon and on the
    ring equator ``r = 0``.
    """
    if not all(math.isfinite(v) for v in (x, y, z, geometry.a)):
        raise ValueError("Killing-Yano arguments must be finite")
    f = np.zeros((4, 4))
    a = geometry.a
    f[0, 3] = -a
    f[3, 0] = a
    f[1, 2] = z
    f[2, 1] = -z
    f[1, 3] = -y
    f[3, 1] = y
    f[2, 3] = x
    f[3, 2] = -x
    return f


def marck_vector(geometry: Geometry, position, four_velocity) -> np.ndarray:
    """Marck vector ``L^μ = f^μ_ν u^ν``.

    Parallel transported on a geodesic; for accelerated motion its
    covariant derivative is ``f^μ_ν a^ν``.
    """
    _, x, y, z = _as_position(position)
    u = np.asarray(four_velocity, dtype=float)
    if u.shape != (4,):
        raise ValueError("four-velocity must have four components")
    f = killing_yano_covariant(geometry, x, y, z)
    return inverse_metric(geometry, x, y, z) @ (f @ u)


def carter_constant(geometry: Geometry, position, four_velocity) -> float:
    """Carter constant ``K = f_{αμ} f^α_ν u^μ u^ν = L_μ L^μ``."""
    _, x, y, z = _as_position(position)
    u = np.asarray(four_velocity, dtype=float)
    ginv = inverse_metric(geometry, x, y, z)
    lcov = killing_yano_covariant(geometry, x, y, z) @ u
    return float(lcov @ (ginv @ lcov))


def kerr_radius_of(geometry: Geometry, position) -> float:
    _, x, y, z = _as_position(position)
    return kerr_radius(x, y, z, geometry.a)
