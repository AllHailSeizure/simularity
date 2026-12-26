"""Convert headless projection arrays into 8-bit RGB display buffers."""

from __future__ import annotations

import math

import numpy as np

from simularity.viewer.registry import ProjectionResult


def _as_rgb8(values: np.ndarray) -> np.ndarray:
    rgb = np.asarray(values)
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError("RGB display buffers must have shape (height, width, 3)")
    if rgb.dtype == np.uint8:
        return np.ascontiguousarray(rgb)
    scaled = np.clip(np.asarray(rgb, dtype=float), 0.0, 1.0)
    return np.ascontiguousarray(np.rint(scaled * 255.0).astype(np.uint8))


def _normalize_channel(values: np.ndarray, *, lo: float, hi: float) -> np.ndarray:
    span = hi - lo if hi > lo else 1.0
    scaled = np.zeros(values.shape, dtype=float)
    valid = np.isfinite(values)
    scaled[valid] = np.clip((values[valid] - lo) / span, 0.0, 1.0)
    return scaled


def _angles_to_rgb8(image: np.ndarray) -> np.ndarray:
    """Map escape-angle ``(theta, phi)`` channels onto an RGB display."""
    values = np.asarray(image, dtype=float)
    if values.ndim != 3 or values.shape[-1] != 2:
        raise ValueError("escape-angle images must have shape (height, width, 2)")
    theta = values[..., 0]
    phi = values[..., 1]
    rgb = np.zeros((*values.shape[:2], 3), dtype=float)
    valid = np.isfinite(theta) & np.isfinite(phi)
    rgb[..., 0][valid] = _normalize_channel(theta, lo=0.0, hi=math.pi)[valid]
    wrapped_phi = np.mod(phi, 2.0 * math.pi)
    rgb[..., 1][valid] = _normalize_channel(wrapped_phi, lo=0.0, hi=2.0 * math.pi)[valid]
    rgb[..., 2][valid] = 1.0 - rgb[..., 0][valid]
    return _as_rgb8(rgb)


def _scalar_to_rgb8(image: np.ndarray) -> np.ndarray:
    values = np.asarray(image, dtype=float)
    if values.ndim == 3 and values.shape[-1] == 2:
        return _angles_to_rgb8(values)
    if values.ndim == 3 and values.shape[-1] == 3:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            gray = np.zeros(values.shape[:2], dtype=float)
        else:
            lo = float(np.min(finite))
            hi = float(np.max(finite))
            span = hi - lo if hi > lo else 1.0
            gray = np.nanmean(values, axis=-1)
            gray = (gray - lo) / span
        rgb = np.stack((gray, gray, gray), axis=-1)
        return _as_rgb8(np.clip(rgb, 0.0, 1.0))
    if values.ndim != 2:
        values = np.squeeze(values)
    if values.ndim != 2:
        raise ValueError("projection image must be two-dimensional")
    finite = values[np.isfinite(values)]
    if finite.size:
        gray = _normalize_channel(values, lo=float(np.min(finite)), hi=float(np.max(finite)))
    else:
        gray = np.zeros(values.shape, dtype=float)
    rgb = np.stack((gray, gray, gray), axis=-1)
    return _as_rgb8(rgb)


def projection_rgb8(result: ProjectionResult) -> np.ndarray:
    """Return a contiguous ``uint8`` RGB image for one projection."""
    if not result.compatible or (result.image is None and result.rgb is None):
        raise ValueError(result.reason or "projection is not compatible")
    if result.rgb is not None:
        return _as_rgb8(result.rgb)
    return _scalar_to_rgb8(result.image)


def format_inspection(inspection) -> str:
    """Format a :class:`~simularity.viewer.inspector.PixelInspection` report."""
    lines = [
        f"pixel: ({inspection.column}, {inspection.row})",
        f"pinhole: ({inspection.pinhole_x:.6g}, {inspection.pinhole_y:.6g})",
        f"ray_class: {inspection.ray_class}",
        f"verification: {inspection.verification}",
        f"r_min: {inspection.r_min}",
        f"delta_phi: {inspection.delta_phi}",
        f"winding_turns: {inspection.winding_turns}",
        f"delta_t: {inspection.delta_t}",
        f"g: {inspection.g}",
        f"theta: {inspection.theta}",
        f"phi: {inspection.phi}",
        f"hit: {inspection.hit}",
        f"hit_r: {inspection.hit_r}",
        f"hit_phi: {inspection.hit_phi}",
        f"order: {inspection.order}",
        f"mu_em: {inspection.mu_em}",
        f"g_inf: {inspection.g_inf}",
        f"null_residual: {inspection.null_residual}",
        f"energy_drift: {inspection.energy_drift}",
        f"angular_momentum_drift: {inspection.angular_momentum_drift}",
    ]
    return "\n".join(lines)
