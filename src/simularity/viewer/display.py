"""Convert headless projection arrays into 8-bit RGB display buffers."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from simularity.viewer.registry import ProjectionResult

# Deterministic colours for known ray-class labels. Unknown labels hash to RGB.
_LABEL_RGB = {
    "escaped": (230, 230, 230),
    "captured": (0, 0, 0),
    "critical": (255, 190, 0),
    "unresolved": (255, 0, 0),
    "disc": (40, 160, 80),
}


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


def _label_text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _fallback_label_rgb(label: str) -> tuple[int, int, int]:
    digest = hashlib.sha256(label.encode("utf-8")).digest()
    return (64 + digest[0] % 160, 64 + digest[1] % 160, 64 + digest[2] % 160)


def _is_label_array(image: np.ndarray) -> bool:
    values = np.asarray(image)
    return values.dtype.kind in {"U", "S", "O"}


def _labels_to_rgb8(image: np.ndarray) -> np.ndarray:
    """Map string, bytes or object label arrays onto a categorical RGB image."""
    values = np.asarray(image)
    if values.ndim != 2:
        values = np.squeeze(values)
    if values.ndim != 2:
        raise ValueError("label projections must be two-dimensional")
    rgb = np.zeros((*values.shape, 3), dtype=np.uint8)
    for index, raw in np.ndenumerate(values):
        label = _label_text(raw)
        rgb[index] = _LABEL_RGB.get(label, _fallback_label_rgb(label))
    return np.ascontiguousarray(rgb)


def projection_kind(result: ProjectionResult) -> str:
    """Return the display mapping family; only numeric maps need a range."""
    if not result.compatible or (result.image is None and result.rgb is None):
        raise ValueError(result.reason or "projection is not compatible")
    if result.rgb is not None:
        return "rgb"
    values = np.asarray(result.image)
    if _is_label_array(values):
        return "labels"
    if values.ndim == 3 and values.shape[-1] == 2:
        return "angles"
    return "numeric"


def projection_bounds(result: ProjectionResult) -> tuple[float, float] | None:
    """Finite intensity bounds, or None for fixed mappings/all-invalid maps."""
    if projection_kind(result) != "numeric":
        return None
    values = np.asarray(result.image, dtype=float)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return None
    return float(np.min(finite)), float(np.max(finite))


def _scalar_to_rgb8(image: np.ndarray, *, bounds=None) -> np.ndarray:
    raw = np.asarray(image)
    if _is_label_array(raw):
        return _labels_to_rgb8(raw)
    values = np.asarray(raw, dtype=float)
    if values.ndim == 3 and values.shape[-1] == 2:
        return _angles_to_rgb8(values)
    if bounds is None:
        finite = values[np.isfinite(values)]
        bounds = (float(np.min(finite)), float(np.max(finite))) if finite.size else (0.0, 1.0)
    lo, hi = bounds
    if not math.isfinite(lo) or not math.isfinite(hi) or lo > hi:
        raise ValueError("display bounds must be finite and ordered")
    if values.ndim == 3 and values.shape[-1] == 3:
        valid = np.isfinite(values)
        count = np.sum(valid, axis=-1)
        mean = np.full(values.shape[:2], np.nan, dtype=float)
        np.divide(np.sum(np.where(valid, values, 0.0), axis=-1), count, out=mean, where=count > 0)
        values = mean
    if values.ndim != 2:
        values = np.squeeze(values)
    if values.ndim != 2:
        raise ValueError("projection image must be two-dimensional")
    gray = _normalize_channel(values, lo=lo, hi=hi)
    rgb = np.stack((gray, gray, gray), axis=-1)
    return _as_rgb8(rgb)


def projection_rgb8(result: ProjectionResult, *, bounds=None) -> np.ndarray:
    """Return RGB8, using caller-provided shared bounds for numeric maps."""
    if not result.compatible or (result.image is None and result.rgb is None):
        raise ValueError(result.reason or "projection is not compatible")
    if result.rgb is not None:
        return _as_rgb8(result.rgb)
    return _scalar_to_rgb8(result.image, bounds=bounds)
