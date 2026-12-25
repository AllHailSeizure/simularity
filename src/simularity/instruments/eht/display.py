"""Pillow figures for 230 GHz maps and interferometric comparisons."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def save_png(path, rgb) -> None:
    """Write an 8-bit RGB PNG."""
    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("PNG export requires an HxWx3 RGB array")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(image, dtype=np.uint8), mode="RGB").save(path)


def false_color_temperature(temperature: np.ndarray) -> np.ndarray:
    """Black-to-orange brightness-temperature display with a square root stretch."""
    values = np.asarray(temperature, dtype=float)
    peak = float(np.max(values)) if values.size else 0.0
    scale = peak if peak > 0.0 else 1.0
    stretch = np.sqrt(np.clip(values / scale, 0.0, 1.0))
    rgb = np.zeros(values.shape + (3,), dtype=np.uint8)
    rgb[..., 0] = np.clip(np.rint(255.0 * np.minimum(1.0, 1.4 * stretch)), 0, 255)
    rgb[..., 1] = np.clip(np.rint(180.0 * stretch ** 1.2), 0, 255)
    rgb[..., 2] = np.clip(np.rint(40.0 * stretch ** 2.0), 0, 255)
    return rgb


def upsample_nearest(rgb: np.ndarray, size: int) -> np.ndarray:
    """Nearest-neighbour upsample a square RGB tile to ``size × size``."""
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8), mode="RGB")
    return np.asarray(image.resize((size, size), resample=Image.Resampling.NEAREST))


def _panel_map(draw, panel, x, y, x_lo, x_hi, y_lo, y_hi):
    px = panel[0] + (x - x_lo) / (x_hi - x_lo) * (panel[2] - panel[0])
    py = panel[3] - (y - y_lo) / (y_hi - y_lo) * (panel[3] - panel[1])
    return px, py


def visibility_amplitude_figure(
    path,
    *,
    obs_uv_glambda,
    obs_amp_jy,
    model_uv_glambda,
    model_amp_jy,
    title: str,
) -> None:
    """Observed versus model visibility amplitude against baseline length."""
    width, height = 1200, 800
    panel = (90, 70, width - 50, height - 80)
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((width // 2 - 260, 24), title, fill=(0, 0, 0))
    draw.rectangle(panel, outline=(0, 0, 0))

    obs_uv = np.asarray(obs_uv_glambda, dtype=float)
    obs_amp = np.asarray(obs_amp_jy, dtype=float)
    model_uv = np.asarray(model_uv_glambda, dtype=float)
    model_amp = np.asarray(model_amp_jy, dtype=float)
    x_hi = max(8.5, float(np.max(obs_uv)) * 1.05 if obs_uv.size else 8.5)
    y_hi = max(
        1.3,
        float(np.max(obs_amp)) * 1.1 if obs_amp.size else 1.3,
        float(np.max(model_amp)) * 1.1 if model_amp.size else 1.3,
    )
    for uv, amp in zip(obs_uv, obs_amp):
        px, py = _panel_map(draw, panel, float(uv), float(amp), 0.0, x_hi, 0.0, y_hi)
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(20, 20, 20))
    order = np.argsort(model_uv)
    points = [
        _panel_map(draw, panel, float(model_uv[i]), float(model_amp[i]), 0.0, x_hi, 0.0, y_hi)
        for i in order
    ]
    if len(points) >= 2:
        draw.line(points, fill=(200, 40, 40), width=2)
    for tick in range(0, int(math.floor(x_hi)) + 1):
        px, _ = _panel_map(draw, panel, float(tick), 0.0, 0.0, x_hi, 0.0, y_hi)
        draw.line([(px, panel[3]), (px, panel[3] + 6)], fill=(0, 0, 0))
        draw.text((px - 6, panel[3] + 10), str(tick), fill=(0, 0, 0))
    for frac, label in ((0.0, "0"), (0.5, f"{0.5 * y_hi:.2f}"), (1.0, f"{y_hi:.2f}")):
        _, py = _panel_map(draw, panel, 0.0, frac * y_hi, 0.0, x_hi, 0.0, y_hi)
        draw.text((28, py - 6), label, fill=(0, 0, 0))
    draw.text((width // 2 - 90, height - 36), "baseline length (Gλ)", fill=(0, 0, 0))
    draw.text((12, 40), "|V| (Jy)", fill=(0, 0, 0))
    draw.text((panel[0] + 12, panel[1] + 10), "observed 2017 EHT (black) vs model (red)", fill=(0, 0, 0))
    save_png(path, np.asarray(image))


def closure_phase_figure(
    path,
    *,
    obs_uv_glambda,
    obs_phase_deg,
    model_uv_glambda,
    model_phase_deg,
    title: str,
) -> None:
    """Observed versus model closure phase against the longest triangle baseline."""
    width, height = 1200, 800
    panel = (90, 70, width - 50, height - 80)
    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    draw.text((width // 2 - 240, 24), title, fill=(0, 0, 0))
    draw.rectangle(panel, outline=(0, 0, 0))
    x_hi = 8.5
    y_lo, y_hi = -180.0, 180.0
    for uv, phase in zip(obs_uv_glambda, obs_phase_deg):
        px, py = _panel_map(draw, panel, float(uv), float(phase), 0.0, x_hi, y_lo, y_hi)
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(20, 20, 20))
    for uv, phase in zip(model_uv_glambda, model_phase_deg):
        px, py = _panel_map(draw, panel, float(uv), float(phase), 0.0, x_hi, y_lo, y_hi)
        draw.rectangle((px - 2, py - 2, px + 2, py + 2), outline=(200, 40, 40))
    zero_y = _panel_map(draw, panel, 0.0, 0.0, 0.0, x_hi, y_lo, y_hi)[1]
    draw.line([(panel[0], zero_y), (panel[2], zero_y)], fill=(180, 180, 180), width=1)
    for tick in range(0, 9):
        px, _ = _panel_map(draw, panel, float(tick), 0.0, 0.0, x_hi, y_lo, y_hi)
        draw.line([(px, panel[3]), (px, panel[3] + 6)], fill=(0, 0, 0))
        draw.text((px - 6, panel[3] + 10), str(tick), fill=(0, 0, 0))
    for phase in (-180, -90, 0, 90, 180):
        _, py = _panel_map(draw, panel, 0.0, float(phase), 0.0, x_hi, y_lo, y_hi)
        draw.text((24, py - 6), str(phase), fill=(0, 0, 0))
    draw.text((width // 2 - 140, height - 36), "longest triangle baseline (Gλ)", fill=(0, 0, 0))
    draw.text((12, 40), "closure phase (deg)", fill=(0, 0, 0))
    draw.text(
        (panel[0] + 12, panel[1] + 10),
        "observed 2017 EHT (black) vs model (red)",
        fill=(0, 0, 0),
    )
    save_png(path, np.asarray(image))
