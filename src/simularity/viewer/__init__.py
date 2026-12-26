"""Headless instrument projections and single-ray pixel inspection.

This package binds saved ``.npz`` archives to instrument and diagnostic
views and re-traces one camera pixel on demand. It has no Qt or PySide6
dependency. Neutral-density, exposure, ocular glare, restoring-beam,
XMM response, colour maps and live thin-disc scales stay caller-side
controls and are never written into ``config.json`` or ``manifest_json``.
"""

from simularity.viewer.inspector import (
    PixelInspection,
    RayHistory,
    inspect_pixel,
)
from simularity.viewer.registry import (
    VIEW_IDS,
    InstrumentRegistry,
    InstrumentView,
    ProjectionResult,
    ViewInfo,
    is_compatible,
    list_views,
    render_view,
)

__all__ = [
    "VIEW_IDS",
    "InstrumentRegistry",
    "InstrumentView",
    "PixelInspection",
    "ProjectionResult",
    "RayHistory",
    "ViewInfo",
    "inspect_pixel",
    "is_compatible",
    "list_views",
    "render_view",
]
