"""Exact axial cameras that sit beside the Boyer–Lindquist C0–C9 presets.

``C7_axial`` is the planning view that C7 only approximates: the same
spin, radius and field of view, with the observer on the north spin axis.
The south-pole twin uses the ``θ_o → π⁻`` basis. Full-resolution renders
of these cameras are covered by the cross-chart validation and benchmarks.
"""

from __future__ import annotations

import math

from simularity.bl.geodesic.configs import Configuration

C7_AXIAL = Configuration(
    "C7_axial",
    "kerr",
    M=1.0,
    a=0.9,
    r_o=50.0,
    theta_o=0.0,
    fov=math.radians(60.0),
)
C7_AXIAL_SOUTH = Configuration(
    "C7_axial_south",
    "kerr",
    M=1.0,
    a=0.9,
    r_o=50.0,
    theta_o=math.pi,
    fov=math.radians(60.0),
)

AXIAL_CONFIGS = {
    "C7_axial": C7_AXIAL,
    "C7_axial_south": C7_AXIAL_SOUTH,
}

# Fast inclination sequence used to show C7 approaching the exact axis.
C7_INCLINATION_SEQUENCE_DEG = (5.0, 1.0, 0.2, 0.0)
