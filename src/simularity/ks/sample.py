"""Frozen Cartesian cross-chart comparison sample.

The cameras, local directions, handoff radii and scoring limits below are
fixed before any large run. Fast pytest fixtures use the same definitions
with a smaller camera list.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from simularity.bl.geodesic.configs import CONFIG_ORDER, CONFIGS
from simularity.bl.geodesic.settings import H_TOL, K_ABS_TOL, K_REL_TOL, V3_ANGLE, V5_ANGLE
from simularity.ks.configs import C7_AXIAL, C7_AXIAL_SOUTH, C7_INCLINATION_SEQUENCE_DEG

# Scoring limits, matching M1 V3/V5 and the M2 same-event bounds.
ORDINARY_SKY = V3_ANGLE
SHADOW_EDGE = V5_ANGLE
NEAR_EDGE_EXCLUSION_DEG = 0.1
SAME_EVENT_SKY = 1e-8
SAME_EVENT_FREQUENCY = 1e-10
CHART_FREQUENCY = 1e-10
R_MIN_ABS = 1e-8
NULL_LIMIT = H_TOL
CARTER_REL = K_REL_TOL
CARTER_ABS = K_ABS_TOL
CONSERVED_ABS = 1e-10

# Near-extremal Cartesian tracing is limited by azimuthal winding close to
# r₊. Documented before scoring: a classified escaped ray whose turning
# radius lies within this gap of the outer horizon may exhaust the
# Cartesian evaluation budget. Capture on either chart is still a failure.
NEAR_EXTREMAL_HORIZON_GAP = 5.0e-3
NEAR_EXTREMAL_SKY_GAP = 2.0e-2
NEAR_EXTREMAL_SKY = 1e-7
NEAR_EXTREMAL_NOTE = (
    "Near-extremal escaped rays that turn within "
    f"{NEAR_EXTREMAL_HORIZON_GAP:g} of r₊ can wind through many Cartesian "
    "azimuths. Float64 Kerr–Schild tracing may then exhaust the evaluation "
    "budget and return unresolved. Boyer–Lindquist tracing remains the "
    "reference for those whirling rays. A captured result on either chart "
    "is still a failure. If both charts escape and the turning radius lies "
    f"within {NEAR_EXTREMAL_SKY_GAP:g} of r₊, the sky limit is "
    f"{NEAR_EXTREMAL_SKY:.0e} rad rather than the ordinary {ORDINARY_SKY:.0e} rad."
)

HANDOFF_FACTORS = (2.0, 5.0)
BOOST_BETA = (0.2, 0.1, -0.3)

# Local viewing directions. Each tuple is normalised at use.
FROZEN_DIRECTIONS = (
    (1.0, 0.0, 0.0),
    (-1.0, 0.0, 0.0),
    (0.4, 0.2, 0.8944271909999159),
    (0.3, -0.4, 0.8660254037844386),
    (-0.35, 0.45, 0.8215838362577492),
    (0.15, 0.55, 0.8215838362577492),
    (-0.55, -0.25, 0.7968688872308503),
    (0.05, -0.2, 0.978518262013679),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, -1.0),
    (-0.2, 0.1, 0.9746794344808963),
    (0.6, -0.1, 0.7937253933193771),
)

FAST_DIRECTION_INDEX = (0, 2, 4, 7)
FULL_DIRECTION_INDEX = tuple(range(len(FROZEN_DIRECTIONS)))


@dataclass(frozen=True)
class CameraSpec:
    """One frozen camera in the comparison sample."""

    name: str
    family: str
    M: float
    a: float
    r: float
    theta: float
    phi: float = 0.0
    charge: float = 0.0
    model: str = "static"
    beta: tuple[float, float, float] | None = None
    conditioning: str | None = None

    @property
    def axial(self) -> bool:
        return self.theta == 0.0 or self.theta == math.pi

    @property
    def flat(self) -> bool:
        return self.M == 0.0


def _from_config(name: str, family: str, model: str = "static") -> CameraSpec:
    cfg = CONFIGS[name]
    return CameraSpec(
        name=name,
        family=family,
        M=cfg.M,
        a=cfg.a,
        r=cfg.r_o,
        theta=cfg.theta_o,
        phi=cfg.phi_o,
        charge=cfg.charge,
        model="zamo" if cfg.flat else model,
    )


def _camera(
    name: str,
    family: str,
    M: float,
    a: float,
    r: float,
    theta: float = math.pi / 2,
    phi: float = 0.0,
    charge: float = 0.0,
    model: str = "static",
    beta: tuple[float, float, float] | None = None,
    conditioning: str | None = None,
) -> CameraSpec:
    return CameraSpec(
        name, family, M, a, r, theta, phi, charge, model, beta, conditioning
    )


# C0–C9, including mirrored C3/C5 and the inclined / near-axis views.
PRESET_CAMERAS = tuple(
    _from_config(name, "preset" if name not in ("C3", "C5") else "mirror")
    for name in CONFIG_ORDER
)

AXIAL_CAMERAS = (
    CameraSpec(
        C7_AXIAL.name,
        "axial",
        C7_AXIAL.M,
        C7_AXIAL.a,
        C7_AXIAL.r_o,
        C7_AXIAL.theta_o,
        C7_AXIAL.phi_o,
        C7_AXIAL.charge,
        "static",
    ),
    CameraSpec(
        C7_AXIAL_SOUTH.name,
        "axial",
        C7_AXIAL_SOUTH.M,
        C7_AXIAL_SOUTH.a,
        C7_AXIAL_SOUTH.r_o,
        C7_AXIAL_SOUTH.theta_o,
        C7_AXIAL_SOUTH.phi_o,
        C7_AXIAL_SOUTH.charge,
        "static",
    ),
)

NEAR_AXIS_CAMERAS = (
    _camera("C7_1deg", "near-axis", 1.0, 0.9, 50.0, math.radians(1.0)),
    _camera("C7_0.2deg", "near-axis", 1.0, 0.9, 50.0, math.radians(0.2)),
)

MOVING_CAMERAS = (
    _camera("M_zamo", "moving", 1.0, 0.9, 10.0, model="zamo"),
    _camera("M_static", "moving", 1.0, 0.9, 10.0, model="static"),
    _camera("M_prograde", "moving", 1.0, 0.9, 10.0, model="prograde"),
    _camera("M_retrograde", "moving", 1.0, 0.9, 10.0, model="retrograde"),
    _camera("M_infall", "moving", 1.0, 0.9, 10.0, model="infall"),
    _camera("M_boost", "moving", 1.0, 0.9, 10.0, model="boost", beta=BOOST_BETA),
    _camera("M_infall_ergo", "moving", 1.0, 0.9, 1.8, model="infall"),
    _camera(
        "M_boost_charged",
        "moving",
        1.0,
        -0.7,
        8.0,
        math.radians(63.0),
        0.4,
        0.4,
        "boost",
        BOOST_BETA,
    ),
)

CHARGE_CAMERAS = (
    _camera("RN_plus", "charge", 1.0, 0.0, 10.0, charge=0.4),
    _camera("RN_minus", "charge", 1.0, 0.0, 10.0, charge=-0.4),
    _camera("KN_plus", "charge", 1.0, 0.9, 10.0, 1.1, 0.35, 0.4, "zamo"),
    _camera("KN_minus", "charge", 1.0, 0.9, 10.0, 1.1, 0.35, -0.4, "zamo"),
    _camera("KN_neg_spin", "charge", 1.0, -0.6, 8.0, math.pi / 3, 0.2, 0.5, "zamo"),
)

SPIN_SERIES = (
    _camera("spin_0", "spin-series", 1.0, 0.0, 10.0),
    _camera("spin_0.5", "spin-series", 1.0, 0.5, 10.0),
    _camera("spin_0.9", "spin-series", 1.0, 0.9, 10.0),
)

CHARGE_SERIES = (
    _camera("charge_0", "charge-series", 1.0, 0.0, 10.0, charge=0.0),
    _camera("charge_0.4", "charge-series", 1.0, 0.0, 10.0, charge=0.4),
    _camera("charge_0.8", "charge-series", 1.0, 0.0, 10.0, charge=0.8),
)

INNER_SHELL_CAMERAS = (
    _camera("inner_schw", "inner-shell", 1.0, 0.0, 2.5, model="zamo"),
    _camera("inner_kerr", "inner-shell", 1.0, 0.9, 1.8, model="zamo"),
    _camera("inner_rn", "inner-shell", 1.0, 0.0, 1.8, charge=0.8, model="zamo"),
)

EXTREME_CAMERAS = (
    _camera(
        "extremal_kn",
        "extremal",
        1.0,
        0.6,
        8.0,
        math.pi / 2,
        0.1,
        0.8,
        "zamo",
        conditioning="extremal horizon; ordinary escaped rays remain scored",
    ),
    _camera(
        "near_extremal",
        "near-extremal",
        1.0,
        0.8,
        10.0,
        math.pi / 2,
        0.0,
        0.599999999999999,
        "zamo",
        conditioning=NEAR_EXTREMAL_NOTE,
    ),
)

FULL_CAMERAS = (
    PRESET_CAMERAS
    + AXIAL_CAMERAS
    + NEAR_AXIS_CAMERAS
    + MOVING_CAMERAS
    + CHARGE_CAMERAS
    + SPIN_SERIES
    + CHARGE_SERIES
    + INNER_SHELL_CAMERAS
    + EXTREME_CAMERAS
)

FAST_CAMERAS = (
    PRESET_CAMERAS[0],  # C0 flat
    PRESET_CAMERAS[3],  # C3
    PRESET_CAMERAS[4],  # C4
    PRESET_CAMERAS[5],  # C5 mirror
    PRESET_CAMERAS[7],  # C7 near-axis
    AXIAL_CAMERAS[0],
    MOVING_CAMERAS[0],
    MOVING_CAMERAS[2],
    MOVING_CAMERAS[4],
    MOVING_CAMERAS[5],
    CHARGE_CAMERAS[0],
    CHARGE_CAMERAS[1],
    CHARGE_CAMERAS[2],
    SPIN_SERIES[1],
    CHARGE_SERIES[2],
    INNER_SHELL_CAMERAS[0],
    INNER_SHELL_CAMERAS[1],
    EXTREME_CAMERAS[0],
    EXTREME_CAMERAS[1],
)

ABERRATION_EVENTS = (
    _camera("A_static", "aberration", 1.0, 0.9, 10.0, model="static"),
    _camera("A_prograde", "aberration", 1.0, 0.9, 3.0, model="prograde"),
    _camera("A_retrograde", "aberration", 1.0, 0.9, 10.0, model="retrograde"),
    _camera("A_infall", "aberration", 1.0, 0.9, 1.8, model="infall"),
    _camera("A_infall_kn", "aberration", 1.0, 0.8, 1.8, charge=0.5, model="infall"),
    _camera("A_prograde_qn", "aberration", 1.0, -0.6, 4.0, charge=0.7, model="prograde"),
    _camera(
        "A_boost",
        "aberration",
        1.0,
        -0.7,
        8.0,
        1.1,
        0.4,
        0.0,
        "boost",
        BOOST_BETA,
    ),
)

FAST_ABERRATION_EVENTS = ABERRATION_EVENTS[:3] + ABERRATION_EVENTS[4:5]

ABERRATION_SEEDS = (
    (1.0, 0.2, 0.1),
    (1.0, -0.3, -0.3),
    (-0.2, 0.4, -1.0),
    (-1.0, 0.3, 0.7),
    (0.4, -0.5, 0.2),
    (0.2, 0.8, -0.4),
)

C7_SEQUENCE_DEG = C7_INCLINATION_SEQUENCE_DEG


def handoff_pair(r_o: float) -> tuple[float, float]:
    """Two distinct handoff radii that keep the Cartesian ODE in the sample."""
    first = max(HANDOFF_FACTORS[0] * r_o, r_o + 5.0)
    second = max(HANDOFF_FACTORS[1] * r_o, r_o + 20.0)
    if second <= first:
        second = first + 10.0
    return first, second


def sample_manifest(*, fast: bool = False) -> dict:
    """JSON-serialisable description of the frozen sample."""
    cameras = FAST_CAMERAS if fast else FULL_CAMERAS
    return {
        "name": "m3-cross-chart-fast" if fast else "m3-cross-chart",
        "ordinary_sky_rad": ORDINARY_SKY,
        "shadow_edge_rad": SHADOW_EDGE,
        "near_edge_exclusion_deg": NEAR_EDGE_EXCLUSION_DEG,
        "same_event_sky_rad": SAME_EVENT_SKY,
        "same_event_frequency": SAME_EVENT_FREQUENCY,
        "near_extremal_horizon_gap": NEAR_EXTREMAL_HORIZON_GAP,
        "near_extremal_note": NEAR_EXTREMAL_NOTE,
        "handoff_factors": list(HANDOFF_FACTORS),
        "c7_sequence_deg": list(C7_SEQUENCE_DEG),
        "cameras": [
            {
                "name": camera.name,
                "family": camera.family,
                "M": camera.M,
                "a": camera.a,
                "r": camera.r,
                "theta": camera.theta,
                "phi": camera.phi,
                "charge": camera.charge,
                "model": camera.model,
                "beta": None if camera.beta is None else list(camera.beta),
                "conditioning": camera.conditioning,
                "handoff_r": list(handoff_pair(camera.r)),
            }
            for camera in cameras
        ],
    }
