"""Tolerances fixed by the plan, and the development ladder.

The validation pair and the V4 pair are the plan's values. They are not
adjusted to obtain a pass. ``K_SWITCH`` and ``K_ABS_TOL`` are the absolute
Carter test, set from a calibration on this integrator before the suite
scores any ray:

- principal-null ray, ``K ≈ 0``: ``|ΔK|/E² ≈ 2×10⁻¹⁶``
- small-``K`` family down to ``|K|/E² ≈ 10⁻⁵``: absolute drift stayed at a
  few times ``10⁻¹⁶`` while the relative figure fell through ``10⁻¹⁰``
- stressed off-axis rays: relative Carter drift ``≤ 2×10⁻¹³``, full null
  contraction ``≤ 4×10⁻¹²``

``K_ABS_TOL = 10⁻¹⁰`` is the same order as the plan's fixed relative rule.
It is about ``10⁵`` above the measured ``K ≈ 0`` floor and about ``10⁷``
below a ``10⁻³`` sign-type error. The relative rule still applies whenever
``|K|/(ℓ² E²) ≥ K_SWITCH``. For the flat control, ``ℓ = r_o``.
"""

from __future__ import annotations

# Plan, fixed.
VALIDATION_RTOL = 1e-13
VALIDATION_ATOL = 1e-14
V4_RTOL_LOOSE = 1e-11
V4_RTOL_TIGHT = 1e-13
V3_ANGLE = 1e-8
V4_ANGLE_AT_0_1_DEG = 1e-8
V5_ANGLE = 1e-7
V5_BISECT = 1e-10
V1_ANGLE = 1e-9
K_REL_TOL = 1e-10
H_TOL = 1e-10

# Calibrated absolute Carter test. See the module docstring.
K_SWITCH = 1e-4
K_ABS_TOL = 1e-10

# Development ladder. Every requested rtol is above SciPy's 100*eps floor
# (≈ 2.22e-14), so none of these is silently clamped. The tight rung is the
# validation setting. The cheap render setting is chosen later by the pixel
# rule and recorded in the validation report; it is not one of these rungs
# until that comparison has been run.
LADDER = (
    {"name": "loose", "rtol": 1e-8, "atol": 1e-10},
    {"name": "mid", "rtol": 1e-10, "atol": 1e-12},
    {"name": "tight", "rtol": VALIDATION_RTOL, "atol": VALIDATION_ATOL},
)

# Distinct-method agreement required of the Hamiltonian ODE against the
# quadrature, before the quadrature certifies the renderer. This is tighter
# than the renderer's 1e-8 rad sky rule and inside the working tolerance of
# the ODE at 20 decimal digits.
R5_ODE_ANGLE = 1e-12
# Half a unit in the last place of the 15-decimal printed fixtures, with a
# small margin for a final-digit rounding.
R5_PRINTED_ANGLE = 1e-15
