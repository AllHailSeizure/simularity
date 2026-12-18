"""Carter and Hamiltonian tolerances used while a ray is integrated.

The validation pair is the plan's candidate for sample rays. It is not
adjusted to obtain a pass. ``K_SWITCH`` and ``K_ABS_TOL`` are the absolute
Carter test, set from a calibration on this integrator:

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

# Plan, fixed. Sample rays request these; SciPy may still clamp rtol.
VALIDATION_RTOL = 1e-13
VALIDATION_ATOL = 1e-14
K_REL_TOL = 1e-10
H_TOL = 1e-10

# Calibrated absolute Carter test. See the module docstring.
K_SWITCH = 1e-4
K_ABS_TOL = 1e-10

# The tolerance ladder, the 512²/1024² comparison and the validation report
# are not part of this component. Sample rays use VALIDATION_RTOL/ATOL above.
