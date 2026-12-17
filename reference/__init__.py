"""Independent high-precision reference solver.

This package shares no integration code with ``m1``. It uses mpmath quadrature
of the separated Hamilton–Jacobi integrals (and, for Schwarzschild, the
elliptic orbit integral). A second, mathematically distinct implementation
lives in ``reference.kerr_ode`` and is used only to certify R5.
"""

WORKING_DPS = 40
CONVERGENCE_DPS = 50
