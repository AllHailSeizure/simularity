"""Independent high-precision reference for photons in the Kerr–Newman family.

Quadrature of the separated Hamilton–Jacobi integrals, in mpmath. A second
implementation, ``simularity.reference.kerr_ode``, integrates the Boyer–Lindquist
Hamiltonian with a Dormand–Prince step and is used only to certify R5.
The two share no integrator.
"""

WORKING_DPS = 40
CONVERGENCE_DPS = 50
