# simularity-astar

High-precision reference for how a Schwarzschild or Kerr black hole deflects a photon. This is the first piece of milestone 1: an independent solver the renderer will be checked against. It does not draw an image.

The solver is pure mpmath. Every input is converted to the working precision once, at entry. Turning roots are factored before the square root is taken. Kerr sky directions come from quadrature of the separated Hamilton–Jacobi integrals. `reference.kerr_ode` integrates the Boyer–Lindquist Hamiltonian with a Dormand–Prince step and shares no integrator with the quadrature; R5 uses it as a second method. Schwarzschild uses the elliptic orbit integral.

## Setup

Python 3.11 or later. From the repository root:

```bash
pip install -r requirements.txt
```

## Run R1–R5

```bash
python3 -m tests.test_r1_r5
```

The command prints pass or fail for each check and writes `reports/r1_r5.md`. A failing check exits with status 1. The limits are the ones fixed in the milestone plan:

| Check | What is compared | Limit |
|---|---|---|
| R1 | Schwarzschild azimuth against the printed table | ≤ 1e-11 rad |
| R2 | Exact deflection against the strong-deflection approximation | ≤ 1e-5 at ε=1e-6, ≤ 1e-8 at ε=1e-9 |
| R3 | Photon-shell radius, R and ∂R, equatorial and polar | relative ≤ 1e-20, absolute when the target is 0 |
| R4 | Kerr at a=0 against the Schwarzschild elliptic solver, plus the printed meridional rays | ≤ 1e-15 rad |
| R5 | Six printed Kerr sky fixtures, 30-digit against 40-digit, and the distinct ODE | printed ≤ 1e-15, convergence ≤ 1e-20, ODE ≤ 1e-12 |

R5 also launches a principal-null ray and an η=0 separatrix. Those are degenerate polar cases, not part of the printed table.
