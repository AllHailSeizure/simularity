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

## Camera and renderer

`m1` is the static-observer camera and the canonical Boyer–Lindquist renderer. The observer is `u = ∂_t / sqrt(-g_tt)`, outside the ergosphere. The tetrad has `e_(r)^r`, `e_(θ)^θ` and `e_(φ)^φ` positive. The optical axis points along `-e_(r)`, image `+x` along `+e_(φ)` and image `+y` along `-e_(θ)`. Photon normalisation is `-p · u_o = 1`. The integrated momentum is the physical photon's, traced backwards.

Configurations C0–C9 live in `m1.configs`. C0 is Minkowski: `M = a = 0`, with `r_o = 50` in the fiducial length, and every ray escapes. C6, C7 and C9 record the horizontal critical-curve edges recomputed by a continuous photon-shell bisection. The checkerboard (tile count, seams, poles, labels, sampling, encoding, and the separate class mask) is fixed in the same module.

Escaped rays are integrated with SciPy `DOP853` through the strong field and then continued to `u = 0` with `dw/ds = Bu + 3MKu² − 2a²Qu³`. Classification comes from Carter's radial potential `R(r)`, not from where an integration stopped. Colatitude is measured from the nearer pole, and a pole crossing adds `π` to `φ`.

## Run R1–R5 and V1–V13

```bash
python3 -m m1
```

One command runs the reference checks and the renderer checks for C0–C9. It prints pass or fail for each check and configuration, and writes `reports/validation_report.md`. A failing check exits with status 1. The thresholds are the ones fixed in the milestone plan; the run does not loosen them.

The tolerance ladder is three 512² renders of every configuration (loose, mid, and the validation setting `rtol=1e-13`, `atol=1e-14`). The cheap render setting is the cheapest rung that meets the pixel rule on C3 and C4 against the tight render: zero colour differences away from the shadow edge, and at most 1% of shadow-edge pixels. Class masks are compared separately.

`scripts/render_final.py` renders the 1024² images at the calibrated cheap setting and at the validation setting, and applies the same pixel rule. It does not lower the resolution, the tolerance, or the sample.

## Run the renderer checks

```bash
python3 -m tests.test_renderer_and_tail
```

The command prints pass or fail for each check and writes `reports/renderer_components.md`. It covers the flat-space identity, the C1 impact-parameter directions, conserved quantities and the Hamiltonian residual, the tail at three handoff radii, `η < 0` capture and escape, meridional pole crossings, and the C4/C7 rays against the reference solver. A failing check exits with status 1.
