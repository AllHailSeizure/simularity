# Simularity

Simularity traces photons through Schwarzschild and Kerr spacetimes. It includes a high-precision reference solver, a checkerboard renderer and moving-observer frequency maps.

The solver is pure mpmath. Every input is converted to the working precision once, at entry. Turning roots are factored before the square root is taken. Kerr sky directions come from quadrature of the separated Hamilton–Jacobi integrals. `reference.kerr_ode` integrates the Boyer–Lindquist Hamiltonian with a Dormand–Prince step and shares no integrator with the quadrature; R5 uses it as a second method. Schwarzschild uses the elliptic orbit integral.

## Setup

Python 3.11 or later. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest
```

For a runtime-only install from the checkout, use `python -m pip install .`.
The distribution is named `simularity`. Import the renderer from `m1`,
moving observers from `m2` and the reference solver from `reference`.
Generated renders, logs and scientific archives stay out of the package.

Build and check the distributions locally with the development environment active.

```bash
python -m build
python -m twine check --strict dist/*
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

## Milestone 2 moving observers

Use radians and geometrized units. An event takes `M, a, r, theta, phi` and
defaults to the equator at zero azimuth. Stay outside the outer horizon and
off the coordinate poles. For flat space set both M and a to zero and use
positive r. The observer models are `zamo`, `static`, `prograde`, `retrograde`,
`infall`, and `boost`. Only the last takes an explicit local ZAMO velocity
in r, θ, φ order. Circular orbits require the equator and a radius above
the corresponding photon orbit. The `stable` flag includes the marginal ISCO.

This small diagnostic runs independently of the production table in #19.

```python
from math import radians
from m2.observer import Event, Observer
from m2.render import export, trace

camera = Observer(Event(1, 0.9, 8), "boost", beta=(0.2, 0.1, -0.3))
ray, g = trace(camera, (1, 0, 0))  # looking radially outward
fields = export("scratch/moving", camera, 16, radians(90))
```

Directions point to sources in the observer's spatial frame. The default
image looks inward with right along +φ and up along −θ. Pass `outward=True`
to rotate by π about the up axis. The future photon has local components
(1, −n), so for a static emitter at infinity g = 1/E. In flat space this is
1/[γ(1 − β·n)] with n measured in the moving frame.

Each directory contains a checkerboard PNG and diagnostic heatmaps with
linear per-field ranges in `metadata.json`. Use `fields.npz` for measurements.
Its float64 arrays are `theta` and `phi` at infinity, `g`, bolometric intensity
ratio `g4`, and `temperature_ratio`. All five are NaN outside `escaped`.
The string array `ray_class` distinguishes `captured`, `critical`, `unresolved`
and `escaped`. Critical trajectories approach or remain on an accessible
spherical photon orbit. Candidate double roots are refined at 50 decimal
digits with a residual allowance of 16 binary64 epsilons relative to the
sum of absolute polynomial terms. An unresolved ray fails validation.

Each export checks the embedded identity before reusing an archive. Use
separate directories to retain different views, resolutions or tolerance
pairs. Pass `resume=False` to force a fresh frame.

### M2 validation

```bash
python -m pytest
python -m m2.validate
python -m m2.validate scratch/moving/fields.npz --output scratch/moving/report.md
```

The second command writes `reports/m2.md`. The third adds manual archive
checks for masks, class counts, emission identities and static Schwarzschild
frequencies. Both return nonzero on failure. Same-event tests compare
individual rays against the ZAMO sky using a 0.1° exclusion in both frames,
padded by one maximum curve sample spacing. The usual frame residual limit
is 1e-12. Only the near-horizon (a = 0.9, r = 1.4359) and high-boost
(β = 0.99999) stress fixtures use 1e-9 because large coordinate components
amplify roundoff in the metric contraction. Full production frames and
cheap-versus-tight convergence remain part of #19.
