# M2 production report

Validated 17-view moving-observer renders for issue #19, using the native C++20 Cartesian Kerr–Schild engine (`backend="cpp"`).

## Hardware and software

- CPU: Intel(R) Xeon(R) Processor
- Logical cores: 4
- Workers: 4
- OS: Linux-6.12.120+-x86_64-with-glibc2.39
- Python: 3.12.3
- Backend: `cpp`
- Package version: 0.2.0
- Git revision: `fc3d7aee610c1cb930181530d5636fa1fee6bded`
- Source digest: `22f0d8f560569e240709d09385d83c4a441ccfa805dcbb90ca643aff84b21b91`

## Frozen configuration

Horizontal field of view 100°. Charge 0. Camera convention: inward optical axis `-e_(r)`, image `+x` along `+e_(φ)`, image `+y` along `-e_(θ)`. Outward companions use an exact 180° yaw. Cheap tolerance is the calibrated `mid` rung `rtol=1e-10`, `atol=1e-12`. Tight tolerance is `rtol=1e-13`, `atol=1e-14`.

D4 sits on the Schwarzschild ISCO and is labeled marginally stable. FOV clipping on D4, D8, D10, D10_outward and D11 is accepted, matching Perturabo's audit. The three outward companions are retained so the escaping sky remains visible even when the shadow is outside the inward frame.

| ID | M | a/M | r/M | θ_o | charge | Observer | β (r, θ, φ) | Optical axis | Image axes | Boost vs camera | Stability | FOV clipping |
|---|---:|---:|---:|---:|---:|---|---|---|---|---|---|---|
| D0 | 0 | — | 10 | 90° | 0 | static (coincides with ZAMO in Minkowski space) | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | none; β = 0 | n/a (flat control) | not expected; empty sky, no shadow |
| D1 | 0 | — | 10 | 90° | 0 | local Lorentz boost β = 0.8 | (0.8, 0, 0) | -e_(r) | +x = +e_(φ), +y = -e_(θ) | β = (0.8, 0, 0) along +e_(r), opposite the inward optical axis -e_(r); the camera looks against the boost | n/a (flat control) | not expected; empty sky, no shadow |
| D_flat_longitudinal | 0 | — | 10 | 90° | 0 | local Lorentz boost β = 0.8 | (0, 0, 0.8) | -e_(r) | +x = +e_(φ), +y = -e_(θ) | β = (0, 0, 0.8) along +e_(φ), which is image +x for the inward camera | n/a (flat control) | not expected; empty sky, no shadow |
| D2 | 1 | 0 | 10 | 90° | 0 | static | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | none; static observer, β_φ cancels frame dragging (zero here) | static worldline outside the photon sphere | not expected at r = 10M with a 100° field |
| D3 | 1 | 0 | 10 | 90° | 0 | radial infall from rest at infinity (E = 1, L = 0) | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | β along -e_(r), toward the hole and along the inward optical axis | n/a (infalling geodesic) | not expected at r = 10M with a 100° field |
| D4 | 1 | 0 | 6 | 90° | 0 | prograde circular geodesic | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | β along +e_(φ), image +x for the inward camera | marginally stable Schwarzschild ISCO at r = 6M | accepted; Perturabo's audit found the shadow clipped on a 100° inward frame |
| D5 | 1 | 0 | 2.5 | 90° | 0 | radial infall from rest at infinity (E = 1, L = 0) | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | β along -e_(r), toward the hole and along the inward optical axis | n/a (infalling geodesic) | not expected; inward aberration keeps the shadow inside the 100° frame |
| D5_outward | 1 | 0 | 2.5 | 90° | 0 | radial infall from rest at infinity (E = 1, L = 0) | named model | +e_(r) | +x = -e_(φ), +y = -e_(θ) | β along -e_(r), opposite the outward optical axis +e_(r) | n/a (infalling geodesic) | accepted; companion is retained as a radial-g check of the escaping sky |
| D6 | 1 | 0.9 | 10 | 90° | 0 | static | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | static boost against ZAMO frame dragging, along -e_(φ) | static worldline outside the ergosphere | not expected at r = 10M with a 100° field |
| D7 | 1 | 0.9 | 10 | 90° | 0 | ZAMO / LNRF | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | none; β = 0 by definition | n/a (ZAMO congruence) | not expected at r = 10M with a 100° field |
| D8 | 1 | 0.9 | 3 | 90° | 0 | prograde circular geodesic | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | β along +e_(φ), image +x for the inward camera | stable; r = 3M lies outside the prograde ISCO ≈ 2.321M | accepted; Perturabo's audit found the shadow clipped on a 100° inward frame |
| D9 | 1 | 0.9 | 10 | 90° | 0 | retrograde circular geodesic | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | β along -e_(φ), image -x for the inward camera | stable; r = 10M lies outside the retrograde ISCO ≈ 8.717M | not expected at r = 10M with a 100° field |
| D10 | 1 | 0.9 | 1.8 | 90° | 0 | ZAMO / LNRF | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | none; β = 0 by definition | n/a (ZAMO congruence) | accepted; inward 100° frame is capture-dominated inside the ergosphere |
| D10_outward | 1 | 0.9 | 1.8 | 90° | 0 | ZAMO / LNRF | named model | +e_(r) | +x = -e_(φ), +y = -e_(θ) | none; β = 0 by definition | n/a (ZAMO congruence) | accepted; outward shadow edge is clipped on the 100° frame |
| D11 | 1 | 0.9 | 1.8 | 90° | 0 | radial infall from rest at infinity (E = 1, L = 0) | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | β along -e_(r), toward the hole and along the inward optical axis | n/a (infalling geodesic) | accepted; inward shadow is clipped on the right of the 100° frame |
| D11_outward | 1 | 0.9 | 1.8 | 90° | 0 | radial infall from rest at infinity (E = 1, L = 0) | named model | +e_(r) | +x = -e_(φ), +y = -e_(θ) | β along -e_(r), opposite the outward optical axis +e_(r) | n/a (infalling geodesic) | accepted; companion is retained as a radial-g check of the escaping sky |
| D_off_equatorial | 1 | 0.9 | 10 | 60° | 0 | ZAMO / LNRF | named model | -e_(r) | +x = +e_(φ), +y = -e_(θ) | none; β = 0 by definition | n/a (ZAMO congruence) | not expected at r = 10M with a 100° field |

## Regenerating float64 fields

Git stores the 1024² PNG diagnostics and this report. Full-precision archives are regenerated locally after `pip install simularity`. An installed wheel writes under the current directory; `--output-dir` selects another writable directory. A checkout of this repository still defaults to the repository root:

```bash
python3 -m m2.production --fields-only --size 1024 --pass cheap
python3 -m m2.production --fields-only --size 1024 --pass tight --output-dir .
```

Python:

```python
from m2.configs import M2_FOV, M2_VIEWS, CHEAP
from m2.production import camera_for, frame_directory
from m3.render import export

for view in M2_VIEWS:
    camera, _ = camera_for(view)
    export(
        frame_directory(1024, view['name'], 'cheap'),
        camera,
        1024,
        M2_FOV,
        outward=view['outward'],
        rtol=CHEAP['rtol'],
        atol=CHEAP['atol'],
        backend='cpp',
    )
```

Each export writes `fields.npz` with float64 `theta`, `phi`, `g`, `g4` and `temperature_ratio`, plus `ray_class` and the checkerboard.

## #18 analytic validation

- Result: PASS

| Check | Value | Limit | Result |
|---|---:|---:|---|
| bl frame orthonormality | 6.21725e-15 | 1e-12 | PASS |
| bl frame velocity norm | 4.55191e-15 | 1e-12 | PASS |
| bl SR Doppler | 1.11022e-16 | 1e-12 | PASS |
| bl SR aberration (rad) | 6.23647e-16 | 1e-12 | PASS |
| bl unresolved static pixels | 0 | 0 | PASS |
| bl Schwarzschild static g | 0 | 1e-12 | PASS |
| bl Schwarzschild static g4 | 0 | 1e-12 | PASS |
| bl Schwarzschild static temperature_ratio | 0 | 1e-12 | PASS |
| bl Schwarzschild infall | 1.11022e-16 | 1e-12 | PASS |
| bl Reissner–Nordström static | 1.11022e-16 | 1e-12 | PASS |
| bl Reissner–Nordström infall | 2.22045e-16 | 1e-12 | PASS |
| bl circular geodesic | 4.44089e-16 | 1e-12 | PASS |
| bl orbit stability mismatch | 0 | 0 | PASS |
| bl near horizon orthonormality | 4.29941e-11 | 1e-09 | PASS |
| bl near horizon velocity norm | 4.29941e-11 | 1e-09 | PASS |
| bl high boost orthonormality | 5.50249e-12 | 1e-09 | PASS |
| bl high boost velocity norm | 7.43849e-14 | 1e-09 | PASS |
| bl ZAMO dragging | 2.77556e-17 | 1e-12 | PASS |
| bl nonpositive energy failures | 0 | 0 | PASS |
| bl trapped ray failures | 0 | 0 | PASS |
| bl critical ray failures | 0 | 0 | PASS |
| bl unresolved ergosphere pixels | 0 | 0 | PASS |
| bl class mismatches | 0 | 0 | PASS |
| bl unresolved paired rays | 0 | 0 | PASS |
| bl static sky (rad) | 8.08338e-15 | 1e-08 | PASS |
| bl static Doppler | 4.44089e-16 | 1e-10 | PASS |
| bl static missing escaped pairs | 0 | 0 | PASS |
| bl prograde sky (rad) | 1.31269e-13 | 1e-08 | PASS |
| bl prograde Doppler | 2.22045e-16 | 1e-10 | PASS |
| bl prograde missing escaped pairs | 0 | 0 | PASS |
| bl retrograde sky (rad) | 1.68458e-14 | 1e-08 | PASS |
| bl retrograde Doppler | 4.44089e-16 | 1e-10 | PASS |
| bl retrograde missing escaped pairs | 0 | 0 | PASS |
| bl infall sky (rad) | 1.13664e-13 | 1e-08 | PASS |
| bl infall Doppler | 1.33227e-15 | 1e-10 | PASS |
| bl infall missing escaped pairs | 0 | 0 | PASS |
| bl boost sky (rad) | 1.37834e-14 | 1e-08 | PASS |
| bl boost Doppler | 6.66134e-16 | 1e-10 | PASS |
| bl boost missing escaped pairs | 0 | 0 | PASS |
| cpp frame orthonormality | 3.77476e-15 | 1e-12 | PASS |
| cpp frame velocity norm | 2.22045e-15 | 1e-12 | PASS |
| cpp SR Doppler | 2.22045e-16 | 1e-12 | PASS |
| cpp SR aberration (rad) | 1.86896e-14 | 1e-12 | PASS |
| cpp unresolved static pixels | 0 | 0 | PASS |
| cpp Schwarzschild static g | 2.22045e-16 | 1e-12 | PASS |
| cpp Schwarzschild static g4 | 8.88178e-16 | 1e-12 | PASS |
| cpp Schwarzschild static temperature_ratio | 2.22045e-16 | 1e-12 | PASS |
| cpp Schwarzschild infall | 7.34413e-12 | 1e-10 | PASS |
| cpp Reissner–Nordström static | 2.22045e-16 | 1e-12 | PASS |
| cpp Reissner–Nordström infall | 1.11022e-16 | 1e-12 | PASS |
| cpp circular geodesic | 4.44089e-16 | 1e-12 | PASS |
| cpp near horizon orthonormality | 1.80768e-11 | 1e-09 | PASS |
| cpp near horizon velocity norm | 2.05613e-12 | 1e-09 | PASS |
| cpp high boost orthonormality | 6.77369e-12 | 1e-09 | PASS |
| cpp high boost velocity norm | 3.92131e-13 | 1e-09 | PASS |
| cpp ZAMO angular momentum | 1.34907e-15 | 1e-12 | PASS |
| cpp ZAMO dragging | 8.32667e-17 | 1e-12 | PASS |
| cpp unresolved ergosphere pixels | 0 | 0 | PASS |
| cpp class mismatches | 0 | 0 | PASS |
| cpp unresolved paired rays | 0 | 0 | PASS |
| cpp static sky (rad) | 5.29876e-15 | 1e-08 | PASS |
| cpp static Doppler | 4.44089e-16 | 1e-10 | PASS |
| cpp static missing escaped pairs | 0 | 0 | PASS |
| cpp prograde sky (rad) | 6.32492e-13 | 1e-08 | PASS |
| cpp prograde Doppler | 4.44089e-16 | 1e-10 | PASS |
| cpp prograde missing escaped pairs | 0 | 0 | PASS |
| cpp retrograde sky (rad) | 2.49387e-14 | 1e-08 | PASS |
| cpp retrograde Doppler | 2.22045e-16 | 1e-10 | PASS |
| cpp retrograde missing escaped pairs | 0 | 0 | PASS |
| cpp infall sky (rad) | 9.56711e-13 | 1e-08 | PASS |
| cpp infall Doppler | 1.44329e-15 | 1e-10 | PASS |
| cpp infall missing escaped pairs | 0 | 0 | PASS |
| cpp boost sky (rad) | 9.64839e-15 | 1e-08 | PASS |
| cpp boost Doppler | 6.66134e-16 | 1e-10 | PASS |
| cpp boost missing escaped pairs | 0 | 0 | PASS |

## 512² calibration / validation

- Wall time: 407.262 s (0.1131 h)
- Core-hours: 0.33512
- Workers: 4

| View | Pass | Wall (s) | Core-hours | Escaped | Captured | Critical | Unresolved | g min | g max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D0 | cheap | 5.826 | 0.00285 | 262144 | 0 | 0 | 0 | 1 | 1 |
| D0 | tight | 6.269 | 0.00338 | 262144 | 0 | 0 | 0 | 1 | 1 |
| D1 | cheap | 6.040 | 0.00292 | 262144 | 0 | 0 | 0 | 0.333334 | 0.425892 |
| D1 | tight | 6.374 | 0.00333 | 262144 | 0 | 0 | 0 | 0.333334 | 0.425892 |
| D_flat_longitudinal | cheap | 6.136 | 0.00290 | 262144 | 0 | 0 | 0 | 0.37213 | 1.54775 |
| D_flat_longitudinal | tight | 6.509 | 0.00334 | 262144 | 0 | 0 | 0 | 0.37213 | 1.54775 |
| D2 | cheap | 10.850 | 0.00849 | 222176 | 39968 | 0 | 0 | 1.11803 | 1.11803 |
| D2 | tight | 16.041 | 0.01396 | 222176 | 39968 | 0 | 0 | 1.11803 | 1.11803 |
| D3 | cheap | 10.548 | 0.00780 | 248036 | 14108 | 0 | 0 | 1.29623 | 1.74491 |
| D3 | tight | 14.876 | 0.01259 | 248036 | 14108 | 0 | 0 | 1.29623 | 1.74491 |
| D4 | cheap | 8.152 | 0.00592 | 144422 | 117722 | 0 | 0 | 0.767087 | 1.57549 |
| D4 | tight | 11.426 | 0.00972 | 144422 | 117722 | 0 | 0 | 0.767087 | 1.57549 |
| D5 | cheap | 7.639 | 0.00537 | 171472 | 90672 | 0 | 0 | 1.84183 | 3.35073 |
| D5 | tight | 10.954 | 0.00905 | 171472 | 90672 | 0 | 0 | 1.84183 | 3.35073 |
| D5_outward | cheap | 8.213 | 0.00529 | 262144 | 0 | 0 | 0 | 0.527865 | 0.686312 |
| D5_outward | tight | 10.864 | 0.00827 | 262144 | 0 | 0 | 0 | 0.527865 | 0.686312 |
| D6 | cheap | 16.149 | 0.01394 | 222742 | 39402 | 0 | 0 | 1.11803 | 1.11803 |
| D6 | tight | 23.304 | 0.02227 | 222742 | 39402 | 0 | 0 | 1.11803 | 1.11803 |
| D7 | cheap | 15.745 | 0.01369 | 222586 | 39558 | 0 | 0 | 1.10094 | 1.13521 |
| D7 | tight | 23.533 | 0.02237 | 222586 | 39558 | 0 | 0 | 1.10094 | 1.13521 |
| D8 | cheap | 10.683 | 0.00903 | 130670 | 131474 | 0 | 0 | 0.741204 | 1.30097 |
| D8 | tight | 16.542 | 0.01545 | 130670 | 131474 | 0 | 0 | 0.741204 | 1.30097 |
| D9 | cheap | 15.543 | 0.01361 | 222704 | 39440 | 0 | 0 | 0.810737 | 1.44764 |
| D9 | tight | 22.952 | 0.02188 | 222704 | 39440 | 0 | 0 | 0.810737 | 1.44764 |
| D10 | cheap | 2.400 | 0.00090 | 0 | 262144 | 0 | 0 | — | — |
| D10 | tight | 2.354 | 0.00087 | 0 | 262144 | 0 | 0 | — | — |
| D10_outward | cheap | 9.430 | 0.00728 | 164528 | 97616 | 0 | 0 | 1.54908 | 7.87372 |
| D10_outward | tight | 14.070 | 0.01240 | 164528 | 97616 | 0 | 0 | 1.54908 | 7.87372 |
| D11 | cheap | 8.322 | 0.00635 | 136028 | 126116 | 0 | 0 | 1.27233 | 6.53291 |
| D11 | tight | 12.562 | 0.01094 | 136028 | 126116 | 0 | 0 | 1.27233 | 6.53291 |
| D11_outward | cheap | 11.503 | 0.00876 | 262144 | 0 | 0 | 0 | 0.486834 | 0.823696 |
| D11_outward | tight | 16.445 | 0.01432 | 262144 | 0 | 0 | 0 | 0.486834 | 0.823696 |
| D_off_equatorial | cheap | 15.717 | 0.01377 | 223932 | 38212 | 0 | 0 | 1.10297 | 1.13259 |
| D_off_equatorial | tight | 23.290 | 0.02212 | 223932 | 38212 | 0 | 0 | 1.10297 | 1.13259 |

### Cheap versus tight

Class masks, unresolved counts, and sky-angle differences are the integrator comparison. Sky angles use the intersection of escaped rays after excluding pixels within 0.1° of the critical curve. After that exclusion the compared population is scored at the M3 shadow-edge bound of 1e-7 rad; pixels that still exceed the ordinary 1e-8 rad bound are counted separately and lie near the critical curve. Cheap/tight `g` agreement is a plumbing check only.

| View | Class diffs | Unresolved cheap/tight | Escaped intersection | Excluded ≥0.1° | Compared | Max sky angle (rad) | n > 1e-8 | n > 1e-7 | g plumbing max rel | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| D0 | 0 | 0/0 | 262144 | 0 | 262144 | 2.520e-11 | 0 | 0 | 0.000e+00 | PASS |
| D1 | 0 | 0/0 | 262144 | 0 | 262144 | 1.001e-14 | 0 | 0 | 0.000e+00 | PASS |
| D_flat_longitudinal | 0 | 0/0 | 262144 | 0 | 262144 | 1.150e-11 | 0 | 0 | 0.000e+00 | PASS |
| D2 | 0 | 0/0 | 222176 | 448 | 221728 | 8.870e-10 | 0 | 0 | 0.000e+00 | PASS |
| D3 | 0 | 0/0 | 248036 | 212 | 247824 | 7.375e-10 | 0 | 0 | 0.000e+00 | PASS |
| D4 | 0 | 0/0 | 144422 | 1012 | 143410 | 2.750e-09 | 0 | 0 | 0.000e+00 | PASS |
| D5 | 0 | 0/0 | 171472 | 1004 | 170468 | 9.452e-11 | 0 | 0 | 0.000e+00 | PASS |
| D5_outward | 0 | 0/0 | 262144 | 0 | 262144 | 6.967e-12 | 0 | 0 | 0.000e+00 | PASS |
| D6 | 0 | 0/0 | 222742 | 526 | 222216 | 1.621e-08 | 37 | 0 | 0.000e+00 | PASS |
| D7 | 0 | 0/0 | 222586 | 514 | 222072 | 1.657e-08 | 40 | 0 | 0.000e+00 | PASS |
| D8 | 0 | 0/0 | 130670 | 570 | 130100 | 2.447e-08 | 178 | 0 | 0.000e+00 | PASS |
| D9 | 0 | 0/0 | 222704 | 550 | 222154 | 1.294e-08 | 18 | 0 | 0.000e+00 | PASS |
| D10 | 0 | 0/0 | 0 | 0 | 0 | 0.000e+00 | 0 | 0 | 0.000e+00 | PASS |
| D10_outward | 0 | 0/0 | 164528 | 732 | 163796 | 1.336e-09 | 0 | 0 | 0.000e+00 | PASS |
| D11 | 0 | 0/0 | 136028 | 694 | 135334 | 1.258e-08 | 4 | 0 | 0.000e+00 | PASS |
| D11_outward | 0 | 0/0 | 262144 | 0 | 262144 | 1.471e-11 | 0 | 0 | 0.000e+00 | PASS |
| D_off_equatorial | 0 | 0/0 | 223932 | 514 | 223418 | 1.579e-08 | 20 | 0 | 0.000e+00 | PASS |

## 1024² publication

- Wall time: 1725.857 s (0.4794 h)
- Core-hours: 1.40067
- Workers: 4

| View | Pass | Wall (s) | Core-hours | Escaped | Captured | Critical | Unresolved | g min | g max |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D0 | cheap | 26.057 | 0.01278 | 1048576 | 0 | 0 | 0 | 1 | 1 |
| D0 | tight | 30.368 | 0.01517 | 1048576 | 0 | 0 | 0 | 1 | 1 |
| D1 | cheap | 27.439 | 0.01225 | 1048576 | 0 | 0 | 0 | 0.333334 | 0.425981 |
| D1 | tight | 32.600 | 0.01509 | 1048576 | 0 | 0 | 0 | 0.333334 | 0.425981 |
| D_flat_longitudinal | cheap | 27.399 | 0.01236 | 1048576 | 0 | 0 | 0 | 0.372073 | 1.54874 |
| D_flat_longitudinal | tight | 31.795 | 0.01598 | 1048576 | 0 | 0 | 0 | 0.372073 | 1.54874 |
| D2 | cheap | 49.621 | 0.03543 | 888876 | 159700 | 0 | 0 | 1.11803 | 1.11803 |
| D2 | tight | 65.744 | 0.05596 | 888876 | 159700 | 0 | 0 | 1.11803 | 1.11803 |
| D3 | cheap | 42.188 | 0.03131 | 992140 | 56436 | 0 | 0 | 1.29595 | 1.74497 |
| D3 | tight | 61.465 | 0.05141 | 992140 | 56436 | 0 | 0 | 1.29595 | 1.74497 |
| D4 | cheap | 35.013 | 0.02514 | 577748 | 470828 | 0 | 0 | 0.767001 | 1.57617 |
| D4 | tight | 49.344 | 0.04090 | 577748 | 470828 | 0 | 0 | 0.767001 | 1.57617 |
| D5 | cheap | 32.475 | 0.02245 | 685880 | 362696 | 0 | 0 | 1.84071 | 3.35069 |
| D5 | tight | 47.177 | 0.03861 | 685880 | 362696 | 0 | 0 | 1.84071 | 3.35069 |
| D5_outward | cheap | 35.221 | 0.02245 | 1048576 | 0 | 0 | 0 | 0.527864 | 0.686468 |
| D5_outward | tight | 50.470 | 0.03748 | 1048576 | 0 | 0 | 0 | 0.527864 | 0.686468 |
| D6 | cheap | 68.963 | 0.06116 | 890950 | 157626 | 0 | 0 | 1.11803 | 1.11803 |
| D6 | tight | 99.902 | 0.09538 | 890950 | 157626 | 0 | 0 | 1.11803 | 1.11803 |
| D7 | cheap | 66.087 | 0.05761 | 890308 | 158268 | 0 | 0 | 1.10093 | 1.13522 |
| D7 | tight | 97.218 | 0.09231 | 890308 | 158268 | 0 | 0 | 1.10093 | 1.13522 |
| D8 | cheap | 45.282 | 0.03805 | 522722 | 525854 | 0 | 0 | 0.741095 | 1.30307 |
| D8 | tight | 68.512 | 0.06441 | 522722 | 525854 | 0 | 0 | 0.741095 | 1.30307 |
| D9 | cheap | 63.173 | 0.05492 | 890806 | 157770 | 0 | 0 | 0.810665 | 1.44787 |
| D9 | tight | 94.146 | 0.08956 | 890806 | 157770 | 0 | 0 | 0.810665 | 1.44787 |
| D10 | cheap | 9.597 | 0.00358 | 0 | 1048576 | 0 | 0 | — | — |
| D10 | tight | 10.519 | 0.00385 | 0 | 1048576 | 0 | 0 | — | — |
| D10_outward | cheap | 39.185 | 0.02991 | 658102 | 390474 | 0 | 0 | 1.54875 | 7.84842 |
| D10_outward | tight | 57.518 | 0.05101 | 658102 | 390474 | 0 | 0 | 1.54875 | 7.84842 |
| D11 | cheap | 33.540 | 0.02559 | 544170 | 504406 | 0 | 0 | 1.27165 | 6.55282 |
| D11 | tight | 50.830 | 0.04417 | 544170 | 504406 | 0 | 0 | 1.27165 | 6.55282 |
| D11_outward | cheap | 46.908 | 0.03607 | 1048576 | 0 | 0 | 0 | 0.486833 | 0.823982 |
| D11_outward | tight | 70.105 | 0.06071 | 1048576 | 0 | 0 | 0 | 0.486833 | 0.823982 |
| D_off_equatorial | cheap | 63.368 | 0.05587 | 895650 | 152926 | 0 | 0 | 1.10297 | 1.13259 |
| D_off_equatorial | tight | 96.631 | 0.09176 | 895650 | 152926 | 0 | 0 | 1.10297 | 1.13259 |

### Cheap versus tight

Class masks, unresolved counts, and sky-angle differences are the integrator comparison. Sky angles use the intersection of escaped rays after excluding pixels within 0.1° of the critical curve. After that exclusion the compared population is scored at the M3 shadow-edge bound of 1e-7 rad; pixels that still exceed the ordinary 1e-8 rad bound are counted separately and lie near the critical curve. Cheap/tight `g` agreement is a plumbing check only.

| View | Class diffs | Unresolved cheap/tight | Escaped intersection | Excluded ≥0.1° | Compared | Max sky angle (rad) | n > 1e-8 | n > 1e-7 | g plumbing max rel | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| D0 | 0 | 0/0 | 1048576 | 0 | 1048576 | 2.553e-11 | 0 | 0 | 0.000e+00 | PASS |
| D1 | 0 | 0/0 | 1048576 | 0 | 1048576 | 1.036e-14 | 0 | 0 | 0.000e+00 | PASS |
| D_flat_longitudinal | 0 | 0/0 | 1048576 | 0 | 1048576 | 1.152e-11 | 0 | 0 | 0.000e+00 | PASS |
| D2 | 0 | 0/0 | 888876 | 1980 | 886896 | 7.420e-10 | 0 | 0 | 0.000e+00 | PASS |
| D3 | 0 | 0/0 | 992140 | 864 | 991276 | 9.193e-10 | 0 | 0 | 0.000e+00 | PASS |
| D4 | 0 | 0/0 | 577748 | 4194 | 573554 | 3.455e-09 | 0 | 0 | 0.000e+00 | PASS |
| D5 | 0 | 0/0 | 685880 | 4000 | 681880 | 9.448e-11 | 0 | 0 | 0.000e+00 | PASS |
| D5_outward | 0 | 0/0 | 1048576 | 0 | 1048576 | 7.038e-12 | 0 | 0 | 0.000e+00 | PASS |
| D6 | 0 | 0/0 | 890950 | 2092 | 888858 | 1.827e-08 | 144 | 0 | 0.000e+00 | PASS |
| D7 | 0 | 0/0 | 890308 | 2082 | 888226 | 1.768e-08 | 152 | 0 | 0.000e+00 | PASS |
| D8 | 0 | 0/0 | 522722 | 2316 | 520406 | 2.884e-08 | 734 | 0 | 0.000e+00 | PASS |
| D9 | 0 | 0/0 | 890806 | 2258 | 888548 | 1.491e-08 | 82 | 0 | 0.000e+00 | PASS |
| D10 | 0 | 0/0 | 0 | 0 | 0 | 0.000e+00 | 0 | 0 | 0.000e+00 | PASS |
| D10_outward | 0 | 0/0 | 658102 | 2900 | 655202 | 1.126e-09 | 0 | 0 | 0.000e+00 | PASS |
| D11 | 0 | 0/0 | 544170 | 2886 | 541284 | 1.353e-08 | 6 | 0 | 0.000e+00 | PASS |
| D11_outward | 0 | 0/0 | 1048576 | 0 | 1048576 | 1.490e-11 | 0 | 0 | 0.000e+00 | PASS |
| D_off_equatorial | 0 | 0/0 | 895650 | 1978 | 893672 | 1.604e-08 | 61 | 0 | 0.000e+00 | PASS |

## Totals

- 512² render wall time: 407.262 s (0.1131 h) on 4 workers, 0.33512 core-hours
- 1024² render wall time: 1725.857 s (0.4794 h) on 4 workers, 1.40067 core-hours
- Combined process wall time, including #18 checks and cheap-versus-tight scoring: 5004.593 s (1.3902 h)
- Combined core-hours: 2.53304
- 512² validation: PASS
- 1024² publication: PASS
- #18 analytic checks: PASS

## Publication images

1024² cheap checkerboards and frequency-shift heatmaps:

- `D0`: `renders/m2/1024/D0_cheap.png`, `renders/m2/1024/D0_cheap_g.png`, `renders/m2/1024/D0_cheap_g4.png`
- `D1`: `renders/m2/1024/D1_cheap.png`, `renders/m2/1024/D1_cheap_g.png`, `renders/m2/1024/D1_cheap_g4.png`
- `D_flat_longitudinal`: `renders/m2/1024/D_flat_longitudinal_cheap.png`, `renders/m2/1024/D_flat_longitudinal_cheap_g.png`, `renders/m2/1024/D_flat_longitudinal_cheap_g4.png`
- `D2`: `renders/m2/1024/D2_cheap.png`, `renders/m2/1024/D2_cheap_g.png`, `renders/m2/1024/D2_cheap_g4.png`
- `D3`: `renders/m2/1024/D3_cheap.png`, `renders/m2/1024/D3_cheap_g.png`, `renders/m2/1024/D3_cheap_g4.png`
- `D4`: `renders/m2/1024/D4_cheap.png`, `renders/m2/1024/D4_cheap_g.png`, `renders/m2/1024/D4_cheap_g4.png`
- `D5`: `renders/m2/1024/D5_cheap.png`, `renders/m2/1024/D5_cheap_g.png`, `renders/m2/1024/D5_cheap_g4.png`
- `D5_outward`: `renders/m2/1024/D5_outward_cheap.png`, `renders/m2/1024/D5_outward_cheap_g.png`, `renders/m2/1024/D5_outward_cheap_g4.png`
- `D6`: `renders/m2/1024/D6_cheap.png`, `renders/m2/1024/D6_cheap_g.png`, `renders/m2/1024/D6_cheap_g4.png`
- `D7`: `renders/m2/1024/D7_cheap.png`, `renders/m2/1024/D7_cheap_g.png`, `renders/m2/1024/D7_cheap_g4.png`
- `D8`: `renders/m2/1024/D8_cheap.png`, `renders/m2/1024/D8_cheap_g.png`, `renders/m2/1024/D8_cheap_g4.png`
- `D9`: `renders/m2/1024/D9_cheap.png`, `renders/m2/1024/D9_cheap_g.png`, `renders/m2/1024/D9_cheap_g4.png`
- `D10`: `renders/m2/1024/D10_cheap.png`, `renders/m2/1024/D10_cheap_g.png`, `renders/m2/1024/D10_cheap_g4.png`
- `D10_outward`: `renders/m2/1024/D10_outward_cheap.png`, `renders/m2/1024/D10_outward_cheap_g.png`, `renders/m2/1024/D10_outward_cheap_g4.png`
- `D11`: `renders/m2/1024/D11_cheap.png`, `renders/m2/1024/D11_cheap_g.png`, `renders/m2/1024/D11_cheap_g4.png`
- `D11_outward`: `renders/m2/1024/D11_outward_cheap.png`, `renders/m2/1024/D11_outward_cheap_g.png`, `renders/m2/1024/D11_outward_cheap_g4.png`
- `D_off_equatorial`: `renders/m2/1024/D_off_equatorial_cheap.png`, `renders/m2/1024/D_off_equatorial_cheap_g.png`, `renders/m2/1024/D_off_equatorial_cheap_g4.png`

