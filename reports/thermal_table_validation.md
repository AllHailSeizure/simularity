# Bounded numerical thermal synchrotron table (issue #179)

The legacy Leung thermal fit can diverge in cold plasma, where it lies
outside its controlled approximation. This table is an **explicit opt-in
coefficient evaluator**, not a change to the default renderer or a claim
that the old fit is accurate outside the table. Issue #179 remains open
for integration and wider domain/error policy.

## Physics and provenance

The independent reference integrates all retained integer cyclotron
harmonics, following Pandya et al. (2016),
[Equations 3–4, 8–11, 15, 22–23, 25](https://arxiv.org/pdf/1602.08749).
No Symphony implementation, GPL code, or extra dependency is used.
The pitch-angle delta function is eliminated analytically; each harmonic
is integrated over its allowed Lorentz factor range with Gauss–Legendre
quadrature. The Maxwell–Juttner exponential and scaled K2 are combined
before evaluating. The dimensionless coefficient stored is
log(j c / (n_e e² ν_c)), with natural logarithm times 100000 quantized to
the nearest integer. The absorptivity is j / Bν(T), using the physical
frequency and electron temperature in the exact Planck relation. This
is the dilute, classical, incoherent, weakly dispersive limit: the caller
must establish ν²/ν_p² ≫ 1 and ν²/ν_p² ≫ ν/ν_c, and a classical electron
distribution. No arbitrary field/density bounds claim a validated plasma
dispersion approximation.

Accepted domain:
- dimensionless electron temperature Θ in [0.002, 0.2];
- comoving ν/ν_c in [13, 20];
- folded pitch angle [45°, 62.5°].

The interpolation grid includes extra stencil support; the **public** bounds
above are narrower. It rejects other inputs, including angles near 0° and
90°, high frequency ratios and temperatures outside the domain. Denser
spatial grids resolve cold harmonic structure within the first seven
temperature planes. Interpolate logarithmic temperature using four planes
and local cubic interpolation in ratio and folded angle on each plane;
both neighboring plane stencils reproduce the shared data at each knot.
There is no switch or blend between this physical reference and the old
analytic fit. The source resources contain 18,413 integers, shared by
Python and compiled C++. SHA256 of little-endian int32 sequence:
`53ebe1014467ec962194f6231006175d1bb7e95c61d6c393a745eb4b8221f5b7`.

Reproduce using SciPy 1.17.0 with the existing dependencies:
```
python scripts/build_thermal_table.py --work-dir /tmp/thermal-reference
# Explicitly replace source tables only after the validation gate passes:
python scripts/build_thermal_table.py --work-dir /tmp/thermal-reference --reuse --emit-source
```
Training and validation archives are kept in that external work directory;
the repository stores only the coefficient table and its reproducible
generator. The measured training grid used 32/36Θ, 64/60Θ and, if needed,
successively tighter node/tail rungs. Maximum final successive relative
change 0.180%. The initial coarse and narrowed validation grids failed the
5% predeclared maximum error target; the refined grid below was assessed
with new independent points, not with the failed holdouts as training
samples.

## Independent checks

3,108 fresh held-out points: 512 random throughout the bounded domain,
1,024 cold-biased random, 1,568 fine cold cell centers (a deterministic
stratified subset), four original audit frequencies/temperatures.
Independent reference order-doubling and thermal-tail extension each
required relative change <0.05%; in the tested points the measured
maximum differences were 2.53e-14 and 3.07e-10 respectively. Quantized
table vs converged direct reference:
- maximum absolute relative emissivity error 0.9445%;
- 95th percentile 0.1182%; median 0.0131%.

These are measured holdout errors, not a proof of an all-continuum global
1% bound. The predeclared acceptance criterion is 5% on held-out
nonzero finite coefficients; points outside the bounded domain are not
covered. At fixed physical ν and T, α and j have identical relative
interpolation error. At 43 GHz, B=1000 G, n_e=1e5 cm⁻³, angle60°, direct
j (erg s⁻¹ cm⁻³ Hz⁻¹ sr⁻¹) and table relative errors:

| Θ | direct j | table/direct − 1 |
|---:|---:|---:|
| .002 | 1.0641912564e−36 | −0.07049% |
| .005 | 3.1503979222e−31 | +0.00495% |
| .01 | 1.6180359773e−27 | −0.00156% |
| .05 | 7.6176546797e−21 | −0.00440% |

## Usage and limitations

```python
from simularity.transfer.thermal_table import (
    thermal_table_coefficients, thermal_fit_status,
)
import math
sine = math.sin(math.radians(60))
j, alpha = thermal_table_coefficients(43e9, 1e5, .002, 1000., sine)
status = thermal_fit_status(.002, 100., sine)  # "cold_risk", not a table value
```
The status is `table`, `cold_risk`, `unsupported_angle` (exact parallel
angle), or `approximate_fit`. The risk estimate uses Leung et al. (2011)
[Eq.72 and §7](https://ccrgpages.rit.edu/~scn/papers/magbrem.pdf), Θcrit ≈
(ν/(ν_c sin θ))^−1/5. This is an order-unity-error scale, not a universal
accuracy threshold; `approximate_fit` is not a guarantee of accuracy.
The table rejects out-of-domain points instead of substituting a legacy
fit, clipping parameters, or treating unsupported coefficients as vacuum.

Five sparse RIAF production-geometry rays per observed 43/86/230 GHz
band (inclination163°, rcam1000M, n_sub2, original production plasma
parameters, corrected RIAF implementation) produced 4,515 / 6,958 / 6,958
admitted coefficient evaluations. Their Θ range was 1.128–19.54 and
comoving ν/ν_c ranged 2,464–1.65e8 across the bands. No samples were in
this numerical table or below the Leung risk estimate. This limited
actual-ray sample is not a full production validation; it illustrates
why a narrow colder table cannot replace the current hot RIAF evaluator.
The previous pinned MAD snapshot was no longer available in the scratch
environment; no claim of MAD table coverage is made. A robust wider
table, especially at high frequency ratios, requires additional reference
convergence and coverage work before changing production coefficients.

Actual public Python and compiled C++ evaluators reproduced all 3,108
held-out log values to within 5.7e-14 absolute versus the independent
interpolator; Python/native agreement was within 3.6e-14. A 10,000-call
warm-cache microbenchmark at the audit cold case measured approximately
46 microseconds per Python coefficient pair and 1.0 microsecond per
native pair on the cloud host. These are local timings, not a renderer
benchmark or a cross-platform guarantee. The independent full harmonic
sum near this case took approximately 5.6 milliseconds at 192 nodes and
80 thermal-tail widths; high-frequency cold references took several
seconds. No claim of production speedup is made.
