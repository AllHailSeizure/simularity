# M87* analytic RIAF fitting protocol

This is a source-model experiment, not a second ray tracer or a new
simulation of plasma evolution. GRITE supplies actual Stokes-I transfer
at the measured 2017 low-band frequency, 227.0707 GHz, from the existing
analytic RIAF. No arbitrary after-the-fact compact-flux normalization
is permitted. Changing n_e0, temperature, B, mass, spin, viewing
inclination or H/R requires recomputing emission and absorption.
Changing distance uses the existing far-field calibration exactly
(angular size scales D^-1, Jy/pixel D^-2), not an independent flux knob.
PA rotates the Fourier covector, not the pixels; gain amplitudes have
explicit priors and are not free global source-flux scaling.

## Predeclared broad exploratory parameter domain

- Mass: 4.5–8.0 billion solar masses; approximate broad prior 6.2±0.8
  billion at a distance around 16.8 Mpc, informed by independent stellar
  dynamics (Gebhardt et al. 2011), not a tight EHT-derived mass prior.
  Mass-distance external-constraint covariance is not modeled; do not
  interpret this as a precise external dynamical likelihood.
- Distance: 15–19 Mpc, broad normal 16.8±0.8 Mpc.
- Spin: -0.94 through +0.94, allowing both relative spin senses; not
  imposing M87* spin as known.
- Inclination: south-pole family 155–175°, normal 163±5°; north-pole
  family 5–25°, normal 17±5°. The jet motivates the approximate axis
  angle; choose neither pole by inspecting held-out data.
- Midplane electron density normalization at r_ref=1 M: 1e5–3e6
  cm^-3; temperature normalization theta_e0=15–70; magnetic strength
  normalization B0=10–100 G. These log-uniform ranges surround the
  previous RIAF baseline and physically plausible emitting-region
  scales at several gravitational radii. They are not the observed
  one-zone averages from EHT polarimetry or measured accretion rates.
- Scale height H/R: 0.25–0.8. Fix n_index=1.5, theta_index=0.84,
  b_index=1, r_max=40 M, r_ref=1 M, kappa_k=.85, kappa_ff=.25,
  direct B normalization. Compare toroidal, vertical and helical
  geometry as distinct model families (do not interpolate identifiers).
- PA remains broad [-pi,pi], because a disk-only model does not
  uniquely identify the directed large-scale jet PA. Log station gains
  have explicit per-session normal prior widths and bounds ±3 sigma.
  A 0.02 systematic floor and 0.1 log-gain width are initial sensitivity
  assumptions, not measured covariance or universal calibration errors.

Strict cold-regime rejects remain recorded negative results. Never
route a failed candidate through a legacy approximation or replace its
emission with vacuum. Unexpected software errors fail the run.

## Stages

1. Coarse exploration at an explicit 64² initial grid, with a scrambled
   Sobol physical design, nominal historical parameters and local
   density/temperature/B probes. Evaluate a predeclared PA grid at
   reference distance and unity gains; all candidates and failures
   are journaled. This is an exploratory numerical grid, not a
   production image or a convergence claim.
2. Refine distinct physical finalists at 128² or finer with bounded
   distance and PA and separately prior-constrained station gains.
   Record all candidates, gain bounds, nuisance optimizer failures
   and raw fluxes. Widen/target the physical search by predeclared
   training-only rules if bounds or sampling dominate. Compare the
   nominal unscaled RIAF at the measured frequency to the geometric
   control on the same training products/likelihood.
3. Score fixed finalist parameters at increased resolution, wider FOV
   and tighter tolerance using explicit objective error criteria set
   relative to intended model discrimination. No numerical failure is
   converted to a fit pass. Use profile objectives for parameter
   correlation/uncertainty, reoptimizing the remaining bounded
   variables at declared grid values; report invalid or unresolved
   profile regions and nonconverged optimizers, not false credible
   intervals. A sparse exploratory grid is not posterior sampling.
4. Freeze the candidate/family choice before evaluating validation and
   independent held-out observations. Held-out/external data is not
   loaded by the training script.

Example initial run (use the actual source revision of the installed
candidate):

    python scripts/fit_eht_riaf.py --directory data/eht_m15 --cache data/riaf_cache --output data/riaf_south_coarse.json --model-revision FULL_COMMIT --stage coarse --pole south --magnetic-geometry toroidal --fractional-systematic .02 --log-gain-sigma .1 --size 64 --fov-m 24 --rtol 1e-8 --atol 1e-10 --workers 8 --seed 20261229 --samples 32 --pa-count 8

A coarse run can resume from its identity-checked JSONL journal.
Use distinct output paths for refinement/profile/convergence runs.
The fitting script accepts an explicit previous report, matching
model, data and assumptions and preserving all scores. The native
runtime revision and source digest are included in render keys;
raw arrays stay outside Git.

## References
- Stellar dynamics: https://arxiv.org/abs/1101.1954
- M87* angular scales, physical models: https://arxiv.org/abs/1906.11242
- Jet inclination orientation: https://arxiv.org/abs/1810.01983
- One-zone plasma order-of-magnitude constraints: https://arxiv.org/abs/2105.01173
