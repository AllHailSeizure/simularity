# Compact-source EHT likelihood and geometric control

The likelihood is defined on one immutable calibrated CSV product at a
time, at its actual u-v coordinates and frequency. The CSV does not
identify coherent observing scans. Exact timestamp grouping is not
coherent scan averaging, and the method does not assert independent
time samples or a measured calibration covariance.

- Under the independent circular Gaussian complex-noise model, each
  measured amplitude follows a Rice distribution. Use the log density
  with the data-only log-amplitude term removed (a finite limit at zero
  measured amplitude). This preserves comparisons on identical
  observations, but absolute values must not be compared across
  different datasets. Near a model null the amplitude likelihood
  remains defined.
- Condition phases on measured amplitudes. A baseline phase residual
  follows a von Mises density with concentration observed amplitude
  times predicted amplitude divided by quadrature variance. The
  closure phase density is the circular convolution of three such
  distributions; integrate two factors analytically and the third by
  converged periodic log-space quadrature. A zero concentration yields
  exactly uniform closure phase. Model phases at a true null are
  immaterial, not interpreted as a zero-phase observation.
- The full set of closures is correlated. At each exact timestamp,
  greedily select edge-disjoint inter-site triangles in descending
  minimum measured S/N, with stable station-ID tie-breaks. The
  conditional phase terms then have no shared baseline thermal errors.
  Selection depends only on the already-conditioned measured
  amplitudes, never the candidate model. This deliberately discards
  some closure information rather than assigning false independence.
  A separate high-S/N covariance fixture confirms basis invariance and
  detects diagonal-only weighting; it is not the low-S/N objective.
- Keep the intra-site amplitudes and related triangles out of the
  compact-only objective (they contain extended emission). Report
  exclusions and full descriptive residuals separately. Do not turn
  intra-site total flux into a compact ring constraint.
- Positive station gains multiply baseline amplitude as exp(g_i+g_j).
  Free log gains require explicit zero-centred prior widths; the
  comparison fit bounds them to three prior standard deviations.
  Gains are per observed product, not one fitted gain per baseline.
  A source flux/global gain degeneracy must be constrained by priors.
  The optional fractional isotropic systematic term is an approximate
  sensitivity model (quadrature sigma = hypot(thermal sigma,
  fractional floor times predicted amplitude)). EHT Paper III reports
  2% amplitude and 1-degree phase baseline systematic limits; that
  does not establish an independent isotropic covariance or a universal
  station gain prior. Report the chosen assumptions and repeat with
  alternate assumptions rather than claiming a formal posterior.
- The analytic geometric control is a nonnegative thin ring with
  first azimuthal harmonic, convolved with a circular Gaussian.
  Its width parameter is Gaussian sigma, its PA is East of North.
  Fit only the frozen training products with a common static model,
  and report the full log objective components and every optimizer
  start, including failures. A successful numerical optimizer is not
  a goodness-of-fit claim.
- A separable DFT evaluates the existing calibrated pixel sky exactly,
  with the covector rotated for PA instead of resampling the image.
  No interpolation or beam convolution is used in the actual
  visibility operator. Compare with the independent direct Fourier sum.

The independent fixtures compare Rice statistics with scipy's Rice
density, the closure convolution with Fourier coefficients (including
weak, wraparound, null and high-S/N cases), an angular quadrature
against the ring formula, a blind synthetic ring and gain recovery,
and reversed baseline/station phase invariance. The four-station
covariance control gives 0.5 in both independent triangle bases versus
1/3 and 2/3 when shared covariance is discarded.

Training-only command (the prior is illustrative and must be labelled):

    python scripts/fit_eht_geometry.py --directory data/eht_m15 --output data/eht_m15/ring_training.json --fractional-systematic 0.02 --log-gain-sigma 0.1

References:
- EHT 2019 Paper III: https://arxiv.org/abs/1906.11240
- Blackburn et al., Closure Statistics: https://arxiv.org/abs/1910.02062
- EHT 2019 Paper VI: https://arxiv.org/abs/1906.11243
