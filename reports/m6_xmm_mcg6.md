# XMM-Newton EPIC-pn fit to MCG–6-30-15

This report compares the simulated relativistic thin-disc Fe Kα line
against the real XMM-Newton EPIC-pn spectrum of MCG–6-30-15 through a
full OGIP forward fold, a W-stat fit and a band-to-disc attribution
with an explicit degeneracy analysis.

## Data provenance (pinned)

- ObsID `0029740101` (revolution 0301, 2001-07-31, PI Prof Andrew Fabian)
- Instrument/mode/filter: EPN PrimeSmallWindow / Medium
- Exposure: 58394.3 s; source counts (full band): 1564447
- Redshift: z = 0.00775
- Pile-up: Small-Window frame time 5.67 ms gives ~0.15 photons/frame over the whole extraction; negligible (see `simularity.xmm.provenance`).

| Product | File | SHA-256 (pinned) |
|---|---|---|
| SRSPEC | `P0029740101PNS003SRSPEC0001.FTZ` | `cc4624ee584f7288…` |
| BGSPEC | `P0029740101PNS003BGSPEC0001.FTZ` | `8a8be525a2d79970…` |
| SRCARF | `P0029740101PNS003SRCARF0001.FTZ` | `d7fcc9baea5a92c9…` |
| SP4RMF | `P0029740101PNS003SP4RMF0001.FTZ` | `0bc5e9ac633490c5…` |

Downloads: `python3 scripts/fetch_xmm_mcg6.py` (NXSA AIO; checksums verified).

## Analysis setup

- Band: **3.0–10.0 keV** (1400 masked channels, QUALITY==0, fully contained)
- Incident RMF/ARF grid: 0.050–16.005 keV
- Counts in band: source 169369, background 9240
- Background ratio r = 0.6037336847389558
- Fiducial M = 3e+06 M_sun, D_L = 33.39 Mpc, z = 0.00775
- Galactic N_H fixed at 4.06e+20 cm^-2
- For the power-law line emissivity (M, D_L) cancel into the fitted K_line; only the profile shape constrains (a*, theta_o, q).
- Statistic: W-stat (Poisson source + Poisson background, unsubtracted).
- Image: size **240×240**, half-width **25.0 M**, pixel spacing **0.2083 M**, sampling `pixel-centre pinhole lattice`, pixel shift [0.0, 0.0]
- Disc: r_out = **20.0 M** (assumed emitting cutoff), camera r_o = 1000.0 M, FOV = 0.049990 rad
- Solver: backend `cpp`, rtol=1e-10, atol=1e-12, tracer version `xmm-hitmap-3`
- Comparison threshold ΔW ≤ 2.71; numerical budget 0.271
- Photoelectric absorption: Morrison & McCammon (1983) on 0.03–10 keV, with the last MM83 polynomial continued above 10 keV so incident photons that redistribute into the fitted mask remain absorbed.

## Baseline grid

| a* | θ_o (deg) | success | W | AIC | dof | q | Γ | N_H,pc | f_cover | ΔW vs best | similarly good |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.998 | 45.0 | yes | 1281.6 | 1291.6 | 1395 | 3.88 | 1.97 | 0 | 0 | +0.00 | yes |
| 0.9 | 45.0 | yes | 1286.0 | 1296.0 | 1395 | 4.08 | 1.99 | 0 | 0 | +4.34 | no |
| 0.7 | 45.0 | yes | 1317.9 | 1327.9 | 1395 | 4.92 | 1.99 | 0 | 0 | +36.23 | no |
| 0.9 | 30.0 | yes | 1365.6 | 1375.6 | 1395 | 1.94 | 1.97 | 0 | 0 | +84.01 | no |
| 0.998 | 30.0 | yes | 1365.9 | 1375.9 | 1395 | 1.91 | 1.97 | 0 | 0 | +84.25 | no |
| 0.7 | 30.0 | yes | 1368.4 | 1378.4 | 1395 | 1.89 | 1.97 | 0 | 0 | +86.73 | no |
| 0.0 | 30.0 | yes | 1372.9 | 1382.9 | 1395 | 2.01 | 1.98 | 0 | 0 | +91.22 | no |
| 0.0 | 45.0 | yes | 1452.8 | 1462.8 | 1395 | 6.00 | 1.97 | 0 | 0 | +171.15 | no † |
| 0.998 | 60.0 | yes | 1476.7 | 1486.7 | 1395 | 5.22 | 1.96 | 0 | 0 | +195.07 | no |
| 0.9 | 60.0 | yes | 1615.9 | 1625.9 | 1395 | 3.03 | 1.93 | 0 | 0 | +334.25 | no |
| 0.7 | 60.0 | yes | 1620.9 | 1630.9 | 1395 | 3.26 | 1.92 | 0 | 0 | +339.25 | no |
| 0.0 | 60.0 | yes | 1621.1 | 1631.1 | 1395 | 3.11 | 1.92 | 0 | 0 | +339.41 | no |

## Partial-covering grid

| a* | θ_o (deg) | success | W | AIC | dof | q | Γ | N_H,pc | f_cover | ΔW vs best | similarly good |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.7 | 45.0 | yes | 1273.0 | 1287.0 | 1393 | 4.84 | 2.34 | 1.78e+23 | 0.39 | +0.00 | yes |
| 0.998 | 45.0 | yes | 1279.1 | 1293.1 | 1393 | 3.84 | 2.04 | 9.05e+22 | 0.105 | +6.13 | no |
| 0.9 | 45.0 | yes | 1281.2 | 1295.2 | 1393 | 4.11 | 2.08 | 7.8e+22 | 0.158 | +8.21 | no |
| 0.0 | 45.0 | yes | 1284.4 | 1298.4 | 1393 | 6.00 | 2.52 | 2.24e+23 | 0.517 | +11.43 | no † |
| 0.0 | 30.0 | yes | 1286.1 | 1300.1 | 1393 | 1.72 | 2.50 | 2.29e+23 | 0.502 | +13.10 | no |
| 0.9 | 30.0 | yes | 1286.8 | 1300.8 | 1393 | 1.58 | 2.50 | 2.31e+23 | 0.502 | +13.86 | no |
| 0.7 | 30.0 | yes | 1287.0 | 1301.0 | 1393 | 1.60 | 2.50 | 2.32e+23 | 0.507 | +14.06 | no |
| 0.998 | 60.0 | yes | 1287.4 | 1301.4 | 1393 | 5.21 | 2.55 | 2.38e+23 | 0.531 | +14.40 | no |
| 0.998 | 30.0 | yes | 1287.4 | 1301.4 | 1393 | 1.71 | 2.50 | 2.33e+23 | 0.505 | +14.41 | no |
| 0.9 | 60.0 | yes | 1291.4 | 1305.4 | 1393 | 2.97 | 2.59 | 2.44e+23 | 0.558 | +18.47 | no |
| 0.7 | 60.0 | yes | 1291.5 | 1305.5 | 1393 | 3.26 | 2.59 | 2.44e+23 | 0.558 | +18.50 | no |
| 0.0 | 60.0 | yes | 1291.6 | 1305.6 | 1393 | 3.12 | 2.59 | 2.44e+23 | 0.558 | +18.65 | no |

† Fit stopped on a parameter bound: baseline a*=0.0/θ=45.0° (q); partial_covering a*=0.0/θ=45.0° (q).

## Best fits

### baseline

- **a* = 0.998, θ_o = 45.0°**, W = 1281.6, AIC = 1291.6, dof = 1395 (W/dof = 0.919)

| Parameter | Value | 1σ |
|---|---|---|
| q | 3.881 | ± 0.1137 |
| k_line | 0.0003021 | ± 0.02756 dex |
| gamma | 1.969 | ± 0.01071 |
| k_cont | 0.01458 | ± 0.007396 dex |
| n_h | 4.06e+20 | fixed |
| k_narrow | 1.627e-05 | ± 0.05961 dex |
| sigma_narrow | 0.05 | fixed |
| n_h_pc | 0 | fixed |
| f_cover | 0 | fixed |

### partial_covering

- **a* = 0.7, θ_o = 45.0°**, W = 1273.0, AIC = 1287.0, dof = 1393 (W/dof = 0.914)

| Parameter | Value | 1σ |
|---|---|---|
| q | 4.839 | ± 0.4056 |
| k_line | 0.0001063 | ± 0.09215 dex |
| gamma | 2.34 | ± 0.07503 |
| k_cont | 0.03519 | ± 0.08009 dex |
| n_h | 4.06e+20 | fixed |
| k_narrow | 1.63e-05 | ± 0.07841 dex |
| sigma_narrow | 0.05 | fixed |
| n_h_pc | 1.779e+23 | ± 0.07161 dex |
| f_cover | 0.3901 | ± 0.05556 |

Normalizations and columns (`k_line`, `k_cont`, `k_narrow`, `n_h`, `n_h_pc`) are fitted in log10 space: their 1σ uncertainties are in dex (multiplicative, ×/÷ 10^σ); all other errors are linear.

Preferred family by AIC: **partial_covering**.

![observed vs folded spectrum](m6_xmm_mcg6_spectrum.png)

## Degeneracy analysis

- Bound: |ΔW| ≤ 2.71 on the **identical** masked channel set (masks identical: True).
- Numerical ΔW budget from sampling: 0.271.
- baseline similarly-good models: none
- baseline attribution rival: a*=0.9/θ=45.0°
- partial_covering similarly-good models: none
- partial_covering attribution rival: a*=0.998/θ=45.0°

### Absorption vs broadening

Partial covering is fitted at every grid point, not only on the baseline winner. Cross-family comparison uses AIC because the absorber adds two parameters.

- Baseline winner AIC = 1291.6; partial-covering winner AIC = 1287.0 (ΔAIC = -4.67).
- Grid-table ΔW values are measured against each family's global winner. The 30° spin comparison below is measured against the best usable 30° fit in the same family.
- 30° spin comparison:
  - baseline: best a*=0.9 (W=1365.6); a*=0.0: ΔW=+7.21; a*=0.7: ΔW=+2.73; a*=0.9: ΔW=+0.00; a*=0.998: ΔW=+0.25
  - baseline 30° spins inside ΔW ≤ 2.71: a*=0.9, a*=0.998
  - partial_covering: best a*=0.0 (W=1286.1); a*=0.0: ΔW=+0.00; a*=0.7: ΔW=+0.96; a*=0.9: ΔW=+0.76; a*=0.998: ΔW=+1.31
  - partial_covering 30° spins inside ΔW ≤ 2.71: a*=0.0, a*=0.7, a*=0.9, a*=0.998

### High-energy absorption correction

- Corrected partial-covering transmission at 9.999 / 10 / 16 keV: 0.9391 / 0.9392 / 0.9817.
- Folded counts in the mask: corrected 163793.01, legacy σ(E≥10 keV)=0 163797.70 (Δ = -4.69).
- Residual RMS: corrected 10.403, legacy 10.403.
- W at the corrected best-fit parameters: 1272.97 vs legacy 1273.26 (ΔW = -0.28).
- Incident bins with E_lo ≥ 10 keV contribute 68.83 folded counts to the mask.

## Sampling convergence

- Compared spins a*=0.9 and a*=0.998 at 30°, r_out=20.0 M, half-width=25.0 M.
- Numerical budget: |Δ(ΔW)| ≤ 0.271 relative to the 2.71 cutoff.
- Production vs finer grid 320: Δ(ΔW) = -0.2712.
- Production vs half-pixel shift: Δ(ΔW) = -0.132.
- Numerical error controlled: False.
- a*=0.9 vs 0.998 ranking numerically ambiguous: True.
- |Δ(ΔW)| against size 320 exceeds the numerical budget by 0.0002.
- Production size is the coarsest even refinement whose ΔW change against a half-pixel shift stays inside the numerical budget. The spin that wins is not an input to that choice. Rankings whose |ΔW| is comparable to the measured sampling uncertainty are flagged as numerically ambiguous even when they remain inside the 2.71 cutoff.

| size | spacing (M) | W(0.9) | W(0.998) | ΔW(0.9−0.998) | line counts 0.998 | hits 0.998 |
|---|---|---|---|---|---|---|
| 40 | 1.2500 | 1370.44 | 1367.88 | +2.562 | 6483.16 | 782 |
| 41 | 1.2195 | 1363.14 | 1370.99 | -7.854 | 6341.48 | 821 |
| 80 | 0.6250 | 1369.27 | 1368.38 | +0.893 | 6707.01 | 3118 |
| 81 | 0.6173 | 1364.44 | 1363.30 | +1.138 | 6967.89 | 3195 |
| 120 | 0.4167 | 1366.08 | 1364.78 | +1.302 | 6925.68 | 7025 |
| 160 | 0.3125 | 1365.34 | 1365.76 | -0.419 | 6849.62 | 12481 |
| 161 | 0.3106 | 1365.97 | 1365.94 | +0.035 | 6836.55 | 12633 |
| 240 | 0.2083 | 1365.65 | 1365.90 | -0.248 | 6844.19 | 28074 |
| 320 | 0.1562 | 1365.60 | 1366.11 | -0.520 | 6832.57 | 49905 |

Comparisons whose |ΔW| is within the numerical budget of the 2.71 cutoff remain flagged as numerically ambiguous.

## Outer-radius sensitivity

- Pixel spacing held at 0.2083 M; image half-width covers each r_out.
- The emitting outer radius is an assumed cutoff, not a measured disc edge. A lower W at a larger r_out does not by itself identify the physical outer radius. For q < 2 the emitted power per log radius grows as r^(2-q), so the cutoff can move both q and the spin comparison.

### r_out = 20.0 M (size 240×240, half-width 25.0 M)

| family | a* | W | ΔW vs best | q | residual RMS | folded counts | bounds |
|---|---|---|---|---|---|---|---|
| baseline | 0.0 | 1372.86 | +7.21 | 2.015 | 10.762 | 163832.3 | — |
| baseline | 0.7 | 1368.38 | +2.73 | 1.888 | 10.725 | 163830.4 | — |
| baseline | 0.9 | 1365.65 | +0.00 | 1.937 | 10.696 | 163829.9 | — |
| baseline | 0.998 | 1365.90 | +0.25 | 1.908 | 10.698 | 163828.8 | — |
| partial_covering | 0.0 | 1286.07 | +0.00 | 1.724 | 10.462 | 163799.8 | — |
| partial_covering | 0.7 | 1287.03 | +0.96 | 1.597 | 10.468 | 163795.4 | — |
| partial_covering | 0.9 | 1286.83 | +0.76 | 1.580 | 10.467 | 163789.9 | — |
| partial_covering | 0.998 | 1287.38 | +1.31 | 1.709 | 10.469 | 163798.6 | — |

### r_out = 40.0 M (size 432×432, half-width 45.0 M)

| family | a* | W | ΔW vs best | q | residual RMS | folded counts | bounds |
|---|---|---|---|---|---|---|---|
| baseline | 0.0 | 1370.97 | +14.99 | 3.085 | 10.767 | 163834.3 | — |
| baseline | 0.7 | 1360.41 | +4.44 | 2.787 | 10.695 | 163827.5 | — |
| baseline | 0.9 | 1355.98 | +0.00 | 2.760 | 10.652 | 163828.6 | — |
| baseline | 0.998 | 1356.83 | +0.86 | 2.728 | 10.656 | 163826.8 | — |
| partial_covering | 0.0 | 1283.58 | +4.71 | 2.739 | 10.448 | 163796.8 | — |
| partial_covering | 0.7 | 1284.25 | +5.38 | 2.359 | 10.453 | 163794.5 | — |
| partial_covering | 0.9 | 1278.87 | +0.00 | 1.000 | 10.426 | 163794.1 | q |
| partial_covering | 0.998 | 1284.06 | +5.19 | 2.330 | 10.452 | 163796.4 | — |

Fits that stopped on a parameter bound: partial_covering a*=0.9 (q).

## Band-to-disc attribution

Maps use the partial_covering family: best a*=0.7/θ=45.0° vs rival a*=0.998/θ=45.0°.
Red wing (4.0, 5.5) keV vs blue horn (6.0, 6.6) keV.
Per-pixel attributed counts sum to the folded line counts in each band to machine precision:

- best_red_wing: folded 1134.1 counts, attributed 1134.1 (|Δ| = 0.00e+00)
- best_blue_horn: folded 1101.7 counts, attributed 1101.7 (|Δ| = 4.55e-13)
- rival_red_wing: folded 4172.0 counts, attributed 4172.0 (|Δ| = 9.09e-13)
- rival_blue_horn: folded 1688.8 counts, attributed 1688.8 (|Δ| = 0.00e+00)

![attribution maps](m6_xmm_mcg6_attribution.png)

## Validation gates

- Fold conservation: delta-line rows fold to T_exp × ARF to 1e-5 (tests).
- Attribution sum-check: per-pixel sums = folded band counts to 1e-12 (above).
- Injection-recovery: synthetic OGIP fixture recovered within errors (tests).
- Hit-map cache identity includes backend, tracer version and lossless geometry.
- Absorption remains nonzero above 10 keV for photons redistributed into the mask.
- py/cpp g_inf parity to 1e-12; g_inf = √(1−2/r_o) × g (Schwarzschild, exact).

## Known limitations

- Minimal continuum: no Compton reflection hump > 7 keV; residual structure
  there is expected and reported, not fitted away.
- Photoelectric absorption above 10 keV continues the last MM83 polynomial;
  Compton scattering is neglected.
- No warm absorber (the 3.0 keV lower bound excludes the soft complex).
- Galactic N_H fixed; narrow-core width fixed at 0.05 keV.
- r_out = 20 M is an assumed emitting cutoff, not a measured disc edge.
- (M, D_L) are fiducial for the power-law line.

## Reproduction

```bash
python3 scripts/fetch_xmm_mcg6.py
python3 -m simularity.xmm
```

Runtime: 282 s (hit-map cache under `data/`).
