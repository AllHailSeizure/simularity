# M6 — XMM-Newton EPIC-pn fit to MCG–6-30-15

Milestone 6 compares the simulated relativistic thin-disc Fe Kα line
(M5 + M6.1) against the real XMM-Newton EPIC-pn spectrum of
MCG–6-30-15 through a full OGIP forward fold (M6.2), a W-stat fit
(M6.3) and a band-to-disc attribution with an explicit degeneracy
analysis (M6.4).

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
- Counts in band: source 169369, background 9240
- Background ratio r = 0.6037336847389558
- Fiducial M = 3e+06 M_sun, D_L = 33.39 Mpc, z = 0.00775
- Galactic N_H fixed at 4.06e+20 cm^-2
- For the power-law line emissivity (M, D_L) cancel into the fitted K_line; only the profile shape constrains (a*, theta_o, q).
- Statistic: W-stat (Poisson source + Poisson background, unsubtracted).

## Grid fit results

| a* | θ_o (deg) | W | dof | W/dof | q | Γ | K_line | K_cont | K_narrow | ΔW vs best | similarly good |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.998 | 30.0 | 1367.9 | 1395 | 0.981 | 1.67 | 1.97 | 0.000143 | 0.0152 | 8.69e-06 | +0.00 | yes |
| 0.9 | 30.0 | 1370.4 | 1395 | 0.982 | 1.67 | 1.97 | 0.000139 | 0.0152 | 8.69e-06 | +2.56 | yes |
| 0.0 | 30.0 | 1374.3 | 1395 | 0.985 | 1.89 | 1.98 | 0.000127 | 0.0154 | 6.83e-06 | +6.45 | no |
| 0.7 | 30.0 | 1376.4 | 1395 | 0.987 | 1.46 | 1.97 | 0.00013 | 0.0153 | 8.26e-06 | +8.56 | no |
| 0.9 | 45.0 | 1414.4 | 1395 | 1.014 | 2.91 | 1.98 | 0.00013 | 0.0154 | 2.22e-05 | +46.55 | no |
| 0.7 | 45.0 | 1428.5 | 1395 | 1.024 | 2.83 | 1.98 | 0.000108 | 0.0155 | 2.32e-05 | +60.63 | no |
| 0.0 | 45.0 | 1446.3 | 1395 | 1.037 | 6.00 | 1.97 | 9.67e-05 | 0.0154 | 2.54e-05 | +78.40 | no † |
| 0.998 | 45.0 | 1456.5 | 1395 | 1.044 | 2.21 | 1.98 | 0.000112 | 0.0154 | 2.16e-05 | +88.63 | no |
| 0.998 | 60.0 | 1574.4 | 1395 | 1.129 | 4.93 | 1.94 | 5.06e-05 | 0.0148 | 2.24e-05 | +206.53 | no |
| 0.9 | 60.0 | 1582.5 | 1395 | 1.134 | 6.00 | 1.94 | 2.78e-05 | 0.0148 | 3e-05 | +214.57 | no † |
| 0.0 | 60.0 | 1620.8 | 1395 | 1.162 | 3.13 | 1.92 | 1.92e-06 | 0.0146 | 2.85e-05 | +252.95 | no |
| 0.7 | 60.0 | 1620.8 | 1395 | 1.162 | 3.37 | 1.92 | 1.11e-08 | 0.0145 | 2.85e-05 | +252.96 | no |

† Fit stopped on a parameter bound: a*=0.0/θ=45.0° (q); a*=0.9/θ=60.0° (q).

## Best fit

- **a* = 0.998, θ_o = 30.0°**, W = 1367.9 on dof = 1395 (W/dof = 0.981)

| Parameter | Value | 1σ |
|---|---|---|
| q | 1.672 | ± 0.2303 |
| k_line | 0.0001429 | ± 0.03241 dex |
| gamma | 1.971 | ± 0.009784 |
| k_cont | 0.01518 | ± 0.006537 dex |
| n_h | 4.06e+20 | fixed |
| k_narrow | 8.688e-06 | ± 0.1291 dex |
| sigma_narrow | 0.05 | fixed |
| n_h_pc | 0 | fixed |
| f_cover | 0 | fixed |

Normalizations and columns (`k_line`, `k_cont`, `k_narrow`, `n_h`, `n_h_pc`) are fitted in log10 space: their 1σ uncertainties are in dex (multiplicative, ×/÷ 10^σ); all other errors are linear.

![observed vs folded spectrum](m6_xmm_mcg6_spectrum.png)

## Degeneracy analysis

- Bound: |ΔW| ≤ 2.71 on the **identical** masked channel set (masks identical: True).
- Similarly-good models: a*=0.9/θ=30.0°
- Attribution rival shown: a*=0.9/θ=30.0°

### Absorption vs broadening (partial covering)

- Base model AIC = 1377.9; partial-covering AIC = 1299.7: the absorber improves AIC by 78.23 (W by 82.23 for 2 extra parameters).
- Partial-covering W = 1285.7 on dof = 1393; N_H,pc = 2.28e+23 cm^-2, f_cover = 0.497; K_line drops to 4.37e-05 from 0.000143 — part of the red wing is traded
  between relativistic broadening and absorption (the M6.4 degeneracy).

## Band-to-disc attribution

Red wing (4.0, 5.5) keV vs blue horn (6.0, 6.6) keV,
best model (top row) vs rival (bottom row). Per-pixel attributed counts
sum to the folded line counts in each band to machine precision:

- best_red_wing: folded 2624.2 counts, attributed 2624.2 (|Δ| = 0.00e+00)
- best_blue_horn: folded 1993.3 counts, attributed 1993.3 (|Δ| = 2.27e-13)
- rival_red_wing: folded 2520.6 counts, attributed 2520.6 (|Δ| = 4.55e-13)
- rival_blue_horn: folded 1989.0 counts, attributed 1989.0 (|Δ| = 0.00e+00)

![attribution maps](m6_xmm_mcg6_attribution.png)

## Validation gates

- Fold conservation: delta-line rows fold to T_exp × ARF to 1e-5 (tests).
- Attribution sum-check: per-pixel sums = folded band counts to 1e-12 (above).
- Injection-recovery: synthetic OGIP fixture recovered within errors (tests).
- r_o convergence: absolute line fluxes and profile moments at r_o = 500 vs
  1000 M agree below 1e-3 (tests).
- py/cpp g_inf parity to 1e-12; g_inf = √(1−2/r_o) × g (Schwarzschild, exact).

## Known limitations

- Minimal continuum: no Compton reflection hump > 7 keV; residual structure
  there is expected and reported, not fitted away.
- No warm absorber (the 3.0 keV lower bound excludes the soft complex).
- Galactic N_H fixed; narrow-core width fixed at 0.05 keV.
- (M, D_L) are fiducial for the power-law line (see M6.1 degeneracy note).

## Reproduction

```bash
python3 scripts/fetch_xmm_mcg6.py
python3 -m simularity.xmm
```

Runtime: 24 s (hit-map cache under `data/`).
