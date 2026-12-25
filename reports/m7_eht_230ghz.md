# 230 GHz EHT interferometric comparison of M87*

This report bolts a 230 GHz VLBI instrument layer onto a calibrated
analytic RIAF image of M87* and compares Fourier visibilities and
closure phases with the public April 11, 2017 EHT release.

## Gold et al. (2020) Tests 1–5

Native C++20 fluxes are measured on the published 128² grid.
Python/C++ parity is measured on a matched 16² grid so the reference
solver finishes on the same machine. Exact fluxes are Gold et al.
Table 2.

| Test | Exact flux (Jy) | C++ 128² flux (Jy) | rel. error | Python 16² flux (Jy) | C++ 16² flux (Jy) | py/cpp rel. flux |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.6465 | 1.6676 | 1.284e-02 | 1.6718 | 1.6718 | 1.131e-09 |
| 2 | 1.4360 | 1.4478 | 8.227e-03 | 1.4488 | 1.4488 | 1.379e-15 |
| 3 | 0.4418 | 0.4462 | 9.910e-03 | 0.4473 | 0.4473 | 4.877e-14 |
| 4 | 0.2710 | 0.2731 | 7.685e-03 | 0.2742 | 0.2742 | 4.191e-14 |
| 5 | 0.0255 | 0.0258 | 1.210e-02 | 0.0260 | 0.0260 | 1.550e-12 |

## C++20 versus Python speedup

- CPU: Intel(R) Xeon(R) Processor
- Logical cores: 4
- Workers: 4
- Platform: Linux-6.12.120+-x86_64-with-glibc2.39
- Python: 3.12.3
- Git revision: `aa1d271c7476adaad49e6017bd173d5c2e8e0c61`

Matched 230 GHz RIAF frame at 16², inclination 163.0°.

| Backend | wall (s) | core-hours | flux (Jy) |
|---|---:|---:|---:|
| python | 33.220 | 0.03671 | 0.43101 |
| cpp | 0.699 | 0.00077 | 0.43101 |

- Wall-time speedup: 47.55×
- Core-hour speedup: 47.74×
- Flux relative difference: 6.803e-10

## Data provenance (pinned)

- Product: `2019-D01-01` (The Event Horizon Telescope Collaboration et al. 2019, First M87 EHT Results: Calibrated Data, product 2019-D01-01)
- Date: 2017-04-11 (MJD 57854)
- Pipeline/stage: EHT-HOPS / netcal
- Release commit: `27ae76aacb9067a83388395c3826012b97aac371`
- License: Open Data Commons Public Domain Dedication and License (PDDL)

| Band | File | Frequency (GHz) | SHA-256 |
|---|---|---:|---|
| lo | `SR1_M87_2017_101_lo_hops_netcal_StokesI.csv` | 227.0707 | `6411680cdd4a0b6a651b56c8ada9069ae49659935877ff7e03acb9b173a80bb2` |
| hi | `SR1_M87_2017_101_hi_hops_netcal_StokesI.csv` | 229.0707 | `7710f9a5c830ded0749e4f52ced75438435faf8bfb0b6e11b9e3adec25489b92` |

Downloads: `python3 scripts/fetch_eht_m87.py` (checksums verified).

## Calibrated 230 GHz images

- Render: `backend="cpp"`, size **512×512**, FOV 24.0 M, spin 0.94, inclination 163.0°
- Native total flux before compact-flux scaling: 0.4303 Jy
- Compact-flux scale: 1.1619 (target 0.50 Jy)
- Pixel scale: 0.1790 μas

![230 GHz brightness temperature](../renders/eht_m87_230ghz_tb.png)

![20 μas nominal-beam preview](../renders/eht_m87_230ghz_beam20uas.png)

The restoring-beam image is a visual companion only. The quantitative
comparison uses Fourier visibilities and closure phases.

## Observed versus model visibilities

- Observed visibilities: 7447 (April 11 low band, 227.0707 GHz)
- Median | |V|_model − |V|_obs | : 0.0767 Jy
- RMS amplitude residual: 0.2630 Jy
- Closure triangles: 8895
- Median |Δψ|: 32.61°
- RMS closure-phase residual: 70.35°

![visibility amplitudes](../renders/eht_m87_visibility_amplitude.png)

![closure phases](../renders/eht_m87_closure_phase.png)

## Limitations

- The emission model is a smooth analytic RIAF. It does not contain
  the turbulent GRMHD substructure that fills long-baseline EHT
  visibilities after the first Bessel-like null.
- Inclination is fixed at the fiducial 163° M87* value. Position
  angle is the camera default (image +x East, +y North) and is not
  fitted.
- A single multiplicative compact-flux scale brings the zero-spacing
  visibility to 0.50 Jy. Intra-site ALMA–APEX amplitudes near 1.2 Jy
  include large-scale emission outside the 512² field of view.
- The comparison uses April 11 low-band network-calibrated Stokes *I*
  visibilities. High-band products are pinned and fetched but are not
  jointly fitted here.
- Closure phases of a smooth crescent can match the sign of the
  observed asymmetry without reproducing scan-to-scan turbulent
  excursions.

## Reproduction

```bash
python3 scripts/fetch_eht_m87.py
python3 -m simularity.instruments.eht
```

Runtime: 1092.7 s.
