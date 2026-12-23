# M4.4 native C++20 head-to-head benchmark

Matched same-machine measurements of `backend="cpp"` against `backend="python"`. The historical #35 Python baseline is cross-referenced and is not overwritten.

## Hardware and software

- CPU: Intel(R) Xeon(R) Processor
- Logical cores: 4
- Physical cores: 4
- Workers: 4
- OS: Linux 6.12.120+
- Platform: Linux-6.12.120+-x86_64-with-glibc2.39
- Compiler: g++ (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0
- Python: 3.12.3
- NumPy: 2.5.5
- SciPy: 1.18.1
- Git revision: `5d67edd9eae27d6d2d339fff54283e8c89d6cca4`
- Master commit: `edde24c77705e57619efbfeaad0d0b672297d6fd`
- Cache state: cold process start; no field-archive resume; frames rendered in memory only
- Core-hours: process CPU time. Python pools add parent process time to worker process time. The C++ path uses parent process time, which already includes native worker threads.

## Historical #35 baseline

- Source: `reports/m3_timing.md` and `reports/m3_timing.json`
- CPU: Intel(R) Xeon(R) Processor, cores 4, workers 4
- Platform: Linux-6.12.120+-x86_64-with-glibc2.39
- Git revision: `3fb0e2703df65d2a3f9378746c1c92754eb2c705`
- Chosen cheap: `mid` `rtol=1e-10`, `atol=1e-12`
- Historical 128² C0 KS: wall 11.086 s, core-hours 0.01226
- Historical 1024² C0 KS: wall 713.725 s, core-hours 0.78937
- Historical projected 1024² two-pass C0–C9: 14.69 h wall, 58.76 core-hours
- Historical projected 17-view #19 two-pass 1024²: 13.67 h wall, 54.67 core-hours
- Historical #35 Python Cartesian baseline. Core-hours in that report summed band elapsed times. Same-machine Python remeasurements in this M4 run use process CPU time and are the speedup denominator.

## Cheap tolerance verification

### backend="python"

Reference: Cartesian tight `rtol=1e-13`, `atol=1e-14`.
Rule: zero off-edge colour differences and at most 1% of shadow-edge pixels; class masks compared separately and required to match; at most 0 unresolved rays in each cheap and tight frame; a non-empty escaped comparison population; escaped-ray sky error versus the Cartesian tight reference ≤ 1e-08 rad.
Calibration resolution: 64² on C3, C4, C7.

Chosen cheap tolerance: `mid` `rtol=1e-10`, `atol=1e-12`.

| Candidate | rtol | atol | Pass | Wall (s) |
|---|---:|---:|---|---:|
| loose | 1e-06 | 1e-08 | no | 14.620 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=1.84e-05 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=7.93e-05 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=1.22e-05 | |
| bl-cheap | 1e-08 | 1e-10 | no | 18.879 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=1.58e-07 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=1.19e-06 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=7.23e-07 | |
| mid | 1e-10 | 1e-12 | yes | 25.835 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=1.46e-09 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=7.13e-09 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=6.01e-09 | |
| strict | 1e-11 | 1e-13 | yes | 31.137 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=2.57e-10 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=6.09e-10 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=9.77e-10 | |

### backend="cpp"

Reference: Cartesian tight `rtol=1e-13`, `atol=1e-14`.
Rule: zero off-edge colour differences and at most 1% of shadow-edge pixels; class masks compared separately and required to match; at most 0 unresolved rays in each cheap and tight frame; a non-empty escaped comparison population; escaped-ray sky error versus the Cartesian tight reference ≤ 1e-08 rad.
Calibration resolution: 64² on C3, C4, C7.

Chosen cheap tolerance: `mid` `rtol=1e-10`, `atol=1e-12`.

| Candidate | rtol | atol | Pass | Wall (s) |
|---|---:|---:|---|---:|
| loose | 1e-06 | 1e-08 | no | 0.529 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=1.84e-05 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=7.93e-05 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=1.22e-05 | |
| bl-cheap | 1e-08 | 1e-10 | no | 0.792 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=1.58e-07 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=1.19e-06 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=7.23e-07 | |
| mid | 1e-10 | 1e-12 | yes | 0.856 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=1.44e-09 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=7.13e-09 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=6.02e-09 | |
| strict | 1e-11 | 1e-13 | yes | 0.910 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=2.78e-10 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=6.08e-10 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=2.45e-10 | |

## Fixed-tolerance matched runs

Both backends used the #35 cheap setting `mid` `rtol=1e-10`, `atol=1e-12` on the same cameras, worker count and cache state.

Resolution 128² on C0, C1, C2, C3, C4, C5, C6, C7, C8, C9.

| Config | Backend | Wall (s) | Core-hours | rays/s | Escaped | Captured | Unresolved |
|---|---|---:|---:|---:|---:|---:|---:|
| C0 | python | 12.161 | 0.01284 | 1347.3 | 16384 | 0 | 0 |
| C0 | cpp | 0.386 | 0.00020 | 42454 | 16384 | 0 | 0 |
| C0 | compare | wall speedup 31.51×, core speedup 64.46× | | | off=0 on=0/0 class=0 max ang=7.41e-15 | | |
| C1 | python | 32.307 | 0.03526 | 507.14 | 15984 | 400 | 0 |
| C1 | cpp | 0.668 | 0.00055 | 24524 | 15984 | 400 | 0 |
| C1 | compare | wall speedup 48.36×, core speedup 64.51× | | | off=0 on=0/176 class=0 max ang=1.01e-09 | | |
| C2 | python | 29.135 | 0.03090 | 562.35 | 15208 | 1176 | 0 |
| C2 | cpp | 0.700 | 0.00052 | 23400 | 15208 | 1176 | 0 |
| C2 | compare | wall speedup 41.61×, core speedup 59.47× | | | off=0 on=0/304 class=0 max ang=5.36e-12 | | |
| C3 | python | 35.222 | 0.03890 | 465.16 | 16004 | 380 | 0 |
| C3 | cpp | 1.111 | 0.00099 | 14751 | 16004 | 380 | 0 |
| C3 | compare | wall speedup 31.71×, core speedup 39.36× | | | off=0 on=0/172 class=0 max ang=2.12e-10 | | |
| C4 | python | 31.822 | 0.03363 | 514.87 | 15220 | 1164 | 0 |
| C4 | cpp | 0.930 | 0.00084 | 17626 | 15220 | 1164 | 0 |
| C4 | compare | wall speedup 34.23×, core speedup 40.08× | | | off=0 on=0/308 class=0 max ang=1.45e-10 | | |
| C5 | python | 35.156 | 0.03844 | 466.04 | 16004 | 380 | 0 |
| C5 | cpp | 1.176 | 0.00106 | 13935 | 16004 | 380 | 0 |
| C5 | compare | wall speedup 29.9×, core speedup 36.32× | | | off=0 on=0/172 class=0 max ang=2.12e-10 | | |
| C6 | python | 34.194 | 0.03738 | 479.14 | 16012 | 372 | 0 |
| C6 | cpp | 1.046 | 0.00096 | 15668 | 16012 | 372 | 0 |
| C6 | compare | wall speedup 32.7×, core speedup 39.14× | | | off=0 on=0/172 class=0 max ang=3.33e-10 | | |
| C7 | python | 36.422 | 0.03985 | 449.83 | 16020 | 364 | 0 |
| C7 | cpp | 1.083 | 0.00097 | 15122 | 16020 | 364 | 0 |
| C7 | compare | wall speedup 33.62×, core speedup 41.17× | | | off=0 on=0/172 class=0 max ang=1.56e-09 | | |
| C8 | python | 35.652 | 0.03860 | 459.56 | 15990 | 394 | 0 |
| C8 | cpp | 1.171 | 0.00108 | 13991 | 15990 | 394 | 0 |
| C8 | compare | wall speedup 30.44×, core speedup 35.66× | | | off=0 on=0/176 class=0 max ang=7.29e-10 | | |
| C9 | python | 35.032 | 0.03820 | 467.69 | 15992 | 392 | 0 |
| C9 | cpp | 1.119 | 0.00100 | 14643 | 15992 | 392 | 0 |
| C9 | compare | wall speedup 31.31×, core speedup 38.32× | | | off=0 on=0/176 class=0 max ang=1.81e-10 | | |

- 128² matched Python wall 317.103 s, 0.34401 core-hours, 516.68 rays/s
- 128² matched C++ wall 9.389 s, 0.00815 core-hours, 17450 rays/s
- Measured 128² matched speedup: 33.77× wall, 42.19× core-hours

## Measured 1024² C0

- python: wall 715.448 s, core-hours 0.79087, rays/s 1465.6, escaped 1048576, captured 0, unresolved 0, nfev 181836936
- cpp: wall 23.446 s, core-hours 0.01164, rays/s 44723, escaped 1048576, captured 0, unresolved 0, nfev 214650300
- Comparison: off-edge 0, on-edge 0/0, class-mask diffs 0, unresolved cpp/python 0/0, max angular error 1.37e-14 rad
- Measured 1024² C0 speedup: 30.51× wall, 67.94× core-hours

## #19 moving-observer sample

Sampled views: D0, D5, D5_outward, D8, D10, D10_outward, D11, D11_outward, D_off_equatorial at 32².
Sample cheap+tight speedup: 39.06× wall, 45.19× core-hours.

| View | Pass | Python wall (s) | C++ wall (s) | Python core-hours | C++ core-hours | Wall speedup |
|---|---|---:|---:|---:|---:|---:|
| D0 | cheap | 0.754 | 0.021 | 0.00076 | 0.00001 | 35.68 |
| D5 | cheap | 1.472 | 0.026 | 0.00120 | 0.00002 | 57.15 |
| D5_outward | cheap | 1.280 | 0.027 | 0.00132 | 0.00002 | 47.65 |
| D8 | cheap | 1.453 | 0.042 | 0.00141 | 0.00004 | 34.66 |
| D10 | cheap | 0.034 | 0.012 | 0.00002 | 0.00000 | 2.947 |
| D10_outward | cheap | 1.088 | 0.035 | 0.00117 | 0.00003 | 30.76 |
| D11 | cheap | 1.035 | 0.031 | 0.00097 | 0.00003 | 33.66 |
| D11_outward | cheap | 1.389 | 0.047 | 0.00147 | 0.00004 | 29.52 |
| D_off_equatorial | cheap | 2.187 | 0.059 | 0.00210 | 0.00006 | 36.83 |
| D0 | tight | 0.887 | 0.021 | 0.00093 | 0.00001 | 42.59 |
| D5 | tight | 2.832 | 0.038 | 0.00229 | 0.00003 | 75.15 |
| D5_outward | tight | 2.093 | 0.038 | 0.00219 | 0.00003 | 55.55 |
| D8 | tight | 2.422 | 0.067 | 0.00249 | 0.00007 | 36.04 |
| D10 | tight | 0.033 | 0.011 | 0.00002 | 0.00000 | 2.891 |
| D10_outward | tight | 1.977 | 0.055 | 0.00213 | 0.00005 | 36.22 |
| D11 | tight | 2.049 | 0.055 | 0.00182 | 0.00005 | 37.56 |
| D11_outward | tight | 2.352 | 0.070 | 0.00254 | 0.00007 | 33.61 |
| D_off_equatorial | tight | 3.602 | 0.087 | 0.00375 | 0.00009 | 41.23 |

## Updated 1024² M1 comparison projection

Full two-pass 1024² C0–C9 was not run. Wall time is projected from observed wall time; core-hours are projected from observed process CPU time.

- Python projected two-pass: 54878.1 s wall (15.24 h) on 4 workers, 59.04 core-hours
- C++ projected two-pass: 1391.1 s wall (0.39 h) on 4 workers, 1.28 core-hours
- Projected speedup: 39.45× wall, 46.07× core-hours

Assumptions:
- pixel cost scales with resolution as (1024/128)² from the short matched cheap runs
- calibration tight/cheap core-second ratio on the representative subset
- calibration tight/cheap wall-time ratio on the representative subset
- wall time is projected from observed wall time at the same worker count, not from core-seconds divided by workers
- core-hours are projected from observed process CPU time
- captured pixels remain cheap because classification happens before integration
- the same worker count is used for the projection
- this projection is not a substitute for a measured full batch

## Updated #19 production projection

- Python projected 17-view two-pass 1024²: 15.55 h wall, 55.31 core-hours
- C++ projected 17-view two-pass 1024²: 0.40 h wall, 1.22 core-hours
- Projected #19 speedup: 39.06× wall, 45.19× core-hours
- Python range: 0.45–28.62 wall-hours, 1.12–100.34 core-hours
- C++ range: 0.14–0.71 wall-hours, 0.19–2.56 core-hours

Assumptions:
- m2/ has no frozen D0–D11 table; views follow issue #19 plus the audit additions that make 17 frames
- flat controls use r_o = 10, matching m2.validate Minkowski cameras
- production resolution is 1024² with cheap and tight passes, matching the #19 plan
- sample mean core-seconds and wall seconds at 32² scale by (1024/32)²
- wall time is projected from observed wall time, not from core-seconds divided by workers
- the range uses the cheapest and dearest sampled views as per-view bounds
- D10 inward is capture-dominated; D10_outward and D11 carry the escaped near-horizon cost
- this estimate does not start the #19 production batch

## Summary

- Same-machine 128² matched speedup: 33.77× wall, 42.19× core-hours
- Same-machine 1024² C0 speedup: 30.51× wall, 67.94× core-hours
- Same-machine #19 sample speedup: 39.06× wall, 45.19× core-hours
- Every speedup above is a ratio of measured timings from this run.

Reproducible commands:

    python3 -m m3.native_benchmark
    python3 -m m3.native_benchmark --fast
    python3 -m pytest tests/test_m4_native_benchmark.py
