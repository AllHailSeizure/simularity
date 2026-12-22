# M3.4 Cartesian timing baseline

Short matched measurements of the Boyer–Lindquist M1 path and the validated Cartesian Kerr–Schild path. Historical M1 numbers are labelled separately.

## Hardware and software

- CPU: Intel(R) Xeon(R) Processor
- Cores: 4
- Workers: 4
- Git revision: `3fb0e2703df65d2a3f9378746c1c92754eb2c705`
- Master commit: `b41fdb46fd895368ee7d34a4d4c012aede46b37b`
- Python: 3.12.3
- NumPy: 2.5.5
- SciPy: 1.18.1
- Cache state: cold process start; no field-archive resume; frames rendered in memory only
- Platform: Linux-6.12.120+-x86_64-with-glibc2.39

## Cartesian cheap calibration

Reference: Cartesian tight `rtol=1e-13`, `atol=1e-14`.
Rule: zero off-edge colour differences and at most 1% of shadow-edge pixels; class masks compared separately and required to match; at most 0 unresolved rays in each cheap and tight frame; a non-empty escaped comparison population; escaped-ray sky error versus the Cartesian tight reference ≤ 1e-08 rad.
Calibration resolution: 64² on C3, C4, C7.

Chosen Cartesian cheap tolerance: `mid` `rtol=1e-10`, `atol=1e-12`.

| Candidate | rtol | atol | Pass | Wall (s) |
|---|---:|---:|---|---:|
| loose | 1e-06 | 1e-08 | no | 15.564 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=1.84e-05 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=7.93e-05 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=1.22e-05 | |
| bl-cheap | 1e-08 | 1e-10 | no | 19.070 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=1.58e-07 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=1.19e-06 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=7.23e-07 | |
| mid | 1e-10 | 1e-12 | yes | 26.309 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=1.46e-09 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=7.13e-09 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=6.01e-09 | |
| strict | 1e-11 | 1e-13 | yes | 31.614 |
| ↳ C3 vs tight | | | off=0 on=0/88 class=0 unresolved=0/0 max ang=2.57e-10 | |
| ↳ C4 vs tight | | | off=0 on=0/152 class=0 unresolved=0/0 max ang=6.09e-10 | |
| ↳ C7 vs tight | | | off=0 on=0/84 class=0 unresolved=0/0 max ang=9.77e-10 | |

## Short matched runs

Resolution 128², cheap `rtol=1e-10`, `atol=1e-12`, 4 workers. Both paths traced the same C0–C9 cameras.

| Config | Path | Wall (s) | Core-hours | ms/pixel | ms/escaped | Steps | nfev | Escaped | Captured | Unresolved |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | KS | 11.086 | 0.01226 | 2.693 | 2.693 | 206714 | 2841912 | 16384 | 0 | 0 |
| C0 | BL | 21.856 | 0.02397 | 5.267 | 5.267 | 729608 | 10983728 | 16384 | 0 | 0 |
| C0 | compare | | | | | | | off=0 on=0/0 class=0 max ang=7.13e-11 | | |
| C1 | KS | 31.897 | 0.03472 | 7.63 | 7.821 | 590924 | 8611640 | 15984 | 400 | 0 |
| C1 | BL | 22.312 | 0.02399 | 5.272 | 5.404 | 736432 | 11101292 | 15984 | 400 | 0 |
| C1 | compare | | | | | | | off=0 on=0/176 class=0 max ang=1.8e-09 | | |
| C2 | KS | 28.833 | 0.03061 | 6.726 | 7.246 | 552116 | 7396964 | 15208 | 1176 | 0 |
| C2 | BL | 21.156 | 0.02157 | 4.74 | 5.107 | 698436 | 9760164 | 15208 | 1176 | 0 |
| C2 | compare | | | | | | | off=0 on=0/304 class=0 max ang=3.13e-09 | | |
| C3 | KS | 34.751 | 0.03818 | 8.389 | 8.589 | 594083 | 8694928 | 16004 | 380 | 0 |
| C3 | BL | 22.249 | 0.02396 | 5.266 | 5.391 | 738494 | 11135050 | 16004 | 380 | 0 |
| C3 | compare | | | | | | | off=0 on=0/172 class=0 max ang=3.5e-09 | | |
| C4 | KS | 30.988 | 0.03272 | 7.189 | 7.739 | 556817 | 7484274 | 15220 | 1164 | 0 |
| C4 | BL | 21.252 | 0.02152 | 4.728 | 5.089 | 702644 | 9816378 | 15220 | 1164 | 0 |
| C4 | compare | | | | | | | off=0 on=0/308 class=0 max ang=1.09e-07 | | |
| C5 | KS | 35.250 | 0.03821 | 8.396 | 8.595 | 594083 | 8694928 | 16004 | 380 | 0 |
| C5 | BL | 23.053 | 0.02477 | 5.443 | 5.572 | 738494 | 11135050 | 16004 | 380 | 0 |
| C5 | compare | | | | | | | off=0 on=0/172 class=0 max ang=3.5e-09 | | |
| C6 | KS | 33.328 | 0.03665 | 8.053 | 8.24 | 585594 | 8559890 | 16012 | 372 | 0 |
| C6 | BL | 23.209 | 0.02502 | 5.499 | 5.626 | 777388 | 11535844 | 16012 | 372 | 0 |
| C6 | compare | | | | | | | off=0 on=0/172 class=0 max ang=1e-08 | | |
| C7 | KS | 36.149 | 0.03907 | 8.585 | 8.78 | 634020 | 9537328 | 16020 | 364 | 0 |
| C7 | BL | 26.672 | 0.02915 | 6.406 | 6.551 | 931815 | 13710323 | 16020 | 364 | 0 |
| C7 | compare | | | | | | | off=0 on=0/172 class=0 max ang=8.66e-09 | | |
| C8 | KS | 34.017 | 0.03733 | 8.201 | 8.403 | 592106 | 8644486 | 15990 | 394 | 0 |
| C8 | BL | 23.649 | 0.02517 | 5.53 | 5.666 | 736983 | 11111239 | 15990 | 394 | 0 |
| C8 | compare | | | | | | | off=0 on=0/176 class=0 max ang=4.53e-09 | | |
| C9 | KS | 36.618 | 0.03971 | 8.726 | 8.94 | 583841 | 8525230 | 15992 | 392 | 0 |
| C9 | BL | 24.173 | 0.02583 | 5.676 | 5.815 | 775228 | 11503963 | 15992 | 392 | 0 |
| C9 | compare | | | | | | | off=0 on=0/176 class=0 max ang=1.34e-08 | | |

## Measured 1024² C0

- KS: wall 713.725 s, core-hours 0.78937, escaped 1048576, captured 0, unresolved 0, nfev 181836936
- BL: wall 1338.467 s, core-hours 1.47796, escaped 1048576, captured 0, unresolved 0, nfev 703950080
- Comparison: off-edge 0, on-edge 0/0, class-mask diffs 0, unresolved KS/BL 0/0, max angular error 1.02e-10 rad

## Gate for the full 1024² two-pass batch

- Projected Cartesian cheap pass: 78211.8 core-seconds
- Projected Cartesian tight pass: 133329.9 core-seconds
- Projected two-pass total: 52885.4 s wall (14.69 h) on 4 workers, 58.76 core-hours
- Historical M1 budget: 36985.9 s / 10.27 h on 4 cores
- Departure from historical M1 wall time: 15899.5 s
- Gate decision: **defer-until-after-8**
- projected two-pass 1024² Cartesian batch is a multi-hour inner-loop workload; defer the full batch until after #8 and hand these numbers to #8
- Full two-pass 1024² C0–C9 Cartesian batch was not run in this report.

Assumptions:
- pixel cost scales with resolution as (1024/128)² from the short matched cheap runs
- calibration tight/cheap core-second ratio on the representative subset
- captured pixels remain cheap because classification happens before integration
- the same worker count is used for the projection
- this projection is not a substitute for a measured full batch

## Inner-loop profile

Camera setup 8.1533e-04 s, launch 6.7844e-05 s, constants 1.3845e-04 s, scalar RHS kernel 2.4821e-05 s, kerr_radius 6.0126e-06 s, dense metric derivatives 3.3975e-04 s, Cartesian integrate 2.7983e-02 s, full trace 3.2098e-02 s.
Same-workload Cartesian RHS 5.5889e-03 s (1728 evals), Cartesian integrate 2.7983e-02 s, RHS share 0.1997, solver overhead 0.02239 s, M1 tail 2.6945e-03 s (198 evals).
Mean M1 tail on escaped profiled rays, from the same renderer traces: 4.4909e-04 s.
- hamiltonian_rhs micro-timings are isolated scalar-kernel calls
- inverse_metric_and_derivatives is the dense algebra path; the integrator uses the scalar kernel
- polar-cap / near-axis behaviour is sampled on C7 near-pole
- Cartesian RHS time, Cartesian RHS evals, Cartesian integrate time, and tail evals/time are measured on the same renderer trace_launch, including handoff events and the Carter-conservation callback
- solver overhead is Cartesian integrate time minus Cartesian RHS time on that same renderer integration
- Profile remeasured at `aa10f412aa71d2d3480e3ee0c7e771f5ae3ce6d2` after the same-workload RHS/tail instrumentation fix. Other sections keep the original short-run measurements.

| Config | Ray | Class | Steps | nfev | Cartesian RHS evals | Tail evals | Trace (s) | Integrate (s) | Cartesian RHS (s) | Tail (s) | RHS share |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C0 | axis | escaped | 13 | 171 | 154 | 17 | 2.9229e-03 | 0.002441 | 4.481e-05 | 0.000333 | 0.01835 |
| C0 | corner | escaped | 12 | 183 | 142 | 41 | 2.8059e-03 | 0.002169 | 4.086e-05 | 0.0004959 | 0.01884 |
| C3 | axis | captured | 0 | 0 | 0 | 0 | 6.3623e-05 | n/a | 0 | n/a | n/a |
| C3 | corner | escaped | 27 | 375 | 334 | 41 | 6.2804e-03 | 0.005537 | 0.001279 | 0.0004967 | 0.231 |
| C4 | axis | captured | 0 | 0 | 0 | 0 | 5.9854e-05 | n/a | 0 | n/a | n/a |
| C4 | corner | escaped | 30 | 375 | 358 | 17 | 6.3777e-03 | 0.005803 | 0.001393 | 0.0003442 | 0.24 |
| C7 | axis | captured | 0 | 0 | 0 | 0 | 5.7086e-05 | n/a | 0 | n/a | n/a |
| C7 | corner | escaped | 28 | 375 | 334 | 41 | 6.3247e-03 | 0.005571 | 0.001279 | 0.0005154 | 0.2297 |
| C7 | near-pole | escaped | 31 | 447 | 406 | 41 | 7.2060e-03 | 0.006462 | 0.001552 | 0.0005094 | 0.2402 |

cProfile cumulative top entries:

```
         90133 function calls in 0.063 seconds

   Ordered by: cumulative time
   List reduced from 166 to 25 due to restriction <25>

   ncalls  tottime  percall  cumtime  percall filename:lineno(function)
        9    0.000    0.000    0.063    0.007 /agent/repos/simularity/m3/trace.py:389(trace_launch)
       12    0.001    0.000    0.056    0.005 /agent/repos/simularity/m3/integrator.py:231(integrate_hamiltonian)
       18    0.001    0.000    0.048    0.003 /home/ubuntu/.local/lib/python3.12/site-packages/scipy/integrate/_ivp/ivp.py:160(solve_ivp)
      141    0.000    0.000    0.032    0.000 /home/ubuntu/.local/lib/python3.12/site-packages/scipy/integrate/_ivp/base.py:179(step)
      141    0.001    0.000    0.032    0.000 /home/ubuntu/.local/lib/python3.12/site-packages/scipy/integrate/_ivp/rk.py:111(_step_impl)
      153    0.006    0.000    0.027    0.000 /home/ubuntu/.local/lib/python3.12/site-packages/scipy/integrate/_ivp/rk.py:14(rk_step)
     1926    0.001    0.000    0.021    0.000 /home/ubuntu/.local/lib/python3.12/site-packages/scipy/integrate/_ivp/base.py:156(fun)
     1926    0.001    0.000    0.021    0.000 /home/ubuntu/.local/lib/python3.12/site-packages/scipy/integrate/_ivp/base.py:23(fun_wrapped)
     1728    0.004    0.000    0.018    0.000 /agent/repos/simularity/m3/integrator.py:275(rhs)
      330    0.003    0.000    0.013    0.000 /agent/repos/simularity/m3/trace.py:126(constants_from_ks)
     1728    0.006    0.000    0.013    0.000 /agent/repos/simularity/m3/integrator.py:123(hamiltonian_rhs)
     2582    0.003    0.000    0.011    0.000 /agent/repos/simularity/m3/geometry.py:138(kerr_radius)
      169    0.001    0.000    0.010    0.000 /agent/repos/simularity/m3/integrator.py:207(_sample_conservation)
      181    0.000    0.000    0.007    0.000 /agent/repos/simularity/m3/trace.py:177(q_now)
     2822    0.001    0.000    0.007    0.000 /agent/repos/simularity/m3/geometry.py:69(_finite)
      499    0.001    0.000    0.007    0.000 /agent/repos/simularity/m3/geometry.py:192(inverse_metric)
      134    0.000    0.000    0.006    0.000 /agent/repos/simularity/m3/trace.py:277(_radial_momentum)
     2822    0.002    0.000    0.005    0.000 {built-in method builtins.all}
       18    0.000    0.000    0.005    0.000 /home/ubuntu/.local/lib/python3.12/site-packages/scipy/integrate/_ivp/ivp.py:80(handle_events)
       33    0.000    0.000    0.005    0.000 /home/ubuntu/.local/lib/python3.12/site-packages/scipy/optimize/_zeros_py.py:724(brentq)
       33    0.000    0.000    0.005    0.000 {built-in method scipy.optimize._zeros._brentq}
      270    0.000    0.000    0.005    0.000 /home/ubuntu/.local/lib/python3.12/site-packages/scipy/optimize/_zeros_py.py:106(f_raise)
      104    0.000    0.000    0.004    0.000 /agent/repos/simularity/m3/trace.py:300(after_turn)
       18    0.000    0.000    0.004    0.000 /home/ubuntu/.local/lib/python3.12/site-packages/scipy/integrate/_ivp/ivp.py:52(solve_event_equation)
        6    0.000    0.000    0.004    0.001 /agent/repos/simularity/m3/trace.py:331(_sky_from_handoff)
```

## M2 #19 cost estimate

Sampled views: D0, D5, D5_outward, D8, D10, D10_outward, D11, D11_outward, D_off_equatorial at 32².
Projected 17-view two-pass 1024² cost: 13.67 h wall, 54.67 core-hours.
Range: 0.25–25.58 wall-hours, 1.00–102.31 core-hours.

Assumptions:
- m2/ has no frozen D0–D11 table; views follow issue #19 plus the audit additions that make 17 frames
- flat controls use r_o = 10, matching m2.validate Minkowski cameras
- production resolution is 1024² with cheap and tight passes, matching the #19 plan
- sample mean core-seconds at 32² scales by (1024/32)²
- the range uses the cheapest and dearest sampled views as per-view bounds
- D10 inward is capture-dominated; D10_outward and D11 carry the escaped near-horizon cost
- this estimate does not start the #19 production batch

| View | Pass | Wall (s) | Core-hours | Escaped | Captured | Unresolved |
|---|---|---:|---:|---:|---:|---:|
| D0 | cheap | 0.751 | 0.00076 | 1024 | 0 | 0 |
| D5 | cheap | 1.480 | 0.00121 | 664 | 360 | 0 |
| D5_outward | cheap | 1.113 | 0.00119 | 1024 | 0 | 0 |
| D8 | cheap | 1.325 | 0.00136 | 508 | 516 | 0 |
| D10 | cheap | 0.031 | 0.00002 | 0 | 1024 | 0 |
| D10_outward | cheap | 1.092 | 0.00118 | 644 | 380 | 0 |
| D11 | cheap | 1.054 | 0.00100 | 528 | 496 | 0 |
| D11_outward | cheap | 1.316 | 0.00140 | 1024 | 0 | 0 |
| D_off_equatorial | cheap | 2.158 | 0.00213 | 874 | 150 | 0 |
| D0 | tight | 0.849 | 0.00093 | 1024 | 0 | 0 |
| D5 | tight | 2.783 | 0.00227 | 664 | 360 | 0 |
| D5_outward | tight | 2.057 | 0.00209 | 1024 | 0 | 0 |
| D8 | tight | 2.459 | 0.00248 | 508 | 516 | 0 |
| D10 | tight | 0.029 | 0.00002 | 0 | 1024 | 0 |
| D10_outward | tight | 2.029 | 0.00217 | 644 | 380 | 0 |
| D11 | tight | 1.936 | 0.00182 | 528 | 496 | 0 |
| D11_outward | tight | 2.418 | 0.00259 | 1024 | 0 | 0 |
| D_off_equatorial | tight | 3.679 | 0.00365 | 874 | 150 | 0 |

## Handoff to #8

- Optimization worthwhile: True
- Assessment: The projected Cartesian 1024² two-pass C0–C9 batch is a multi-hour inner-loop workload on this machine, so a faster integrator in #8 looks worthwhile before #19. The scalar Hamiltonian RHS and SciPy DOP853 dominate the Cartesian trace. Mean KS/BL wall-time ratio on the short matched runs is 1.359.
- Validation: Any #8 fast path must keep the plain NumPy/SciPy Cartesian integrator as the reference, match ray classes away from the shadow edge, and pass the frozen #34 suite (`python3 -m m3.validate`) plus M1 R1–R5 / V1–V13 and #18. Independent physical accuracy is required; uniform 1e-12 rad matching near the shadow edge is not.
- Remaining uncertainty:
  - 1024² cost is projected from 128² (or the fast size) plus one measured 1024² config when that run is enabled
  - tight/cheap ratio is taken from the calibration subset, not from a full C0–C9 tight pass
  - M2 production views are not frozen in m2/; the 17-view table is reconstructed from #19
  - near-horizon D10/D11 costs can move if unresolved or whirling rays appear at 1024²
  - this machine's CPU and 4-worker pool may differ from the historical M1 host

Reproducible commands:

    python3 -m m3.benchmark
    python3 -m m3.benchmark --fast
    python3 -m m3.validate
    python3 -m pytest tests/test_m3_benchmark.py
