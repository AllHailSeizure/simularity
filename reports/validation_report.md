# Milestone 1 validation

Failures: 0

| Check | Configuration | Result | Detail |
|---|---|---|---|
| R1 | Schw | pass | max /Δφ−table/=0.00000000000496739246131810282231683017985099045431 at α=90° (limit 1e-11) |
| R1 | outward | pass | α=175° sweep=0.08906713892007602477076138312 /30−40/=1.63437656803690645759630059424e-31 /sweep−(π−α)/=0.00180067632035954592457684469559; α=5° captured=True |
| R2 | Schw | pass | ε=0.000001: /exact−SDL/=0.000005039585165931242454905487890945292875711 (limit 0.00001); ε=0.000000001: /exact−SDL/=0.000000006958408079622601850036521773363777223985 (limit 0.00000001) |
| R3 | a=0.9 | pass | pro rel(r)=1.270688946092635640029640068074818301295e-41 /R//scale=1.851554416666768493440866846906138676196e-41 /η/=6.887066370302688994878046884728992444959e-40 /ξ−solved/=3.274339677606882793720586094139434747168e-41; retro rel(r)=6.363073975572084486198895147796634136535e-42 /R//scale=2.513995420445866613297843806446661152137e-41 /η/=2.000871360305931742161643178130382006514e-39 /ξ−solved/=1.613350830250310217191932289812252246044e-40; r=2.2 /R//scale=6.272487955603525138997168360801034326862e-41; r=2.8 /R//scale=0.0; r=3.1 /R//scale=0.0; polar /ξ/=9.811504322156411742394074321504941444809e-41 /R//scale=1.710577781933509802941933377490574855431e-41; r+=1.435889894354067355223698198385961565914 |
| R4 | a=0 | pass | right10 ang=1.102234370528992167484303985090402645774e-16; tangential ang=2.004550034796610841467778765527656824731e-17; up10 ang=1.106639988892311020632740719743043241097e-16; down10 ang=1.106639988892311020632740491068313166411e-16; printed up ang=3.300758004653631354833541695567461493877e-16 poles=1; printed down ang=3.300758004653631354833541695567461493877e-16 poles=1 |
| R4 | narrow | pass | ang=1.41010125392959887424568e-25 /θ∞−θ_o/=1.925595426239854363782169e-9 (a frozen latitude would miss by ~1e-9) |
| R5 | C3 | pass | class=escaped conv(30↔40)=6.5322669284477535852e-31 vs printed=5.345212752842141104e-16 ODE−quad=2.3961054169036892376e-14 (limits 1e-15, 1e-12) |
| R5 | C5 | pass | class=escaped conv(30↔40)=6.5322669284477535852e-31 vs printed=5.345212752842141104e-16 ODE−quad=2.3961054169036892376e-14 (limits 1e-15, 1e-12) |
| R5 | C4 | pass | class=escaped conv(30↔40)=2.4647703323025218065e-30 vs printed=4.8567108208449642179e-16 ODE−quad=3.0230585157182544646e-14 (limits 1e-15, 1e-12) |
| R5 | C6 | pass | class=escaped conv(30↔40)=6.0248115541144300739e-30 vs printed=5.6727857617616151086e-16 ODE−quad=3.5727652733518874177e-15 (limits 1e-15, 1e-12) |
| R5 | C7 | pass | class=escaped conv(30↔40)=5.1012411880107497068e-28 vs printed=1.9527353168380331502e-16 ODE−quad=5.3664869176837269782e-15 (limits 1e-15, 1e-12) |
| R5 | C9 | pass | class=escaped conv(30↔40)=1.1927325024081732456e-29 vs printed=2.4830807061579769258e-16 ODE−quad=4.0674850314546023638e-15 (limits 1e-15, 1e-12) |
| R5 | degenerate | pass | principal-null dθ=4.685202688288633314701338e-26 inward=captured; separatrix class=escaped θ=1.038127669452253777036125 poles=0 |
| setup | r+ | pass | /r+ − high/=2.220e-16 (limit 1e-15); r+=1.435889894354067355223698198385961565914 |
| setup | sympy | pass | all identities |
| setup | normalisation | pass | max /-p·u − 1/=2.220e-16 |
| setup | null0 | pass | max /g p p//E² at launch=5.638e-16 |
| setup | tetrad | pass | max /g(e_a,e_b)−η/=4.441e-16 |
| setup | ergosphere | pass | g_tt < 0 at every observer |
| setup | rtol-floor | pass | validation rtol 1e-13 is above the SciPy floor 2.220446e-14; effective=1e-13 |
| V2 | C1 | pass | hypot/atan2 max relative=2.005e-16; radial /b/M/=0.000e+00; up α=1.745329e-01 sinα=1.736482e-01 b=8.8614464593361841e+00 ξ=-0.0000000000000000e+00 pθ/E=8.8614464593361841e+00; right α=1.745329e-01 sinα=1.736482e-01 b=8.8614464593361841e+00 ξ=-8.8614464593361841e+00; left α=1.745329e-01 sinα=1.736482e-01 b=8.8614464593361841e+00 ξ=8.8614464593361841e+00 |
| V2 | C2 | pass | hypot/atan2 /b − formula//formula=1.144e-16 α=1.745329e-01 |
| V2 | C0 | n/a | Schwarzschild impact-parameter regression is C1 and C2 |
| V2 | C3 | n/a | Schwarzschild impact-parameter regression is C1 and C2 |
| V2 | C4 | n/a | Schwarzschild impact-parameter regression is C1 and C2 |
| V2 | C5 | n/a | Schwarzschild impact-parameter regression is C1 and C2 |
| V2 | C6 | n/a | Schwarzschild impact-parameter regression is C1 and C2 |
| V2 | C7 | n/a | Schwarzschild impact-parameter regression is C1 and C2 |
| V2 | C8 | n/a | Schwarzschild impact-parameter regression is C1 and C2 |
| V2 | C9 | n/a | Schwarzschild impact-parameter regression is C1 and C2 |
| V3 | C0 | n/a | flat identity is V1, not the curved reference |
| V4 | C0 | n/a | no shadow edge |
| V9 | C0 | n/a | zero-spin limit is C1 and C2 |
| V3 | C1 | pass | n=1000/1000 missing=0 class_bad=0 max ang=4.669e-12 (limit 1e-08) |
| V9 | C1 | pass | vs elliptic n=1000 bad=0 max ang=4.669e-12 |
| V4 | C1 | pass | n=192 misses=0 |
| V8 | C1 | pass | n=1000 bad=0 max ang=1.070e-15 |
| V10 | C1 | pass | sampled rays=1211 failures=0 incomplete=0 max /gpp//E²=2.866e-12 |
| V11 | C1 | pass | max /g p p//E²=2.866e-12 (limit 1e-10) on 1211 rays; h failures=0 incomplete=0 |
| V13 | C1 | pass | max vs reference=3.853e-14 spread=3.456e-15 max /w+E/=1.110e-16 |
| V3 | C2 | pass | n=1000/1000 missing=0 class_bad=0 max ang=9.452e-13 (limit 1e-08) |
| V9 | C2 | pass | vs elliptic n=1000 bad=0 max ang=9.452e-13 |
| V4 | C2 | pass | n=192 misses=0 |
| V8 | C2 | pass | n=1000 bad=0 max ang=7.983e-16 |
| V10 | C2 | pass | sampled rays=1211 failures=0 incomplete=0 max /gpp//E²=2.111e-12 |
| V11 | C2 | pass | max /g p p//E²=2.111e-12 (limit 1e-10) on 1211 rays; h failures=0 incomplete=0 |
| V13 | C2 | pass | max vs reference=1.551e-13 spread=8.366e-14 max /w+E/=4.208e-14 |
| V3 | C3 | pass | n=1000/1000 missing=0 class_bad=0 max ang=3.373e-12 (limit 1e-08) |
| V9 | C3 | n/a | zero-spin limit is C1 and C2 |
| V4 | C3 | pass | n=192 misses=0 |
| V8 | C3 | pass | n=1000 bad=0 max ang=8.630e-16 |
| V10 | C3 | pass | sampled rays=1211 failures=0 incomplete=0 max /gpp//E²=2.528e-11 |
| V11 | C3 | pass | max /g p p//E²=2.528e-11 (limit 1e-10) on 1211 rays; h failures=0 incomplete=0 |
| V13 | C3 | pass | max vs reference=5.443e-14 spread=4.302e-15 max /w+E/=3.331e-16 |
| V3 | C4 | pass | n=1000/1000 missing=0 class_bad=0 max ang=1.125e-12 (limit 1e-08) |
| V9 | C4 | n/a | zero-spin limit is C1 and C2 |
| V4 | C4 | pass | n=192 misses=0 |
| V8 | C4 | pass | n=1000 bad=0 max ang=9.670e-16 |
| V10 | C4 | pass | sampled rays=1211 failures=0 incomplete=0 max /gpp//E²=2.178e-11 |
| V11 | C4 | pass | max /g p p//E²=2.178e-11 (limit 1e-10) on 1211 rays; h failures=0 incomplete=0 |
| V13 | C4 | pass | max vs reference=2.571e-13 spread=1.335e-13 max /w+E/=5.185e-14 |
| V3 | C5 | pass | n=1000/1000 missing=0 class_bad=0 max ang=5.704e-12 (limit 1e-08) |
| V9 | C5 | n/a | zero-spin limit is C1 and C2 |
| V4 | C5 | pass | n=192 misses=0 |
| V8 | C5 | pass | n=1000 bad=0 max ang=8.668e-16 |
| V10 | C5 | pass | sampled rays=1211 failures=0 incomplete=0 max /gpp//E²=1.390e-11 |
| V11 | C5 | pass | max /g p p//E²=1.390e-11 (limit 1e-10) on 1211 rays; h failures=0 incomplete=0 |
| V13 | C5 | pass | max vs reference=5.559e-14 spread=1.063e-14 max /w+E/=0.000e+00 |
| V3 | C6 | pass | n=1000/1000 missing=0 class_bad=0 max ang=3.001e-12 (limit 1e-08) |
| V9 | C6 | n/a | zero-spin limit is C1 and C2 |
| V4 | C6 | pass | n=192 misses=0 |
| V8 | C6 | n/a | not an equatorial configuration |
| V10 | C6 | pass | sampled rays=1211 failures=0 incomplete=0 max /gpp//E²=1.564e-11 |
| V11 | C6 | pass | max /g p p//E²=1.564e-11 (limit 1e-10) on 1211 rays; h failures=0 incomplete=0 |
| V13 | C6 | pass | max vs reference=7.819e-14 spread=1.706e-14 max /w+E/=3.331e-16 |
| V3 | C7 | pass | n=1000/1000 missing=0 class_bad=0 max ang=2.135e-12 (limit 1e-08) |
| V9 | C7 | n/a | zero-spin limit is C1 and C2 |
| V4 | C7 | pass | n=192 misses=0 |
| V8 | C7 | n/a | not an equatorial configuration |
| V10 | C7 | pass | sampled rays=1211 failures=0 incomplete=0 max /gpp//E²=3.104e-12 |
| V11 | C7 | pass | max /g p p//E²=3.104e-12 (limit 1e-10) on 1211 rays; h failures=0 incomplete=0 |
| V13 | C7 | pass | max vs reference=1.081e-12 spread=5.325e-14 max /w+E/=4.441e-16 |
| V3 | C8 | pass | n=1000/1000 missing=0 class_bad=0 max ang=4.030e-12 (limit 1e-08) |
| V9 | C8 | n/a | zero-spin limit is C1 and C2 |
| V4 | C8 | pass | n=192 misses=0 |
| V8 | C8 | pass | n=1000 bad=0 max ang=7.473e-16 |
| V10 | C8 | pass | sampled rays=1211 failures=0 incomplete=0 max /gpp//E²=3.475e-12 |
| V11 | C8 | pass | max /g p p//E²=3.475e-12 (limit 1e-10) on 1211 rays; h failures=0 incomplete=0 |
| V13 | C8 | pass | max vs reference=5.002e-14 spread=4.098e-15 max /w+E/=1.110e-16 |
| V3 | C9 | pass | n=1000/1000 missing=0 class_bad=0 max ang=4.191e-12 (limit 1e-08) |
| V3 | C9-pixel-219-243 | pass | integer pixel (219, 243) radial separation 0.14636279578455555°; ang=5.675e-14 |
| V9 | C9 | n/a | zero-spin limit is C1 and C2 |
| V4 | C9 | pass | n=192 misses=0 |
| V8 | C9 | n/a | not an equatorial configuration |
| V10 | C9 | pass | sampled rays=1211 failures=0 incomplete=0 max /gpp//E²=5.238e-12 |
| V11 | C9 | pass | max /g p p//E²=5.238e-12 (limit 1e-10) on 1211 rays; h failures=0 incomplete=0 |
| V13 | C9 | pass | max vs reference=9.566e-14 spread=2.263e-14 max /w+E/=2.220e-16 |
| V7 | C3/C5 | pass | n=1000 bad=0 max ang=0.000e+00 |
| V7 | C0 | n/a | spin reversal is the C3/C5 pair |
| V7 | C1 | n/a | spin reversal is the C3/C5 pair |
| V7 | C2 | n/a | spin reversal is the C3/C5 pair |
| V7 | C4 | n/a | spin reversal is the C3/C5 pair |
| V7 | C6 | n/a | spin reversal is the C3/C5 pair |
| V7 | C7 | n/a | spin reversal is the C3/C5 pair |
| V7 | C8 | n/a | spin reversal is the C3/C5 pair |
| V7 | C9 | n/a | spin reversal is the C3/C5 pair |
| V3 | C9-synthetic | pass | index-51 stand-in radial sep 0.16564° at ψ=51°; ang=1.063e-12 |
| V8 | C0 | pass | n=1000 bad=0 max ang=9.751e-16 |
| V10 | C0 | pass | sampled rays=1003 failures=0 incomplete=0 max /gpp//E²=1.988e-13 |
| V11 | C0 | pass | max /g p p//E²=1.988e-13 (limit 1e-10) on 1003 rays; h failures=0 incomplete=0 |
| V13 | C0 | pass | max vs reference=4.249e-14 spread=3.310e-14 max /w+E/=1.910e-14 |
| V12 | C0 | n/a | class mask is scored with the renders and the flat count |
| V5 | C0 | n/a | no critical curve |
| V6 | C0 | n/a | no critical curve |
| V5 | C1 | pass | max /bisect−curve/=5.487e-12 rad (limit 1e-07) |
| V6 | C1 | pass | /bisect−curve/=5.487e-12 image=(-5.8441783,5.8441783) printed Δ=(5.695e-09,-5.695e-09)° ξ left=5.196152e+00 right=-5.196152e+00 rel=(5.360e-11,5.360e-11) |
| V5 | C2 | pass | max /bisect−curve/=2.259e-11 rad (limit 1e-07) |
| V6 | C2 | pass | /bisect−curve/=2.259e-11 image=(-27.6945615,27.6945615) printed Δ=(-4.521e-07,4.521e-07)° ξ left=5.196152e+00 right=-5.196152e+00 rel=(4.304e-11,4.304e-11) |
| V5 | C3 | pass | max /bisect−curve/=3.458e-11 rad (limit 1e-07) |
| V6 | C3 | pass | /bisect−curve/=2.818e-11 image=(-3.2368915,7.6503999) printed Δ=(-1.379e-08,3.303e-08)° ξ left=2.844421e+00 right=-6.832319e+00 pro=2.844421e+00 retro=-6.832319e+00 rel=3.699e-10 aL left=2.508e+00 right=-6.025e+00 |
| V5 | C4 | pass | max /bisect−curve/=3.467e-11 rad (limit 1e-07) |
| V6 | C4 | pass | /bisect−curve/=1.818e-11 image=(-15.8522740,36.0157279) printed Δ=(-1.338e-08,-1.175e-07)° ξ left=2.844421e+00 right=-6.832319e+00 pro=2.844421e+00 retro=-6.832319e+00 rel=2.419e-11 aL left=2.290e+00 right=-5.500e+00 |
| V5 | C5 | pass | max /bisect−curve/=3.458e-11 rad (limit 1e-07) |
| V6 | C5 | pass | /bisect−curve/=2.818e-11 image=(-7.6503999,3.2368915) printed Δ=(-3.303e-08,1.379e-08)° ξ left=6.832319e+00 right=-2.844421e+00 pro=-2.844421e+00 retro=6.832319e+00 rel=3.699e-10 aL left=-6.025e+00 right=2.508e+00 |
| V5 | C6 | pass | max /bisect−curve/=3.454e-11 rad (limit 1e-07) corrected extents (-3.514054, 7.381069)° /Δ/=0.000e+00° vs stored |
| V6 | C6 | n/a | horizontal sign check is C1–C5 and C8 |
| V5 | C7 | pass | max /bisect−curve/=3.469e-11 rad (limit 1e-07) corrected extents (-5.327817, 5.724213)° /Δ/=0.000e+00° vs stored |
| V6 | C7 | n/a | horizontal sign check is C1–C5 and C8 |
| V5 | C8 | pass | max /bisect−curve/=3.426e-11 rad (limit 1e-07) |
| V6 | C8 | pass | /bisect−curve/=2.284e-11 image=(-4.6273171,6.8845021) printed Δ=(-1.705e-05,2.128e-06)° ξ left=4.096267e+00 right=-6.138156e+00 pro=4.096267e+00 retro=-6.138156e+00 rel=1.886e-10 aL left=2.007e+00 right=-3.007e+00 |
| V5 | C9 | pass | max /bisect−curve/=3.473e-11 rad (limit 1e-07) corrected extents (-4.775953, 6.735779)° /Δ/=0.000e+00° vs stored |
| V6 | C9 | n/a | horizontal sign check is C1–C5 and C8 |
| V12 | C0-geometry | pass | 512: curve=0 potential=0 disagree=0 fixture=0; 1024: curve=0 potential=0 disagree=0 fixture=0 |
| V12 | C1-geometry | pass | 512: curve=6456 potential=6456 disagree=0 fixture=6456; 1024: curve=25904 potential=25904 disagree=0 fixture=25904 |
| V12 | C2-geometry | pass | 512: curve=18916 potential=18916 disagree=0 fixture=18916; 1024: curve=75640 potential=75640 disagree=0 fixture=75640 |
| V12 | C3-geometry | pass | 512: curve=6080 potential=6080 disagree=0 fixture=6080; 1024: curve=24346 potential=24346 disagree=0 fixture=24346 |
| V12 | C4-geometry | pass | 512: curve=18662 potential=18662 disagree=0 fixture=18662; 1024: curve=74646 potential=74646 disagree=0 fixture=74646 |
| V12 | C5-geometry | pass | 512: curve=6080 potential=6080 disagree=0 fixture=6080; 1024: curve=24346 potential=24346 disagree=0 fixture=24346 |
| V12 | C6-geometry | pass | 512: curve=6002 potential=6002 disagree=0 fixture=6002; 1024: curve=24010 potential=24010 disagree=0 fixture=24010 |
| V12 | C7-geometry | pass | 512: curve=5788 potential=5788 disagree=0 fixture=5788; 1024: curve=23160 potential=23160 disagree=0 fixture=23160 |
| V12 | C8-geometry | pass | 512: curve=6372 potential=6372 disagree=0 fixture=6372; 1024: curve=25512 potential=25512 disagree=0 fixture=25512 |
| V12 | C9-geometry | pass | 512: curve=6350 potential=6350 disagree=0 fixture=6350; 1024: curve=25416 potential=25416 disagree=0 fixture=25416 |
| V12 | C7-eta<0 | pass | inward captured outward escaped η=-7.977410e-01 /ΔK//(M²E²)=1.244e-20 /gpp//E²=3.341e-12 |
| V10 | C7-null | pass | principal null K=0.000e+00 ξ=6.836511e-03 η=-7.977410e-01 /ΔK//(M²E²)=1.244e-20 |
| V1 | C0 | pass | max ang=5.178e-12 escaped=262144 captured=0 unresolved=0 (limit 1e-09, 512²) |
| V1 | C1 | n/a | flat identity is C0 |
| V1 | C2 | n/a | flat identity is C0 |
| V1 | C3 | n/a | flat identity is C0 |
| V1 | C4 | n/a | flat identity is C0 |
| V1 | C5 | n/a | flat identity is C0 |
| V1 | C6 | n/a | flat identity is C0 |
| V1 | C7 | n/a | flat identity is C0 |
| V1 | C8 | n/a | flat identity is C0 |
| V1 | C9 | n/a | flat identity is C0 |
| V12 | C0-unresolved | pass | unresolved=0 fraction=0.000e+00 farther than 1e-6 rad: 0 |
| V10 | C0-image | pass | tight 512² max relative=1.186e-13 small-K /ΔK//(ℓ²E²) ≤ all-ray absolute max 2.901e-14 (all-ray absolute max 2.901e-14) |
| V11 | C0-image | pass | tight 512² max /g p p//E²=2.357e-13 |
| V12 | C1-unresolved | pass | unresolved=0 fraction=0.000e+00 farther than 1e-6 rad: 0 |
| V10 | C1-image | pass | tight 512² max relative=5.902e-13 small-K /ΔK//(ℓ²E²) ≤ all-ray absolute max 7.401e-11 (all-ray absolute max 7.401e-11) |
| V11 | C1-image | pass | tight 512² max /g p p//E²=1.928e-12 |
| V12 | C2-unresolved | pass | unresolved=0 fraction=0.000e+00 farther than 1e-6 rad: 0 |
| V10 | C2-image | pass | tight 512² max relative=1.266e-12 small-K /ΔK//(ℓ²E²) ≤ all-ray absolute max 3.444e-11 (all-ray absolute max 3.444e-11) |
| V11 | C2-image | pass | tight 512² max /g p p//E²=3.696e-12 |
| V12 | C3-unresolved | pass | unresolved=0 fraction=0.000e+00 farther than 1e-6 rad: 0 |
| V10 | C3-image | pass | tight 512² max relative=7.336e-13 small-K /ΔK//(ℓ²E²) ≤ all-ray absolute max 7.461e-11 (all-ray absolute max 7.461e-11) |
| V11 | C3-image | pass | tight 512² max /g p p//E²=1.464e-12 |
| V12 | C4-unresolved | pass | unresolved=0 fraction=0.000e+00 farther than 1e-6 rad: 0 |
| V10 | C4-image | pass | tight 512² max relative=1.070e-12 small-K /ΔK//(ℓ²E²) ≤ all-ray absolute max 3.787e-11 (all-ray absolute max 3.787e-11) |
| V11 | C4-image | pass | tight 512² max /g p p//E²=2.783e-12 |
| V12 | C5-unresolved | pass | unresolved=0 fraction=0.000e+00 farther than 1e-6 rad: 0 |
| V10 | C5-image | pass | tight 512² max relative=7.336e-13 small-K /ΔK//(ℓ²E²) ≤ all-ray absolute max 7.461e-11 (all-ray absolute max 7.461e-11) |
| V11 | C5-image | pass | tight 512² max /g p p//E²=1.464e-12 |
| V12 | C6-unresolved | pass | unresolved=0 fraction=0.000e+00 farther than 1e-6 rad: 0 |
| V10 | C6-image | pass | tight 512² max relative=6.089e-13 small-K /ΔK//(ℓ²E²) ≤ all-ray absolute max 9.634e-11 (all-ray absolute max 9.634e-11) |
| V11 | C6-image | pass | tight 512² max /g p p//E²=1.765e-12 |
| V12 | C7-unresolved | pass | unresolved=0 fraction=0.000e+00 farther than 1e-6 rad: 0 |
| V10 | C7-image | pass | tight 512² max relative=3.433e-12 small-K /ΔK//(ℓ²E²)=0.000e+00 (all-ray absolute max 5.966e-10) |
| V11 | C7-image | pass | tight 512² max /g p p//E²=1.398e-12 |
| V12 | C8-unresolved | pass | unresolved=0 fraction=0.000e+00 farther than 1e-6 rad: 0 |
| V10 | C8-image | pass | tight 512² max relative=1.071e-12 small-K /ΔK//(ℓ²E²) ≤ all-ray absolute max 7.248e-11 (all-ray absolute max 7.248e-11) |
| V11 | C8-image | pass | tight 512² max /g p p//E²=3.146e-12 |
| V12 | C9-unresolved | pass | unresolved=0 fraction=0.000e+00 farther than 1e-6 rad: 0 |
| V10 | C9-image | pass | tight 512² max relative=8.310e-13 small-K /ΔK//(ℓ²E²) ≤ all-ray absolute max 9.557e-11 (all-ray absolute max 9.557e-11) |
| V11 | C9-image | pass | tight 512² max /g p p//E²=2.621e-12 |
| render | loose-vs-tight | pass | C3: off=0 on=0/700 (1%=7.00) class-mask diffs=0; C4: off=0 on=0/1228 (1%=12.28) class-mask diffs=0 |
| render | mid-vs-tight | pass | C3: off=0 on=0/700 (1%=7.00) class-mask diffs=0; C4: off=0 on=0/1228 (1%=12.28) class-mask diffs=0 |
| render | calibrated | pass | cheap render rtol=1e-08 atol=1e-10 (loose rung; tight remains rtol=1e-13 atol=1e-14) |
| timing | 1024-projection | pass | tight 512² mean 9.851 ms/pixel (9.851 ms averaged over all pixels); one 1024² pass of C0–C9 ≈ 28.69 core-hours; both passes at atol=1e-14 ≈ 57.39 core-hours, 14.35 h on 4 cores. C0 9.49 ms/escaped-ray, wall 624.0s C1 9.83 ms/escaped-ray, wall 631.6s C2 9.61 ms/escaped-ray, wall 589.6s C3 9.86 ms/escaped-ray, wall 635.2s C4 9.69 ms/escaped-ray, wall 595.0s C5 9.87 ms/escaped-ray, wall 635.6s C6 10.48 ms/escaped-ray, wall 674.3s C7 12.48 ms/escaped-ray, wall 801.2s C8 9.82 ms/escaped-ray, wall 631.1s C9 10.47 ms/escaped-ray, wall 673.1s |

## Settings

- Validation `rtol=1e-13`, `atol=1e-14` (effective rtol 1e-13; SciPy 1.18.1; floor 2.220446049250313e-14; atol vector length 5). Warnings are not filtered.
- V4 compares `rtol` 1e-11 → 1e-13 at `atol=1e-14`.
- Carter absolute test when `|K|/(ℓ² E²) < 0.0001`: `|ΔK|/(ℓ² E²) ≤ 1e-10`. Otherwise the plan's relative rule `1e-10`. For C0, `ℓ = r_o`.
- Checkerboard: 12 φ tiles, 6 θ tiles, φ_o = 0, 8-bit PNG.

## 1024² final renders

`scripts/render_final.py` rendered C0–C9 at 1024² for the calibrated cheap setting (`rtol=1e-8`, `atol=1e-10`) and for the tight setting (`rtol=1e-13`, `atol=1e-14`). Resolution, tolerance, sampling and the pixel rule were not reduced. A later verification pass reused all ten matching pairs. `renders/1024/comparison.json` records `"complete": true` with 0 failures, and the script exited 0.

The pixel rule is unchanged: zero colour differences away from the shadow edge, and at most 1% of the shadow-edge pixels. Class masks are compared separately. Both frames of every pair also met the unresolved-population check. Wall times below are the measured 4-core times of each pass.

| Config | Off-edge diffs | On-edge diffs / edge count | Class-mask diffs | Unresolved cheap | Unresolved tight | Cheap wall (s) | Tight wall (s) | Pair wall (s) | Result |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|
| C0 | 0 | 0/0 (1%=0) | 0 | 0 | 0 | 1001.6 | 2558.9 | 3560.5 | pass |
| C1 | 0 | 0/1456 (1%=14.56) | 0 | 0 | 0 | 1038.0 | 2602.3 | 3640.4 | pass |
| C2 | 0 | 0/2480 (1%=24.80) | 0 | 0 | 0 | 913.1 | 2405.8 | 3318.9 | pass |
| C3 | 0 | 0/1404 (1%=14.04) | 0 | 0 | 0 | 1028.5 | 2617.6 | 3646.1 | pass |
| C4 | 0 | 0/2460 (1%=24.60) | 0 | 0 | 0 | 907.2 | 2447.4 | 3354.5 | pass |
| C5 | 0 | 0/1404 (1%=14.04) | 0 | 0 | 0 | 1030.0 | 2615.1 | 3645.1 | pass |
| C6 | 0 | 0/1396 (1%=13.96) | 0 | 0 | 0 | 1086.5 | 2748.9 | 3835.4 | pass |
| C7 | 0 | 0/1376 (1%=13.76) | 0 | 0 | 0 | 1219.1 | 3295.9 | 4514.9 | pass |
| C8 | 0 | 0/1444 (1%=14.44) | 0 | 0 | 0 | 1023.8 | 2583.4 | 3607.2 | pass |
| C9 | 0 | 0/1436 (1%=14.36) | 0 | 0 | 0 | 1085.9 | 2776.9 | 3862.8 | pass |

C0 has no shadow edge. Every curved configuration recorded 0 off-edge colour differences, 0 on-edge colour differences, and 0 class-mask differences. Cheap-pass wall time for C0–C9 was 10333.7 s. Tight-pass wall time was 26652.2 s. Both passes together took 36985.9 s (10.27 h) on 4 cores. The frames, sidecars and pair records are under `renders/1024/`.

