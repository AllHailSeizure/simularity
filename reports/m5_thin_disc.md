# Thin-disc display suite

The disc production suite uses the
`backend="cpp"` equatorial-crossing engine. Every figure below is a
downstream display of those physical arrays: bolometric flux, redshift
`g`, crossing `order`, Fe Kα red-wing / blue-horn maps, and a
physical Planck RGB image whose brightness is visible-light CIE `Y`.

## Hardware and software

- CPU: Intel(R) Xeon(R) Processor
- Logical cores: 4
- Workers: 4
- OS: Linux-6.12.120+-x86_64-with-glibc2.39
- Python: 3.12.3
- Compiler: g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Git revision: `94191964ffde1fa03ee38277b9be6a4d049ea3ea`
- Backend: `cpp`
- Tolerance: `rtol=1e-10`, `atol=1e-12`
- Frame size: 512²
- Physical scale: `10.0 M_sun`, `0.1 Ṁ_Edd`
- Brightness: `visible`

## Display scaling

Dimensionless Page–Thorne temperatures are scaled with the physical
`(10.0 M_sun, 0.1 Ṁ_Edd)` pair.
Observed colour uses `T_obs = g T_emit(r)`, CIE 1931 XYZ and sRGB.
RGB brightness is visible-light CIE `Y` of the shifted Planck
spectrum. The physical temperature peak is near 5.5 million K. A
blackbody at that temperature peaks near 0.53 nm in wavelength
units, in the X-ray band, so the visible RGB frames sit on the
Rayleigh–Jeans tail and read as blue-white. An explicit `T_max`
override remains available for callers that want a chosen peak
temperature. Physical scaling evaluates the geometric profile at
unit accretion, so the reported peak depends only on mass and the
Eddington fraction.

## Spin / inclination matrix

| Config | a | θ_o | hits | g min | g max | line peak (keV) | line flux | chroma span | wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a0_face_on | 0 | 0° | 218808 | 0.7256 | 0.9459 | 5.850 | 6.8201e-04 | 0.032 | 186.573 |
| a0_moderate | 0 | 60° | 157686 | 0.5091 | 1.2700 | 7.820 | 6.1639e-04 | 0.101 | 262.512 |
| a0_edge_on | 0 | 80° | 71062 | 0.4884 | 1.4241 | 8.100 | 2.3132e-04 | 0.047 | 393.099 |
| a0.7_face_on | 0.7 | 0° | 235060 | 0.5380 | 0.9471 | 5.850 | 1.0248e-03 | 0.031 | 181.190 |
| a0.7_moderate | 0.7 | 60° | 168964 | 0.3276 | 1.2563 | 7.920 | 1.2215e-03 | 0.086 | 282.506 |
| a0.7_edge_on | 0.7 | 80° | 77703 | 0.2993 | 1.5028 | 8.730 | 5.1035e-04 | 0.158 | 447.969 |
| a0.998_face_on | 0.998 | 0° | 243688 | 0.0954 | 0.9477 | 5.840 | 1.1671e-03 | 0.053 | 207.238 |
| a0.998_moderate | 0.998 | 60° | 175143 | 0.0434 | 1.2519 | 7.890 | 2.0514e-03 | 0.136 | 270.771 |
| a0.998_edge_on | 0.998 | 80° | 82351 | 0.0340 | 1.4720 | 8.660 | 1.7005e-03 | 0.209 | 513.795 |
| am0.9_face_on | -0.9 | 0° | 188964 | 0.8138 | 0.9441 | 5.840 | 4.1233e-04 | 0.064 | 293.398 |
| am0.9_moderate | -0.9 | 60° | 140708 | 0.6077 | 1.2636 | 7.750 | 3.4656e-04 | 0.107 | 410.247 |
| am0.9_edge_on | -0.9 | 80° | 62537 | 0.5876 | 1.3707 | 8.110 | 1.2602e-04 | 0.072 | 538.051 |

## Validation summary

| Check | Value | Limit | Result |
|---|---:|---:|---|
| png figures valid | 1 | 1 | PASS |
| every configuration hits the disc | 1 | 1 | PASS |
| Fe Kα resolution convergence | 1 | 1 | PASS |
| C++ / Python hit-mask and g parity | 1 | 1 | PASS |
| default RGB uses physical visible-band scaling | 1 | 1 | PASS |
| high-spin red wing extends below Schwarzschild | 1 | 1 | PASS |

## Fe Kα resolution convergence

- Configuration: `a0.7_moderate`
- Result: PASS

| Size | line flux | peak (keV) | flux rel. change | peak abs. change (keV) | wall (s) |
|---:|---:|---:|---:|---:|---:|
| 32² | 1.2041e-03 | 7.800 | — | — | 1.118 |
| 48² | 1.1963e-03 | 7.920 | 6.517e-03 | 0.120 | 2.633 |
| 64² | 1.2251e-03 | 7.600 | 2.406e-02 | 0.320 | 5.620 |

## Timing: `backend="cpp"` versus `backend="python"`

| Config | size | Python wall (s) | C++ wall (s) | wall speedup | Python core-hours | C++ core-hours | core speedup | hit match | max abs Δg |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| a0_moderate | 12² | 20.218 | 0.182 | 110.79× | 0.00493 | 0.00009 | 51.91× | yes | 1.332e-15 |
| a0.998_edge_on | 12² | 32.268 | 0.301 | 107.31× | 0.00802 | 0.00019 | 41.36× | yes | 1.998e-15 |

## Figures

- Line profiles: `renders/m5/line_profiles.png`
- RGB mosaic: `renders/m5/matrix_rgb.png`
- Bolometric flux mosaic: `renders/m5/matrix_flux.png`
- Redshift mosaic: `renders/m5/matrix_g.png`
- Order mosaic: `renders/m5/matrix_order.png`
- Fe Kα mosaic: `renders/m5/matrix_feka.png`

### a0_face_on

![a0_face_on physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/a0_face_on_rgb.png)

![a0_face_on Fe Kα bands](../renders/m5/a0_face_on_feka.png)

### a0_moderate

![a0_moderate physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/a0_moderate_rgb.png)

![a0_moderate Fe Kα bands](../renders/m5/a0_moderate_feka.png)

### a0_edge_on

![a0_edge_on physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/a0_edge_on_rgb.png)

![a0_edge_on Fe Kα bands](../renders/m5/a0_edge_on_feka.png)

### a0.7_face_on

![a0.7_face_on physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/a0.7_face_on_rgb.png)

![a0.7_face_on Fe Kα bands](../renders/m5/a0.7_face_on_feka.png)

### a0.7_moderate

![a0.7_moderate physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/a0.7_moderate_rgb.png)

![a0.7_moderate Fe Kα bands](../renders/m5/a0.7_moderate_feka.png)

### a0.7_edge_on

![a0.7_edge_on physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/a0.7_edge_on_rgb.png)

![a0.7_edge_on Fe Kα bands](../renders/m5/a0.7_edge_on_feka.png)

### a0.998_face_on

![a0.998_face_on physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/a0.998_face_on_rgb.png)

![a0.998_face_on Fe Kα bands](../renders/m5/a0.998_face_on_feka.png)

### a0.998_moderate

![a0.998_moderate physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/a0.998_moderate_rgb.png)

![a0.998_moderate Fe Kα bands](../renders/m5/a0.998_moderate_feka.png)

### a0.998_edge_on

![a0.998_edge_on physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/a0.998_edge_on_rgb.png)

![a0.998_edge_on Fe Kα bands](../renders/m5/a0.998_edge_on_feka.png)

### am0.9_face_on

![am0.9_face_on physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/am0.9_face_on_rgb.png)

![am0.9_face_on Fe Kα bands](../renders/m5/am0.9_face_on_feka.png)

### am0.9_moderate

![am0.9_moderate physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/am0.9_moderate_rgb.png)

![am0.9_moderate Fe Kα bands](../renders/m5/am0.9_moderate_feka.png)

### am0.9_edge_on

![am0.9_edge_on physical RGB, visible CIE Y with Planck chromaticity](../renders/m5/am0.9_edge_on_rgb.png)

![am0.9_edge_on Fe Kα bands](../renders/m5/am0.9_edge_on_feka.png)

## Totals

- Matrix wall time: 3987.349 s
- Matrix core-hours: 2.45011
- Suite wall time: 4537.372 s
- Suite core-hours: 2.58103
- Validation: PASS

Reproducible commands:

    python3 -m simularity.disc.production
    python3 -m pytest tests/test_m5_display.py tests/test_m5_production.py

