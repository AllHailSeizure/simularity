# M5 thin-disc display suite

Validated production disc matrix for issue #54. Transport is the M5.3
`backend="cpp"` equatorial-crossing engine. Every figure below is a
downstream display of those physical arrays: bolometric flux, redshift
`g`, crossing `order`, Fe Kα red-wing / blue-horn maps, and a
fiducial-temperature Planck RGB image whose brightness is bolometric
intensity with Planck chromaticity.

## Hardware and software

- CPU: Intel(R) Xeon(R) Processor
- Logical cores: 4
- Workers: 4
- OS: Linux-6.12.120+-x86_64-with-glibc2.39
- Python: 3.12.3
- Compiler: g++ (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0
- Git revision: `69684dd9caa1f703f7f0d4df45acb0291ad78d38`
- Backend: `cpp`
- Tolerance: `rtol=1e-10`, `atol=1e-12`
- Fiducial `T_max`: 6500.0 K
- Physical comparison: `10.0 M_sun`, `0.1 Ṁ_Edd`

## Display scaling

Dimensionless Page–Thorne temperatures are scaled so the disc peak
equals the fiducial `T_max = 6500.0` K. Observed colour uses
`T_obs = g T_emit(r)`, CIE 1931 XYZ and sRGB. Fiducial RGB brightness
is bolometric intensity with Planck chromaticity, not visible-light
CIE `Y`. The same maps with a physical `(10.0 M_sun, 0.1 Ṁ_Edd)`
temperature peak near 5.5 million K. A blackbody at that temperature
peaks near 0.53 nm in wavelength units, in the X-ray band, and the
physical RGB frames clip toward blue-white; those frames are stored
beside the fiducial RGB images. Physical scaling evaluates the
geometric profile at unit accretion, so the reported peak depends
only on mass and the Eddington fraction.

## Spin / inclination matrix

| Config | a | θ_o | hits | g min | g max | line peak (keV) | line flux | chroma span | wall (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| a0_face_on | 0 | 0° | 3436 | 0.7304 | 0.9458 | 5.850 | 6.8670e-04 | 0.859 | 1.482 |
| a0_moderate | 0 | 60° | 2458 | 0.5126 | 1.2693 | 7.900 | 6.1826e-04 | 0.958 | 2.080 |
| a0_edge_on | 0 | 80° | 1102 | 0.4882 | 1.4242 | 8.550 | 2.2521e-04 | 0.962 | 3.201 |
| a0.7_face_on | 0.7 | 0° | 3680 | 0.5430 | 0.9470 | 5.850 | 1.0260e-03 | 0.922 | 1.409 |
| a0.7_moderate | 0.7 | 60° | 2634 | 0.3460 | 1.2544 | 7.600 | 1.2251e-03 | 0.829 | 2.404 |
| a0.7_edge_on | 0.7 | 80° | 1214 | 0.3073 | 1.4574 | 8.680 | 5.2382e-04 | 0.894 | 3.718 |
| a0.998_face_on | 0.998 | 0° | 3808 | 0.1850 | 0.9475 | 5.850 | 1.1623e-03 | 0.492 | 1.801 |
| a0.998_moderate | 0.998 | 60° | 2739 | 0.0432 | 1.2508 | 7.810 | 2.0386e-03 | 0.985 | 2.398 |
| a0.998_edge_on | 0.998 | 80° | 1289 | 0.0430 | 1.4539 | 8.380 | 1.6399e-03 | 1.045 | 3.306 |
| am0.9_face_on | -0.9 | 0° | 2952 | 0.8147 | 0.9440 | 5.840 | 4.1199e-04 | 0.891 | 1.742 |
| am0.9_moderate | -0.9 | 60° | 2194 | 0.6152 | 1.2616 | 7.750 | 3.4488e-04 | 0.955 | 2.738 |
| am0.9_edge_on | -0.9 | 80° | 974 | 0.6022 | 1.3550 | 8.230 | 1.2662e-04 | 0.857 | 3.365 |

## Validation summary

| Check | Value | Limit | Result |
|---|---:|---:|---|
| png figures valid | 1 | 1 | PASS |
| every configuration hits the disc | 1 | 1 | PASS |
| Fe Kα resolution convergence | 1 | 1 | PASS |
| C++ / Python hit-mask and g parity | 1 | 1 | PASS |
| fiducial chroma span exceeds physical clip | 1 | 1 | PASS |
| high-spin red wing extends below Schwarzschild | 1 | 1 | PASS |

## Fe Kα resolution convergence

- Configuration: `a0.7_moderate`
- Result: PASS

| Size | line flux | peak (keV) | flux rel. change | peak abs. change (keV) | wall (s) |
|---:|---:|---:|---:|---:|---:|
| 32² | 1.2041e-03 | 7.800 | — | — | 0.434 |
| 48² | 1.1963e-03 | 7.920 | 6.517e-03 | 0.120 | 0.989 |
| 64² | 1.2251e-03 | 7.600 | 2.406e-02 | 0.320 | 1.837 |

## Timing: `backend="cpp"` versus `backend="python"`

| Config | size | Python wall (s) | C++ wall (s) | wall speedup | Python core-hours | C++ core-hours | core speedup | hit match | max abs Δg |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| a0_moderate | 12² | 12.682 | 0.060 | 211.81× | 0.00352 | 0.00006 | 55.09× | yes | 1.332e-15 |
| a0.998_edge_on | 12² | 21.175 | 0.117 | 181.03× | 0.00588 | 0.00013 | 46.19× | yes | 1.998e-15 |

## Figures

- Line profiles: `renders/m5/line_profiles.png`
- RGB mosaic: `renders/m5/matrix_rgb.png`
- Bolometric flux mosaic: `renders/m5/matrix_flux.png`
- Redshift mosaic: `renders/m5/matrix_g.png`
- Order mosaic: `renders/m5/matrix_order.png`
- Fe Kα mosaic: `renders/m5/matrix_feka.png`

### a0_face_on

![a0_face_on fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/a0_face_on_rgb.png)

![a0_face_on Fe Kα bands](../renders/m5/a0_face_on_feka.png)

### a0_moderate

![a0_moderate fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/a0_moderate_rgb.png)

![a0_moderate Fe Kα bands](../renders/m5/a0_moderate_feka.png)

### a0_edge_on

![a0_edge_on fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/a0_edge_on_rgb.png)

![a0_edge_on Fe Kα bands](../renders/m5/a0_edge_on_feka.png)

### a0.7_face_on

![a0.7_face_on fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/a0.7_face_on_rgb.png)

![a0.7_face_on Fe Kα bands](../renders/m5/a0.7_face_on_feka.png)

### a0.7_moderate

![a0.7_moderate fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/a0.7_moderate_rgb.png)

![a0.7_moderate Fe Kα bands](../renders/m5/a0.7_moderate_feka.png)

### a0.7_edge_on

![a0.7_edge_on fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/a0.7_edge_on_rgb.png)

![a0.7_edge_on Fe Kα bands](../renders/m5/a0.7_edge_on_feka.png)

### a0.998_face_on

![a0.998_face_on fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/a0.998_face_on_rgb.png)

![a0.998_face_on Fe Kα bands](../renders/m5/a0.998_face_on_feka.png)

### a0.998_moderate

![a0.998_moderate fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/a0.998_moderate_rgb.png)

![a0.998_moderate Fe Kα bands](../renders/m5/a0.998_moderate_feka.png)

### a0.998_edge_on

![a0.998_edge_on fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/a0.998_edge_on_rgb.png)

![a0.998_edge_on Fe Kα bands](../renders/m5/a0.998_edge_on_feka.png)

### am0.9_face_on

![am0.9_face_on fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/am0.9_face_on_rgb.png)

![am0.9_face_on Fe Kα bands](../renders/m5/am0.9_face_on_feka.png)

### am0.9_moderate

![am0.9_moderate fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/am0.9_moderate_rgb.png)

![am0.9_moderate Fe Kα bands](../renders/m5/am0.9_moderate_feka.png)

### am0.9_edge_on

![am0.9_edge_on fiducial RGB, bolometric intensity with Planck chromaticity](../renders/m5/am0.9_edge_on_rgb.png)

![am0.9_edge_on Fe Kα bands](../renders/m5/am0.9_edge_on_feka.png)

## Totals

- Matrix wall time: 29.643 s
- Matrix core-hours: 0.03247
- Suite wall time: 73.872 s
- Suite core-hours: 0.04757
- Validation: PASS

Reproducible commands:

    python3 -m m5.production
    python3 -m pytest tests/test_m5_display.py tests/test_m5_production.py

