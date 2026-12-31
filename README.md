# Simularity

Simularity is a virtual observatory for relativistic astrophysics. It renders thin accretion discs, analytic and snapshot-based volumetric emission, and physical sky scenes, then compares synthetic measurements with public X-ray and millimetre-VLBI data. Its bundled C++20 engine, **GRITE** (General Relativistic Imaging and Transfer Engine), traces photons and integrates radiative transfer independently of Simularity.

![Nearly edge-on thin disc around a high-spin Kerr black hole](https://raw.githubusercontent.com/AllHailSeizure/simularity/master/renders/m5/a0.998_edge_on_rgb.png)

## Install

```bash
pip install simularity
```

Requires Python 3.11 or later. The native GRITE solver is bundled into the wheel; no separate GRITE installation is needed. Source builds verify and compile the exact pinned snapshot in `vendor/grite/PIN.json`, without fetching source at build time. Prebuilt wheels cover CPython 3.11–3.13 on Linux x86_64, macOS, and Windows AMD64. From a checkout, run `pip install -e '.[dev]'`; that build needs a C++20 compiler. XMM-Newton OGIP spectra need `pip install 'simularity[xmm]'`.

## Portable SKIRT experiments (current development checkout)

Simularity can also design a bounded optical/near-IR dusty-galaxy experiment for the independent SKIRT9 engine. From the current source checkout, install `pip install -e '.[skirt,ui]'`, launch `simularity view`, and select **SKIRT experiment designer** to export native `galaxy.ski` and its manifest. On a separately installed SKIRT system, run `skirt -t 2 galaxy.ski`, then import the FITS surface-brightness cube and optional total SED into Simularity. Wavelength planes can be browsed and exported as PNGs. SKIRT and its resource pack are not bundled; there is no engine launcher. The current bounded adapter models primary extinction and scattering, not thermal dust re-emission or observation-level validation. See the [SKIRT experiment guide and quantitative controls](https://github.com/AllHailSeizure/simularity/wiki/M17-SKIRT-dusty-galaxy-experiment-adapter). A compatible manifest is not proof of external execution.

## Trace a camera

The bundled GRITE C++20 Cartesian Kerr–Schild solver traces static, ZAMO, circular, infalling, and boosted observers. Simularity uses `backend="cpp"`; independent Python reference verification lives in GRITE.

```python
from simularity.bl.observer.observer import Event
from simularity.ks.camera import CartesianObserver
from simularity.ks.render import trace

camera = CartesianObserver.from_bl(Event(1, 0.9, 10, charge=0.4), "static")
direction = camera.pointing(outward=True)
ray, g = trace(camera, direction)
print(ray.ray_class, g)
```

`simularity run --size 32` writes `config.json` and `fields.npz` in the current directory. Add `--disc` for a thin equatorial disc, and `--output-dir` for another writable folder.

```bash
simularity run --size 32 --spin 0.998 --theta 80 --r 40 --fov 50 --disc
```

## Thin-disc images

```python
import math
from PIL import Image
from simularity.bl.observer.observer import Event
from simularity.disc import ThinDisc, blackbody_rgb, trace_disc_image
from simularity.ks.camera import CartesianObserver

disc = ThinDisc(1.0, 0.998, 20.0)
camera = CartesianObserver.from_bl(Event(1.0, 0.998, 40.0, math.radians(80.0)), "static")
hit_map = trace_disc_image(camera, disc, 32, 32, math.radians(50.0), backend="cpp")
Image.fromarray(blackbody_rgb(hit_map, disc).rgb).save("disc.png")
```

## Volumetric transfer

`simularity.transfer` integrates unpolarized Stokes *I* through analytic Gold media and a 230 GHz RIAF. `render_riaf_230ghz` requires an explicit image size.

```python
from simularity.transfer import render_gold_test, render_riaf_230ghz

gold = render_gold_test(1, size=8, workers=1, backend="cpp")
riaf = render_riaf_230ghz(size=8, workers=1, backend="cpp")
print(gold.flux_jy, riaf.image.flux_jy, riaf.jy_per_pixel.shape)
```

## X-ray and VLBI comparisons

`simularity.xmm` converts disc hit maps to physical flux and forward-folds XMM-Newton EPIC-pn spectra. `simularity.instruments.eht` samples Fourier visibilities, closure phases, and a nominal restoring beam.

```python
import numpy as np
from simularity.instruments.eht import sample_visibility_glambda, sky_coords_from_calibrated
from simularity.transfer import render_riaf_230ghz
from simularity.xmm.units import PhysicalBridge

bridge = PhysicalBridge(mass_msun=3.0e6, distance_l_mpc=33.39, redshift=0.00775)
riaf = render_riaf_230ghz(size=8, workers=1, backend="cpp")
vis = sample_visibility_glambda(sky_coords_from_calibrated(riaf), np.array([0.0, 2.0]), np.array([0.0, 0.0]))
print(bridge.r_g_cm, vis)
```

## Engine and observatory separation

GRITE is independently buildable as a standalone C++ library and command-line application. Simularity distributes a pinned source snapshot and compiled Python bridge; it does not import the standalone project's independent Python reference solver at runtime. GRITE owns its native unit tests, known-answer physics checks, and optional Python reference/benchmark suite under `validation/python`. These are development tools, not runtime dependencies on either project.

Simularity owns observational inputs, instrument response, physical units, archives and sequences, visualization, and comparisons to measured data. Individual application outputs record their compiled GRITE version, revision and binary fingerprint. Older reference-produced archives remain readable; a GRITE retrace of one is explicitly unverified rather than being presented as the same calculation.

The old `backend="python"` simulation option and in-application reference verification commands have moved to GRITE's development verification workflow. Explicit native requests never silently fall back to a reference implementation.

## Validation

From a checkout, run `python -m pytest` for Simularity's offline observatory and integration controls. Verify the immutable engine source with `python scripts/vendor_grite.py --verify`; GRITE owns the engine-specific numerical verification. Required Simularity CI reruns the pinned native CTest and standalone consumer tests across three platforms, checks the installed application adapter against the independently checked out GRITE reference, and runs GRITE's full canonical parity suite against the exact installed native binary. No reference solver is shipped in the wheel. An installed-wheel smoke test checks native provenance, basic camera/transfer execution, and X-ray/VLBI instrument interfaces. Historical frames are in [`renders/`](https://github.com/AllHailSeizure/simularity/tree/master/renders); historical reports are in [`reports/`](https://github.com/AllHailSeizure/simularity/tree/master/reports).

## Acknowledgments

Event Horizon Telescope Collaboration 2017 M87* public data release (`2019-D01-01`, DOI `10.25739/g85n-f134`, Open Data Commons PDDL Public Domain).
ESA / XMM-Newton archival data (HEASARC) for MCG–6-30-15.

## License

[MIT](https://github.com/AllHailSeizure/simularity/blob/master/LICENSE)
