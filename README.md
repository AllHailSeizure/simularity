# Simularity

Simularity traces light around black holes with mass, spin, and electric charge. It renders thin accretion discs, integrates volumetric radiative transfer, and compares those images with public X-ray and millimetre-VLBI data.

![Nearly edge-on thin disc around a high-spin Kerr black hole](https://raw.githubusercontent.com/AllHailSeizure/simularity/master/renders/m5/a0.998_edge_on_rgb.png)

## Install

```bash
pip install simularity
```

Requires Python 3.11 or later. Prebuilt wheels cover CPython 3.11–3.13 on Linux x86_64, macOS, and Windows AMD64. From a checkout, run `pip install -e '.[dev]'`; that build needs a C++20 compiler. XMM-Newton OGIP spectra need `pip install 'simularity[xmm]'`.

## Trace a camera

The Cartesian Kerr–Schild solver traces static, ZAMO, circular, infalling, and boosted observers. `backend="python"` is NumPy/SciPy; `backend="cpp"` is the native C++20 engine.

```python
from simularity.bl.observer.observer import Event
from simularity.ks.camera import CartesianObserver
from simularity.ks.render import trace

camera = CartesianObserver.from_bl(Event(1, 0.9, 10, charge=0.4), "static")
direction = camera.pointing(outward=True)
python_ray, python_g = trace(camera, direction, backend="python")
cpp_ray, cpp_g = trace(camera, direction, backend="cpp")
print(python_ray.ray_class, cpp_ray.ray_class, python_g, cpp_g)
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

## Reference solver

```python
from simularity.reference.kerr import sky_pinhole

sky = sky_pinhole("1", "0.9", "50", "1.5707963267948966", "0", "0.1", "0.1")
print(sky["class"], sky["theta"], sky["phi"])
```

## Validation

From a checkout, run `python -m pytest`. Frames are in [`renders/`](https://github.com/AllHailSeizure/simularity/tree/master/renders); reports are in [`reports/`](https://github.com/AllHailSeizure/simularity/tree/master/reports).

## Acknowledgments

Event Horizon Telescope Collaboration 2017 M87* public data release (`2019-D01-01`, DOI `10.25739/g85n-f134`, Open Data Commons PDDL Public Domain).
ESA / XMM-Newton archival data (HEASARC) for MCG–6-30-15.

## License

[MIT](https://github.com/AllHailSeizure/simularity/blob/master/LICENSE)
