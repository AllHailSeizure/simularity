# Simularity

Simularity traces light rays around Schwarzschild and Kerr black holes. It renders the lensed sky as a labelled checkerboard, computes frequency-shift maps for moving observers, and includes an independent high-precision reference solver for checking results.

![Kerr black hole with spin a = 0.9, seen from r = 10M with a 120° field of view (configuration C4)](https://raw.githubusercontent.com/AllHailSeizure/simularity/master/renders/1024/C4_cheap.png)

## Install

Requires Python 3.11 or later.

```bash
pip install simularity
```

For development from a checkout, install with `pip install -e '.[dev]'`.

## Render a black hole

The renderer lives in `m1`. Ten preset cameras, C0–C9, are defined in `m1.configs`: a flat-space control, Schwarzschild, and Kerr at several spins, radii and inclinations.

```python
from PIL import Image
from m1.configs import CONFIGS
from m1.render import render_configuration

image = render_configuration(CONFIGS["C3"], 256, 256, rtol=1e-8, atol=1e-10)
Image.fromarray(image["rgb"]).save("C3.png")
```

Captured pixels are black and unresolved pixels are red. The full-resolution 1024² renders for every configuration are in [`renders/1024`](https://github.com/AllHailSeizure/simularity/tree/master/renders/1024).

## Moving observers

`m2` places the camera on a moving observer and records the frequency shift of each escaped ray. Observer models are `zamo`, `static`, `prograde`, `retrograde`, `infall` and `boost`; only `boost` takes a velocity.

```python
from math import radians
from m2.observer import Event, Observer
from m2.render import export, trace

camera = Observer(Event(1, 0.9, 8), "boost", beta=(0.2, 0.1, -0.3))
ray, g = trace(camera, (1, 0, 0))  # one ray, looking radially outward
export("moving", camera, 64, radians(90))
```

`export` writes a checkerboard image, diagnostic heatmaps, and `fields.npz` with the sky direction, `g`, `g4` and temperature ratio for each pixel.

## Reference solver

`reference` computes sky directions with mpmath at 40 decimal digits, independently of the renderer.

```python
from reference.kerr import sky_pinhole

sky = sky_pinhole("1", "0.9", "50", "1.5707963267948966", "0", "0.1", "0.1")
print(sky["class"], sky["theta"], sky["phi"])
```

## Validation

From a checkout of the repository:

```bash
python -m pytest          # unit tests
python -m m1              # reference and renderer checks, writes reports/validation_report.md
python -m m2.validate     # moving-observer checks, writes reports/m2.md
```

Each command prints pass or fail per check and exits with status 1 on failure. `python -m m1` also renders the 512² calibration images, which can take hours. Results are in [`reports/`](https://github.com/AllHailSeizure/simularity/tree/master/reports).

## License

[MIT](https://github.com/AllHailSeizure/simularity/blob/master/LICENSE)
