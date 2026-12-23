# Simularity

Simularity traces light around black holes with mass, spin, and electric charge. It paints the lensed sky as a labelled checkerboard, records frequency shifts for moving observers, and includes an independent 40-digit reference solver.

![Kerr black hole with spin a = 0.9, seen from r = 10M with a 120° field of view](https://raw.githubusercontent.com/AllHailSeizure/simularity/master/renders/1024/C4_cheap.png)

## Install

```bash
pip install simularity
```

Requires Python 3.11 or later. Prebuilt wheels cover Linux, macOS, and Windows on Python 3.11–3.13. From a checkout, run `pip install -e '.[dev]'`; that build needs a C++20 compiler.

## Render a checkerboard

`m1` renders Schwarzschild and Kerr cameras. Presets C0–C9 live in `m1.configs`. Captured pixels are black.

```python
from PIL import Image
from m1.configs import CONFIGS
from m1.render import render_configuration

schwarzschild = render_configuration(CONFIGS["C1"], 32, 32, rtol=1e-8, atol=1e-10)
Image.fromarray(schwarzschild["rgb"]).save("schwarzschild.png")

kerr = render_configuration(CONFIGS["C3"], 32, 32, rtol=1e-8, atol=1e-10)
Image.fromarray(kerr["rgb"]).save("kerr.png")
```

Full-resolution frames are in [`renders/`](https://github.com/AllHailSeizure/simularity/tree/master/renders).

## Cartesian Kerr–Schild tracing

`m3` traces the same cameras in ingoing Cartesian Kerr–Schild coordinates, including Kerr–Newman charge. `backend="python"` is the NumPy/SciPy integrator. `backend="cpp"` runs the native C++20 engine.

```python
from m2.observer import Event
from m3.camera import CartesianObserver
from m3.render import trace

camera = CartesianObserver.from_bl(Event(1, 0.9, 10, charge=0.4), "static")
direction = camera.pointing(outward=True)

python_ray, python_g = trace(camera, direction, backend="python")
cpp_ray, cpp_g = trace(camera, direction, backend="cpp")
print(python_ray.ray_class, cpp_ray.ray_class, python_g, cpp_g)
```

On a 4-core Linux host, `backend="cpp"` finished a matched 128² C0–C9 batch 33.77× faster in wall-clock time than `backend="python"`.

Moving observers use `zamo`, `static`, `prograde`, `retrograde`, `infall`, or `boost`. An observer on the spin axis uses `m3.axial.axial_observer`.

```python
from m2.observer import Event, Observer
from m2.render import trace as boyer_lindquist_trace
from m3.axial import axial_observer
from m3.configs import C7_AXIAL
from m3.render import render

moving = Observer(Event(1, 0.9, 8), "boost", beta=(0.2, 0.1, -0.3))
ray, g = boyer_lindquist_trace(moving, (1, 0, 0))

axial = axial_observer(C7_AXIAL)
frame = render(axial, 16, C7_AXIAL.fov, backend="cpp")
print(ray.ray_class, g, frame["rgb"].shape)
```

## Reference solver

`reference` computes sky directions with mpmath at 40 decimal digits.

```python
from reference.kerr import sky_axial_pinhole, sky_pinhole

sky = sky_pinhole("1", "0.9", "50", "1.5707963267948966", "0", "0.1", "0.1")
print(sky["class"], sky["theta"], sky["phi"])

axial = sky_axial_pinhole("1", "0.9", "50", "0.1", "0.1")
print(axial["class"], axial["theta"], axial["phi"])
```

## Moving-observer production frames

The frozen 17-view M2 cameras live in `m2.configs`. Publication checkerboards and frequency-shift images are in [`renders/m2/1024/`](https://github.com/AllHailSeizure/simularity/tree/master/renders/m2/1024). Full-precision float64 fields are regenerated locally after `pip install simularity`. An installed wheel writes `renders/`, `reports/` and `logs/` in the current directory; `--output-dir` selects another writable directory. A checkout of this repository still defaults to the repository root:

```bash
python3 -m m2.production --fields-only --size 1024 --pass cheap
python3 -m m2.production --fields-only --size 1024 --pass cheap --output-dir .
```

## Validation

From a checkout: `python -m pytest`, `python -m m1`, `python -m m2.validate`, `python -m m3.validate`, `python -m m3.validate --backend cpp`, and `python -m m3.native_validate`. `python -m m1` also writes the 512² calibration images and can take hours. Reports are in [`reports/`](https://github.com/AllHailSeizure/simularity/tree/master/reports).

## License

[MIT](https://github.com/AllHailSeizure/simularity/blob/master/LICENSE)
