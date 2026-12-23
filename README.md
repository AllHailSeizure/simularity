# Simularity

Simularity traces light rays around black holes with mass, spin and electric charge. It renders the lensed sky as a labelled checkerboard, computes frequency-shift maps for moving observers, and includes an independent high-precision reference solver for checking results.

![Kerr black hole with spin a = 0.9, seen from r = 10M with a 120° field of view (configuration C4)](https://raw.githubusercontent.com/AllHailSeizure/simularity/master/renders/1024/C4_cheap.png)

## Install

Requires Python 3.11 or later.

```bash
pip install simularity
```

For development from a checkout, install with `pip install -e '.[dev]'`. The editable install builds the C++20 extension `m3._native` with CMake, so a C++20 compiler is required. The NumPy/SciPy packages `m1`, `m2`, `m3` and `reference` remain independently runnable.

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

## Add electric charge

Set `charge` on an `m2.observer.Event` or an `m1.configs.Configuration`. The default is zero. In geometrized units, `M`, `a` (angular momentum per unit mass) and `charge` all have units of length. With `M=1`, a charge of `0.4` means a charge-to-mass ratio of 0.4.

| | Zero charge | Nonzero charge |
|---|---|---|
| No spin | Schwarzschild | Reissner–Nordström |
| Nonzero spin | Kerr | Kerr–Newman |

The black-hole bound is `a² + charge² ≤ M²`. The observer must be outside the outer horizon, at `r > M + sqrt(M² - a² - charge²)`. A static observer must also be outside the ergosphere.

The renderer accepts exact equality in either the binary inputs or their shortest decimal representations. This lets you use `M=1, a=0.6, charge=0.8` for an extremal hole. Nearby values can produce very different paths for light that passes close to the horizon.

For example, compare a nonrotating and a rotating hole at the same charge, radius and viewing angle.

```python
from math import radians
from m2.observer import Event, Observer
from m2.render import export

for name, spin in [("reissner-nordstrom", 0.0), ("kerr-newman", 0.9)]:
    event = Event(M=1, a=spin, r=10, charge=0.4)
    export(name, Observer(event, "static"), 32, radians(100))
```

For the parallel static renderer, create a charged camera without changing the C0–C9 presets.

```python
from math import pi, radians
from m1.configs import Configuration
from m1.render import render_configuration

camera = Configuration("KN", "kerr-newman", M=1, a=0.9, r_o=10,
                       theta_o=pi/2, fov=radians(100), charge=0.4)
image = render_configuration(camera, 32, 32, rtol=1e-8, atol=1e-10)
```

Charge changes the geometry traversed by light and neutral observers. Reversing its sign leaves their trajectories unchanged. The exported event records the signed charge. The ray's `Q` is the Carter constant. The simulation keeps the hole's charge fixed and does not model electromagnetic forces on charged particles.

## Cartesian Kerr–Schild frames

`m3` describes the same exterior camera in ingoing Cartesian Kerr–Schild coordinates `(T, x, y, z)`. The metric signature is `(-, +, +, +)` and the units are geometric (`G = c = 1`). The spin axis is `+z`. The Kerr radius `r` solves `(x² + y²)/(r² + a²) + z²/r² = 1` and is distinct from the Cartesian distance `sqrt(x² + y² + z²)`. Boyer–Lindquist and Cartesian azimuths differ by the asymptotic twist `Δφ(r) = ∫_r^∞ (a/Δ) dr`, which equals `a/(r₊ - r₋) ln((r - r₋)/(r - r₊))` off extremality and `a/(r - M)` on the extremal boundary.

```python
from m2.observer import Event
from m3.camera import CartesianObserver

camera = CartesianObserver.from_bl(Event(1, 0.9, 10, charge=0.4), "zamo")
launch = camera.launch([-1, 0, 0])  # future photon, unit observed energy
```

The Boyer–Lindquist renderer is unchanged. An observer exactly on the spin axis uses the `θ_o → 0⁺` limit of the `φ_o = 0` Boyer–Lindquist tetrad. At infinity, and for zero spin, that basis has image `+x` along `+ŷ` and image `+y` along `-x̂`. The south pole uses the `θ_o → π⁻` limit. An optional `roll` rotates that basis around the optical axis. On the axis, `static` and `ZAMO` are the same observer, and `prograde` or `retrograde` circular orbits are rejected.

`C7_axial` is the exact axial view that C7 (`θ_o = 5°`) approximates: `a_* = +0.9`, `r_o = 50`, `θ_o = 0`, field of view `60°`, static observer. Every axial ray has `L = 0`, so the shadow is a circle. Its angular radius comes from the double root `R = R' = 0` at that angular momentum.

```python
from m3.axial import axial_observer, inclination_sequence
from m3.configs import C7_AXIAL
from m3.critical import axial_shadow_angle
from m3.render import render

camera = axial_observer(C7_AXIAL)
curve = axial_shadow_angle(C7_AXIAL.M, C7_AXIAL.a, C7_AXIAL.r_o)
image = render(camera, 32, C7_AXIAL.fov)  # full-resolution sizes use the same call
print(curve.alpha_deg, inclination_sequence())
```

Close to the hole, part of the shadow boundary can lie behind the camera. The analytic forward outline in `m1.critical` raises `ValueError` in that case. You can still render the visible pixels, use `capture_mask_potential` for their capture mask, or use `m2.critical.shell` with a ZAMO for the boundary across the whole sky.

## Cartesian Kerr–Schild tracing

`m3` traces the same physical camera in ingoing Cartesian Kerr–Schild coordinates. The chart is selectable alongside the Boyer–Lindquist integrator. Camera launches keep the future-directed momentum from `m3.camera`; backward tracing reverses the Hamiltonian field. Capture is classified from `(E, L, Q)` before integration, and escaped rays are continued to infinity with the M1 tail after the chart twist `Δφ(r)`.

The Cartesian tracer has two backends. `backend="python"` is the NumPy/SciPy reference. `backend="cpp"` runs the C++20 engine, including batched multi-threaded traces. Both backends stay independently runnable.

```python
from m2.observer import Event
from m3.camera import CartesianObserver
from m3.render import trace

camera = CartesianObserver.from_bl(Event(1, 0.9, 10, charge=0.4), "static")
ray, g = trace(camera, camera.pointing(outward=True), chart="kerr-schild", backend="cpp")
```

## Reference solver

`reference` computes sky directions with mpmath at 40 decimal digits, independently of the renderer. For charged holes pass a decimal string such as `charge="0.4"` to `sky_pinhole`.

```python
from reference.kerr import sky_pinhole

sky = sky_pinhole("1", "0.9", "50", "1.5707963267948966", "0", "0.1", "0.1")
print(sky["class"], sky["theta"], sky["phi"])
```

An observer on the spin axis uses `sky_axial_pinhole`, which launches in the pinned axial tetrad instead of the singular Boyer–Lindquist frame.

```python
from reference.kerr import sky_axial_pinhole

sky = sky_axial_pinhole("1", "0.9", "50", "0.1", "0.1")
print(sky["class"], sky["theta"], sky["phi"])
```

## Validation

From a checkout of the repository:

```bash
python -m pytest          # unit tests
python -m m1              # reference and renderer checks, writes reports/validation_report.md
python -m m2.validate     # moving-observer checks, writes reports/m2.md
python -m m3.validate     # Boyer–Lindquist / Kerr–Schild comparison, writes reports/m3.md
python -m m3.validate --backend cpp  # same comparison on the native C++20 tracer
python -m m3.benchmark    # short matched M3 timing, writes reports/m3_timing.md
python -m m3.native_benchmark  # C++ vs Python head-to-head, writes reports/m4_native_benchmark.md
python -m m3.native_validate  # native R1–R5, V1–V13, #18 and #34
```

Each command prints pass or fail per check and exits with status 1 on failure. `python -m m1` also renders the 512² calibration images, which can take hours. `python -m m3.validate --fast` runs the CI-sized cross-chart sample. `python -m m3.benchmark --fast` runs the CI-sized timing smoke path. `python -m m3.native_benchmark --fast` runs the CI-sized C++ versus Python timing smoke path. `--backend python` and `--backend cpp` select the Cartesian integrator. Results are in [`reports/`](https://github.com/AllHailSeizure/simularity/tree/master/reports). Prebuilt wheels for Linux, macOS and Windows are produced by the `Wheels` workflow.

## License

[MIT](https://github.com/AllHailSeizure/simularity/blob/master/LICENSE)
