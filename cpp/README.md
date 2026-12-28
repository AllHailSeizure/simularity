# GRITE native engine boundary (pre-release)

GRITE is the General Relativistic Imaging and Transfer Engine. This directory is currently embedded in Simularity; the native build is independently configurable and installable as the first step toward extraction. No Python interpreter, pybind11, NumPy, SciPy, HDF5 or network connection is required by the C++ library. It uses C++20 and the platform thread library. The compiled thermal coefficient table is part of the C++ translation units, not a runtime download. The five frozen integer chunks live alongside the C++ implementation; the Python reference wheel receives copies at build/install, while a source checkout reads the same canonical native files. Their numerical checksum is unchanged.

## Configure, test, install, consume

From the repository root (use a C++20 compiler and CMake 3.20 or newer):

```sh
cmake -S cpp -B build/grite -DCMAKE_BUILD_TYPE=Release
cmake --build build/grite --config Release --parallel
ctest --test-dir build/grite -C Release --output-on-failure
cmake --install build/grite --config Release --prefix /absolute/path/to/grite-install
cmake -S cpp/tests/installed_consumer -B build/grite-client -DCMAKE_PREFIX_PATH=/absolute/path/to/grite-install -DCMAKE_BUILD_TYPE=Release
cmake --build build/grite-client --config Release
ctest --test-dir build/grite-client -C Release --output-on-failure
```

For Windows replace the example install prefix with an absolute Windows path. A downstream project needs only:

```cmake
find_package(GRITE 0.1.0 EXACT CONFIG REQUIRED)
target_link_libraries(my_application PRIVATE GRITE::core)
```

Use the same compatible compiler, runtime, architecture and build configuration as the installed static archive. This is a pre-release source/API boundary, not an ABI stability promise. The compiled implementation and its existing public headers retain the `simularity` C++ namespace and include paths for compatibility; `<grite/version.hpp>` provides `grite::version`. The exported target carries C++20, thread linkage and strict floating-point options needed by inline templates. Do not override those with fast-math.

In the Simularity parent build, `SIMULARITY_BUILD_TESTS` still controls the same ten native test executables. The optional Python bridge links `GRITE::core`; C++ headers and archive are not installed into Simularity wheels.

## Native API inventory and contracts

| Concern | Headers and entry points | Boundary and assumptions |
| --- | --- | --- |
| Spacetime and coordinate transforms | `geometry.hpp`, `charts.hpp`, `constants.hpp`, `linalg.hpp` | Ingoing Cartesian Kerr–Schild, Kerr–Newman family (including Schwarzschild and flat limits); metric, inverse, derivatives, BL coordinate transformations and invariants. Geometric units G=c=1. BL chart transforms are not a promise of an independently native BL ray integrator. |
| Observers and trajectories | `camera.hpp`: `CartesianObserver::from_bl/from_ks`, `launch`, `pointing`; `worldline.hpp` | Covariant/contravariant quantities, tetrads and model-specific observer constraints; angle inputs radians; user-supplied proper acceleration callback. |
| Null geodesics | `trace.hpp`, `batch.hpp`, `hamiltonian.hpp`, `dop853.hpp`, `classify.hpp`, `polar.hpp`, `tail.hpp` | `trace_observer`, `trace_launch`, batch functions and explicit tolerances; output classification, frequency ratio, optional sky and diagnostic fields. For infinity-to-observer frequency shift, escaped-ray `frequency=1/E` under the unit local launch convention. Preserve unresolved/failure diagnostics. |
| Thin disks | `disc.hpp`, `disc_trace.hpp` | `ThinDisc`, `trace_disc_observer`, `trace_disc_hit`, `trace_disc_batch`; hit coordinates in geometric units and angles in radians, frequency ratios and status/order; not a dynamical accretion solver. |
| Unpolarized radiative transfer | `transfer.hpp`, `transfer_units.hpp`, `fluid.hpp`, model headers `gold2020.hpp`, `riaf.hpp`, `jet.hpp`, `synchrotron.hpp`, `thermal_table.hpp` | Caller-provided `TransferMedium` supplies comoving fluid state, emissivity and absorption coefficients in cgs and frequency in Hz. `integrate_ray`/`integrate_camera_batch` return invariant/intensity values, optical depth and stop status. Supply physical gravitational-radius scale explicitly; native code applies existing domain guards and thermal coefficient routing. No full-Stokes or GRMHD-evolution claim. |
| Snapshot-plasma sampling | `grmhd.hpp` | `GrmhdCoordinateMap`, `GrmhdGrid`, `GrmhdPlasma`, `GrmhdMedium`; supported MKS/FMKS coordinate metadata, primitive grid and physical unit normalization. `bind_view` is nonowning; caller must keep memory valid for the grid lifetime, or use `bind_owned`. HDF5 file decoding is not implemented here. |
| Numerical sky helpers | `sky.hpp` | Existing C++ spectral/solid-angle and pixel projection functions are kept intact for compatibility now. Source catalogs, astronomical coordinate metadata and display/instrument workflows are application-owned. Evaluate which helpers remain in the engine at extraction rather than changing algorithms here. |

The standalone consumer in `tests/installed_consumer/` deliberately includes only installed headers and links only the exported target. It independently checks an outward/inward Schwarzschild ray and the exact constant-coefficient slab solution.

## Python/reference migration boundary

Existing Python physics implementations and the mpmath reference suite remain temporarily in Simularity while active runtime callers are migrated. The extraction milestone moves the independent reference and engine-specific tests to optional GRITE validation tooling, **not** to the library build/runtime, and keeps Simularity's source ingestion, visualization and instrument comparisons in its own package.

The current baseline has actual Python runtime paths; do not simply delete them:

- `ks/backend.py` and `ks/render.py` expose a Python default, and the explicit BL chart route still dispatches to Python even when native is requested. Catalogue and migrate or document retired solver-specific options without silently changing a chart or physical algorithm.
- `sky/backend.py` and `transfer/backend.py` select Python if the native module is unavailable; `transfer/backend.py` also has GRMHD auto-selection. Once the native engine is bundled, missing/invalid native support must be explicit rather than silently invoking a removed implementation.
- `ks/__init__.py`, camera/geodesic/model types, and application callers share geometry/chart/data classes. Distinguish thin binding/orchestration from duplicated numerical implementations before moving them.
- `reference/`, `ks/native_validate.py`, `ks/validate.py` and `bl/geodesic/suite.py` contain engine verification. Preserve their independent calculations and fixture provenance under GRITE; the existing wheel smoke explicitly tests both engines until that intentional migration is complete.

Do not change numerical algorithms, zero-charge/unsupported model checks, integration tolerances, reference fixtures or error behavior in this packaging step.
