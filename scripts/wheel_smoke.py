"""Verify both Cartesian backends from an installed simularity wheel.

Run this from outside the source tree after ``pip install`` of a wheel:

    python /path/to/scripts/wheel_smoke.py
"""

from __future__ import annotations

import hashlib
import json
import struct
import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import files
from pathlib import Path


def _isolate_from_source_tree() -> None:
    """Drop cwd and checkout paths so imports come from the installed wheel."""
    cleaned: list[str] = []
    for entry in sys.path:
        if not entry:
            continue
        path = Path(entry).resolve()
        if (path / "CMakeLists.txt").is_file() and (path / "src" / "simularity").is_dir():
            continue
        if path.name == "scripts" and (path.parent / "CMakeLists.txt").is_file():
            continue
        cleaned.append(entry)
    sys.path[:] = cleaned
    cwd = Path.cwd().resolve()
    if (cwd / "CMakeLists.txt").is_file() and (cwd / "src" / "simularity").is_dir():
        os.chdir(tempfile.mkdtemp(prefix="simularity-wheel-"))


def _assert_installed(module, label: str) -> Path:
    path = Path(module.__file__).resolve()
    parts = set(path.parts)
    if "site-packages" not in parts and "dist-packages" not in parts:
        raise SystemExit(f"{label} was imported from {path}, not from an installed wheel")
    return path


def main() -> int:
    _isolate_from_source_tree()

    import numpy as np

    import simularity.bl.geodesic
    import simularity.bl.observer
    import simularity.disc
    import simularity.instruments.eht
    import simularity.ks._native as native
    import simularity.reference
    import simularity.transfer
    import simularity.xmm
    from simularity.bl.observer.observer import Event
    from simularity.ks.camera import CartesianObserver
    from simularity.ks.render import render, trace

    for entry in files("simularity") or ():
        top = entry.parts[0]
        if top not in {"simularity", ".."} and not (
            top.startswith("simularity-") and top.endswith(".dist-info")
        ):
            raise SystemExit(f"unexpected installed distribution path: {entry}")
    _assert_installed(simularity, "simularity")
    _assert_installed(simularity.transfer, "simularity.transfer")
    _assert_installed(simularity.instruments.eht, "simularity.instruments.eht")
    _assert_installed(simularity.xmm, "simularity.xmm")

    # Wheel must carry the Python validation resource, not rely on checkout
    # paths or a machine-specific source directory.
    from simularity.transfer import _thermal_table_data as table_data
    from importlib.resources import files as resource_files
    if any(not resource_files("simularity.transfer").joinpath(name).is_file()
           for name in table_data._FILES):
        raise SystemExit("wheel is missing frozen thermal coefficient data")
    digest = hashlib.sha256(struct.pack("<" + "i" * len(table_data.LOG_VALUES),
                                       *table_data.LOG_VALUES)).hexdigest()
    if digest != table_data.CHECKSUM:
        raise SystemExit("wheel thermal coefficient checksum mismatch")

    native_path = _assert_installed(native, "simularity.ks._native")
    if native_path.suffix not in {".so", ".pyd", ".dylib"}:
        raise SystemExit(f"simularity.ks._native has unexpected suffix: {native_path}")

    from simularity.ks.backend import native_engine_provenance
    engine = native_engine_provenance()
    expected_pin = Path(__file__).resolve().parents[1] / "vendor" / "grite" / "PIN.json"
    if expected_pin.is_file():
        expected = json.loads(expected_pin.read_text(encoding="utf-8"))["commit"]
        if engine["revision"] != expected:
            raise SystemExit(f"wheel engine revision {engine['revision']} differs from {expected}")
    print(f"Bundled GRITE {engine['version']} ({engine['revision']})")

    camera = CartesianObserver.from_bl(Event(1.0, 0.9, 10.0), "static")
    direction = camera.pointing(outward=True)
    python_ray, python_g = trace(camera, direction, backend="python", rtol=1e-10, atol=1e-12)
    cpp_ray, cpp_g = trace(camera, direction, backend="cpp", rtol=1e-10, atol=1e-12)
    if python_ray.ray_class != "escaped" or cpp_ray.ray_class != "escaped":
        raise SystemExit(
            f"expected escaped rays, got python={python_ray.ray_class} cpp={cpp_ray.ray_class}"
        )
    if python_ray.theta is None or cpp_ray.theta is None:
        raise SystemExit("escaped rays must report sky angles")
    if abs(python_ray.theta - cpp_ray.theta) > 1e-8 or abs(python_ray.phi - cpp_ray.phi) > 1e-8:
        raise SystemExit("native and Python sky angles disagree on the smoke ray")
    if not np.isfinite([python_g, cpp_g]).all():
        raise SystemExit("escaped rays must report a finite frequency ratio")

    python_frame = render(camera, 4, np.deg2rad(60.0), backend="python", rtol=1e-8, atol=1e-10)
    cpp_frame = render(
        camera, 4, np.deg2rad(60.0), backend="cpp", workers=1, rtol=1e-8, atol=1e-10
    )
    if python_frame["ray_class"].shape != (4, 4) or cpp_frame["ray_class"].shape != (4, 4):
        raise SystemExit("tiny renders must return 4² class masks")
    if np.any(python_frame["ray_class"] == "unresolved") or np.any(cpp_frame["ray_class"] == "unresolved"):
        raise SystemExit("tiny C++/Python smoke renders must not leave unresolved rays")
    if not np.array_equal(python_frame["ray_class"], cpp_frame["ray_class"]):
        raise SystemExit("tiny C++ and Python class masks disagree")

    from simularity.transfer.camera import render_gold_test, render_riaf_230ghz

    gold_python = render_gold_test(1, size=2, workers=1, backend="python")
    gold_cpp = render_gold_test(1, size=2, workers=1, backend="cpp")
    if gold_python.intensity_nu.shape != (2, 2) or gold_cpp.intensity_nu.shape != (2, 2):
        raise SystemExit("volumetric smoke renders must return 2² images")
    if not np.all(np.isfinite(gold_cpp.intensity_nu)) or gold_cpp.intensity_nu.max() <= 0.0:
        raise SystemExit("native Gold smoke render must produce a finite positive image")
    gold_scale = max(float(np.max(np.abs(gold_python.intensity_nu))), 1.0e-30)
    if float(np.max(np.abs(gold_cpp.intensity_nu - gold_python.intensity_nu))) / gold_scale > 5.0e-3:
        raise SystemExit("native and Python Gold smoke images disagree")

    riaf_cpp = render_riaf_230ghz(
        size=2,
        camera_radius=1000.0,
        fov_m=18.0,
        spin=0.94,
        inclination_deg=60.0,
        workers=1,
        backend="cpp",
        plasma_kwargs={"n_e0": 3.0e5, "theta_e0": 25.0, "b0": 40.0},
    )
    if riaf_cpp.image.intensity_nu.shape != (2, 2) or not np.all(np.isfinite(riaf_cpp.image.intensity_nu)):
        raise SystemExit("native 230 GHz RIAF smoke render must return a finite 2² image")

    from simularity.instruments.eht import (
        NOMINAL_BEAM_FWHM_UAS,
        convolve_circular_gaussian,
        sample_visibility_glambda,
        sky_coords_from_calibrated,
        uas_to_radians,
    )
    from simularity.xmm import PhysicalBridge

    eht_grid = sky_coords_from_calibrated(riaf_cpp)
    eht_vis = sample_visibility_glambda(eht_grid, np.array([0.0, 2.0]), np.array([0.0, 0.0]))
    if eht_vis.shape != (2,) or not np.all(np.isfinite(eht_vis)):
        raise SystemExit("EHT visibility smoke sampling must return finite complex visibilities")
    eht_beam = convolve_circular_gaussian(
        eht_grid.flux_jy,
        fwhm_rad=uas_to_radians(NOMINAL_BEAM_FWHM_UAS),
        pixel_rad=eht_grid.pixel_rad,
    )
    if eht_beam.shape != (2, 2) or not np.all(np.isfinite(eht_beam)):
        raise SystemExit("EHT beam convolution smoke check must return a finite 2² image")

    bridge = PhysicalBridge(mass_msun=1.0e6, distance_l_mpc=37.0, redshift=0.00775)
    if not np.isfinite(bridge.r_g_cm) or bridge.r_g_cm <= 0.0:
        raise SystemExit("XMM PhysicalBridge smoke check must produce a positive gravitational radius")

    command = shutil.which("simularity", path=str(Path(sys.executable).parent))
    if command is None:
        raise SystemExit("installed simularity console script was not found")
    with tempfile.TemporaryDirectory(prefix="simularity-cli-") as output:
        subprocess.run([command, "--help"], cwd=output, check=True)
        subprocess.run([command, "run", "--size", "2"], cwd=output, check=True)
        config = json.loads((Path(output) / "config.json").read_text(encoding="utf-8"))
        if config["schema_version"] != 1 or config["backend"] != "cpp":
            raise SystemExit("CLI smoke run did not record the expected configuration")
        with np.load(Path(output) / "fields.npz", allow_pickle=False) as fields:
            if fields["ray_class"].shape != (2, 2) or (fields["ray_class"] == "unresolved").any():
                raise SystemExit("CLI smoke run did not produce a resolved 2² class mask")

    print("wheel smoke: backend=python and backend=cpp both ran from", native_path)
    print("wheel smoke: volumetric transfer, EHT instrument, and XMM bridge paths ran")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
