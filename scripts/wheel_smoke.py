"""Verify both Cartesian backends from an installed simularity wheel.

Run this from outside the source tree after ``pip install`` of a wheel:

    python /path/to/scripts/wheel_smoke.py
"""

from __future__ import annotations

import json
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
    import simularity.ks._native as native
    import simularity.reference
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
    native_path = _assert_installed(native, "simularity.ks._native")
    if native_path.suffix not in {".so", ".pyd", ".dylib"}:
        raise SystemExit(f"simularity.ks._native has unexpected suffix: {native_path}")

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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
