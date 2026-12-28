"""Cross-check a separately installed GRITE CLI and an installed Simularity wheel.

Run in a clean environment outside both source trees, with the exact reviewed
GRITE commit built with GRITE_SOURCE_REVISION and bundled into the app wheel.
This checks the engine boundary, not a replacement for GRITE's physics suite.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
from pathlib import Path


def assert_identity(payload, engine, expected_revision):
    if (payload.get("engine") != "GRITE"
            or payload.get("engine_version") != engine["version"]
            or payload.get("engine_revision") != expected_revision
            or engine["revision"] != expected_revision):
        raise ValueError("standalone CLI, installed engine and reviewed pin must match")


def compare_array(expected, actual, *, label, rtol=1e-10):
    import numpy as np
    expected, actual = np.asarray(expected, dtype=float), np.asarray(actual, dtype=float)
    if expected.shape != actual.shape or not (np.isfinite(expected).all() and np.isfinite(actual).all()):
        raise ValueError(f"{label}: shape or finite-value mismatch")
    if not np.allclose(expected, actual, rtol=rtol, atol=0):
        raise ValueError(f"{label}: standalone/app GRITE mismatch")
    delta = np.abs(expected - actual)
    nonzero = expected != 0
    relative = float(np.max(delta[nonzero] / np.abs(expected[nonzero]))) if nonzero.any() else 0.0
    return {"max_abs": float(np.max(delta)), "max_relative_nonzero": relative}


def cli(executable, *args):
    return json.loads(subprocess.check_output([str(executable), *args], text=True, timeout=120))


def verify(executable, expected_revision):
    import numpy as np
    import simularity
    import simularity.ks._native as native
    from simularity.bl.observer.observer import Event
    from simularity.ks.backend import native_engine_provenance
    from simularity.ks.camera import CartesianObserver
    from simularity.ks.render import trace
    from simularity.transfer import render_gold_test

    for module in (simularity, native):
        if not ({"site-packages", "dist-packages"} & set(Path(module.__file__).resolve().parts)):
            raise ValueError("verification requires an installed application wheel, not an editable checkout")
    if importlib.util.find_spec("simularity.reference") is not None:
        raise ValueError("application wheel unexpectedly contains independent reference verification")

    engine = native_engine_provenance()
    camera = CartesianObserver.from_bl(Event(1., 0., 10.), "static")
    cases = []
    for outward in (True, False):
        pointing = "outward" if outward else "inward"
        payload = cli(executable, "trace", "--r", "10", "--pointing", pointing)
        assert_identity(payload, engine, expected_revision)
        result, g = trace(camera, camera.pointing(outward=outward))
        expected_class = "escaped" if outward else "captured"
        if payload.get("ray_class") != expected_class or result.ray_class != expected_class:
            raise ValueError(f"Schwarzschild {pointing} class mismatch")
        if result.failure or not payload.get("resolved"):
            raise ValueError(f"Schwarzschild {pointing} unresolved")
        row = {"pointing": pointing, "class": expected_class}
        if outward:
            # Independent static observer analytic check, not a reference
            # result inferred from the same engine.
            known = 1.0 / math.sqrt(0.8)
            if not math.isclose(g, known, rel_tol=1e-12) or not math.isclose(payload["frequency_ratio"], known, rel_tol=1e-12):
                raise ValueError("Schwarzschild frequency known-answer mismatch")
            row["frequency_ratio"] = compare_array([payload["frequency_ratio"]], [g], label="frequency")
            row["angles"] = compare_array([payload["sky_theta_rad"], payload["sky_phi_rad"]],
                                          [result.theta, result.phi], label="sky angles")
        cases.append(row)
    gold = []
    for index in (1, 4):
        payload = cli(executable, "gold", "--test", str(index), "--size", "2", "--workers", "1")
        assert_identity(payload, engine, expected_revision)
        if payload["shape"] != [2, 2] or any(x in {"affine_limit", "solver_failure"} for x in payload["stop"]):
            raise ValueError("standalone Gold frame unresolved or wrong size")
        app = render_gold_test(index, size=2, workers=1)
        standalone_intensity = np.asarray(payload["intensity_nu"]).reshape(2, 2)
        standalone_tau = np.asarray(payload["optical_depth"]).reshape(2, 2)
        if not np.all(standalone_intensity > 0) or np.any(standalone_tau < 0):
            raise ValueError("Gold frame has invalid raw values")
        gold.append({"test": index, "size": 2,
                     "intensity": compare_array(standalone_intensity, app.intensity_nu, label="Gold intensity"),
                     "optical_depth": compare_array(standalone_tau, app.optical_depth, label="Gold optical depth"),
                     "app_flux_jy": float(app.flux_jy)})
    return {"status": "passed", "engine": engine,
            "standalone_binary_sha256": hashlib.sha256(executable.read_bytes()).hexdigest(),
            "app_binary_sha256": hashlib.sha256(Path(native.__file__).read_bytes()).hexdigest(),
            "trace": cases, "gold": gold,
            "scope": "isolated installed CLI/wheel, same reviewed pin, raw interface equivalence"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grite", type=Path, required=True, help="absolute path to installed native executable")
    parser.add_argument("--revision", required=True, help="full reviewed GRITE commit SHA")
    parser.add_argument("--output", type=Path, required=True, help="local report JSON")
    args = parser.parse_args()
    if not args.grite.is_absolute() or not args.grite.is_file():
        parser.error("standalone GRITE executable must be an existing absolute file path")
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision):
        parser.error("revision must be a full lowercase Git SHA")
    report = verify(args.grite, args.revision)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
