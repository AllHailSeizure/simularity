"""Manual real-snapshot parity experiment; never executed in regular CI."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from simularity.ks.backend import native_engine_provenance
from simularity.transfer.grmhd import provenance
from simularity.transfer.grmhd.ipole_compare import verify_snapshot
from simularity.transfer.grmhd.benchmark import render_grmhd_230ghz


def compare_fields(reference, candidate):
    result = {}
    for field in ("intensity_nu", "optical_depth", "solid_angle"):
        a = np.asarray(reference[field], dtype=float)
        b = np.asarray(candidate[field], dtype=float)
        if a.shape != b.shape or not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
            raise ValueError(f"nonmatching or nonfinite {field}")
        diff = np.abs(a-b)
        scale = float(np.max(np.abs(a)))
        result[field] = {
            "exact_equal": bool(np.array_equal(a, b)),
            "max_absolute": float(diff.max()),
            "max_error_over_reference_peak": float(diff.max()/scale) if scale else None,
            "relative_l1": float(diff.sum()/np.abs(a).sum()) if scale else None,
        }
    return result


def run(dump, output, revision):
    from grite_reference.transfer.grmhd.benchmark import render_grmhd_230ghz as reference_render

    snapshot = verify_snapshot(dump)
    engine = native_engine_provenance()
    if engine["revision"] != revision:
        raise ValueError("native engine and independent reference revision must match")
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "snapshot": snapshot, "engine": engine, "reference_revision": revision,
        "size": 16, "rtol": 1e-8, "atol": 1e-10, "tau_cut": 25.,
        "scope": "same 16-square physical rays; no flux normalization; not global convergence",
        "runs": {},
    }

    def checkpoint():
        (output/"parity.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

    fields = {}
    for label, renderer, backend, workers in (
        ("native_one", render_grmhd_230ghz, "native", 1),
        ("native_four", render_grmhd_230ghz, "native", 4),
        ("python_reference", reference_render, "python", 1),
    ):
        t0 = time.perf_counter()
        try:
            image = renderer(dump, size=16, backend=backend, workers=workers,
                             rtol=1e-8, atol=1e-10, tau_cut=25.)
            elapsed = time.perf_counter()-t0
            arrays = {f: np.asarray(getattr(image, f)) for f in
                      ("intensity_nu", "optical_depth", "solid_angle")}
            if any(a.shape != (16, 16) or not np.all(np.isfinite(a)) or np.any(a < 0)
                   for a in arrays.values()):
                raise ValueError("invalid physical field")
            fields[label] = arrays
            archive = output/(label+".npz")
            np.savez_compressed(archive, **arrays)
            report["runs"][label] = {
                "valid": True, "backend": backend, "workers": workers,
                "wall_s": elapsed, "flux_jy": float(image.flux_jy),
                "field_sha256": provenance.sha256_file(archive),
            }
        except Exception as exc:
            report["runs"][label] = {
                "valid": False, "backend": backend, "workers": workers,
                "wall_s": time.perf_counter()-t0, "error": f"{type(exc).__name__}: {exc}",
            }
            checkpoint()
            raise
        checkpoint()
    if provenance.sha256_file(dump) != snapshot["sha256"]:
        raise ValueError("snapshot changed during parity experiment")
    report["native_worker_determinism"] = compare_fields(fields["native_one"], fields["native_four"])
    report["reference_comparison"] = compare_fields(fields["python_reference"], fields["native_one"])
    report["wall_speedup_single_worker"] = (
        report["runs"]["python_reference"]["wall_s"]/report["runs"]["native_one"]["wall_s"])
    checkpoint()
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-revision", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.dump, args.output_dir, args.reference_revision), indent=2))
