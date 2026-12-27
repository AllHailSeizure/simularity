"""Matched SANE GRMHD versus analytic RIAF comparison on pinned EHT data.

Use a fresh output directory under gitignored data/. Both maps are traced
at the same resolution, angular FOV, geometry, inclination, frequency and
solver settings. The RIAF retains the published analytic model parameters
but is re-rendered on the snapshot benchmark camera; it is not the older
512-square production frame. The frozen GRMHD mass unit is never retuned.
A separate compact-flux scale is used for the *observable* comparison,
not for the unscaled brightness temperature or scalar ipole benchmark.
No scientific pass/convergence claim follows from a single run.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from simularity.instruments.eht import provenance as eht_provenance
from simularity.instruments.eht.beam import (
    NOMINAL_BEAM_FWHM_UAS, convolve_circular_gaussian, uas_to_radians,
)
from simularity.instruments.eht.diagnostics import write_comparison_bundle
from simularity.instruments.eht.display import false_color_temperature, save_png
from simularity.instruments.eht.production import (
    COMPACT_FLUX_JY, PLASMA_KWARGS, load_observed, model_visibilities,
)
from simularity.instruments.eht.visibility import sky_coords_from_calibrated
from simularity.ks.benchmark import hardware_record
from simularity.transfer.camera import calibrate_transfer_image, render_riaf_230ghz
from simularity.transfer.grmhd import provenance
from simularity.transfer.grmhd.benchmark import (
    render_grmhd_230ghz, sample_dump_mks_benchmark,
)
from simularity.transfer.grmhd.hdf5 import read_dump
from simularity.transfer.integrator import DEFAULT_ATOL, DEFAULT_RTOL, DEFAULT_TAU_CUT


def _snapshot(path: Path) -> dict:
    if not provenance.verify_sample(path):
        raise ValueError("snapshot does not match pinned SANE archive bytes")
    dump = read_dump(path)
    spec = sample_dump_mks_benchmark()
    grid = (dump.n1, dump.n2, dump.n3)
    if (grid != provenance.GRID or dump.coords.system != "mks"
            or dump.time is None
            or not math.isclose(dump.time, provenance.TIME_GM_C3,
                                rel_tol=0, abs_tol=1e-7)
            or not any(math.isclose(dump.coords.a, spin, rel_tol=0, abs_tol=1e-7)
                       for spin in (spec.spin, spec.dump_spin))):
        raise ValueError("snapshot header does not match benchmark")
    return {**provenance.metadata(), "sha256": provenance.sha256_file(path),
            "header_spin": dump.coords.a, "header_time": dump.time,
            "header_grid": list(grid), "header_metric": dump.coords.system}


def _validate_map(image, *, size, spec):
    grid = sky_coords_from_calibrated(image)
    if (grid.flux_jy.shape != (size, size)
            or not math.isclose(grid.fov_rad, uas_to_radians(spec.fov_uas),
                                rel_tol=1e-12, abs_tol=0)
            or not math.isclose(image.image.nu_obs_hz, spec.freq_hz,
                                rel_tol=1e-12, abs_tol=0)
            or not math.isclose(image.image.camera_radius, spec.rcam_m,
                                rel_tol=1e-12, abs_tol=0)):
        raise ValueError("rendered map does not match the prescribed camera")
    tb = np.asarray(image.brightness_temperature_rj)
    tau = np.asarray(image.image.optical_depth)
    for array in (grid.flux_jy, tb, tau, np.asarray(image.image.intensity_nu)):
        if (array.shape != (size, size) or not np.all(np.isfinite(array))
                or np.any(array < 0)):
            raise ValueError("rendered map has invalid fields")
    if not math.isfinite(grid.total_flux_jy) or grid.total_flux_jy <= 0:
        raise ValueError("rendered map must have finite positive total flux")
    return grid


def _model(directory, image, grid, records):
    raw = grid.total_flux_jy
    scale = COMPACT_FLUX_JY / raw
    scaled, vis = model_visibilities(image, records, scale)
    diagnostics = write_comparison_bundle(directory, records, vis)
    tb = image.brightness_temperature_rj
    beam = convolve_circular_gaussian(
        tb * scale, fwhm_rad=uas_to_radians(NOMINAL_BEAM_FWHM_UAS),
        pixel_rad=grid.pixel_rad,
    )
    save_png(directory / "raw_brightness_temperature.png", false_color_temperature(tb))
    save_png(directory / "compact_flux_beam_preview.png", false_color_temperature(beam))
    np.savez_compressed(
        directory / "fields.npz", intensity_nu=image.image.intensity_nu,
        optical_depth=image.image.optical_depth, raw_jy_per_pixel=grid.flux_jy,
        compact_jy_per_pixel=scaled.flux_jy, raw_brightness_temperature_rj=tb,
        compact_beam_temperature_rj=beam, x_rad=grid.x_rad, y_rad=grid.y_rad,
        visibility_jy=vis,
    )
    return {
        "raw_flux_jy": raw, "compact_flux_scale": scale,
        "compact_flux_jy": scaled.total_flux_jy,
        "raw_peak_brightness_temperature_k": float(np.max(tb)),
        "compact_beam_peak_temperature_k": float(np.max(beam)),
        "diagnostics": diagnostics,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, required=True)
    parser.add_argument("--eht-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--backend", choices=("native", "python"), required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--tau-cut", type=float, default=DEFAULT_TAU_CUT)
    args = parser.parse_args(argv)
    if args.size < 1 or args.workers < 1:
        parser.error("size and workers must be positive")
    if any(not math.isfinite(v) or v <= 0 for v in
           (args.rtol, args.atol, args.tau_cut)):
        parser.error("solver tolerances and tau-cut must be finite and positive")
    if args.output_dir.exists():
        parser.error("output directory must not already exist")
    snapshot = _snapshot(args.dump)
    table = load_observed(args.eht_dir)
    spec = sample_dump_mks_benchmark()
    kwargs = {
        "size": args.size, "workers": args.workers,
        "rtol": args.rtol, "atol": args.atol, "tau_cut": args.tau_cut,
    }
    report = {
        "status": "measured_not_validated",
        "snapshot": snapshot, "eht": eht_provenance.metadata(),
        "eht_band": eht_provenance.PRIMARY_BAND,
        "eht_frequency_ghz": table.frequency_ghz,
        "model_frequency_hz": spec.freq_hz,
        "benchmark": spec.as_dict(), "render": kwargs,
        "backend": args.backend, "beam_fwhm_uas": NOMINAL_BEAM_FWHM_UAS,
        "riaf_plasma": dict(PLASMA_KWARGS),
        "hardware": hardware_record(args.workers, "fresh matched renders"),
        "interpretation": (
            "Fixed inward camera +x West/+y North, no position-angle fit. "
            "Both 230 GHz models use the observed low-band u/v (wavelengths). "
            "Beam preview is not used in Fourier sampling; each model is "
            "independently normalized to the same compact flux only for "
            "observables. Unweighted residuals are descriptive, not a fit; "
            "one frozen snapshot does not represent a time-dependent flow. "
            "Repeat with explicit finer size and tighter tolerances for convergence."
        ),
    }
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    grmhd = render_grmhd_230ghz(
        args.dump, benchmark=spec, backend=args.backend, **kwargs,
    )
    calibrated = calibrate_transfer_image(
        grmhd, r_g_cm=spec.r_g_cm, distance_cm=spec.distance_cm,
        geometric_mass=1.0, mass_msun=spec.mass_msun,
    )
    report["grmhd_wall_s"] = time.perf_counter() - started
    grid_grmhd = _validate_map(calibrated, size=args.size, spec=spec)
    started = time.perf_counter()
    riaf = render_riaf_230ghz(
        camera_radius=spec.rcam_m, fov_m=spec.fov_m(),
        spin=snapshot["header_spin"], inclination_deg=spec.thetacam_deg,
        mass_msun=spec.mass_msun, distance_cm=spec.distance_cm,
        nu_obs_hz=spec.freq_hz, plasma_kwargs=dict(PLASMA_KWARGS),
        backend=("cpp" if args.backend == "native" else "python"), **kwargs,
    )
    report["riaf_wall_s"] = time.perf_counter() - started
    grid_riaf = _validate_map(riaf, size=args.size, spec=spec)
    if (not np.array_equal(grid_grmhd.x_rad, grid_riaf.x_rad)
            or not np.array_equal(grid_grmhd.y_rad, grid_riaf.y_rad)):
        raise ValueError("model sky grids differ")
    if provenance.sha256_file(args.dump) != snapshot["sha256"]:
        raise ValueError("snapshot bytes changed during the run")
    report["pixel_uas"] = spec.fov_uas / args.size
    report["grmhd"] = _model(out / "grmhd", calibrated, grid_grmhd, table.records)
    report["riaf"] = _model(out / "riaf", riaf, grid_riaf, table.records)
    (out / "comparison.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    print(f"Wrote {out / 'comparison.json'} (single run, not a validation pass)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
