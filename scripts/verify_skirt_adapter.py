"""Manual independent SKIRT validation; never called by application or offline CI.

Run this script from a separate environment containing installed Simularity
and an independently built pinned SKIRT with Core 8 resources. Output stays
outside git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.integrate import quad
from PIL import Image

from simularity.experiments import skirt
from simularity.experiments.skirt_products import import_cube
from simularity.viewer.display import projection_rgb8


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def compare_sed(cube):
    flux, total = cube.aperture_flux_density, cube.total_flux_density
    active = total > 0
    if np.any(flux[~active] != 0):
        raise AssertionError("nonzero flux in exactly empty SED bin")
    return float(np.max(np.abs(flux[active] / total[active] - 1))), float(
        np.min(flux[active] / total[active])
    )


def blackbody_bin_average(edges, t=5000, luminosity=1e10, distance_mpc=10):
    # Independent Planck ratio, no SKIRT function or sampling implementation.
    # Nominal upstream convention Lsun=3.839e26 W, parsec definition consistent
    # with pinned source units; exact SI h/c/k are used for the comparison.
    h, c, k = 6.62607015e-34, 299792458.0, 1.380649e-23
    pc_m = 3.085677581491367e16
    dl = distance_mpc * 1e6 * pc_m
    l_ref = luminosity * 3.839e26

    def log_ratio(w):
        return 5 * np.log(.55 / w) + np.log(np.expm1(h * c / (.55e-6 * k * t))) - np.log(np.expm1(h * c / (w * 1e-6 * k * t)))

    return np.array([
        quad(lambda w: np.exp(log_ratio(w)), a, b, epsabs=1e-12)[0] / (b - a) * l_ref / (4 * np.pi * dl**2)
        for a, b in zip(edges[:-1], edges[1:])
    ])


def run_case(exe, root, label, parameters):
    bundle = root / label
    native = skirt.export_experiment(parameters, bundle)
    cmd = [str(exe), "-t", "2", native.name]
    start = time.monotonic()
    process = subprocess.run(cmd, cwd=bundle, text=True, capture_output=True)
    (bundle / "stdout.txt").write_text(process.stdout, encoding="utf-8")
    (bundle / "stderr.txt").write_text(process.stderr, encoding="utf-8")
    elapsed = time.monotonic() - start
    process.check_returncode()
    if skirt.SKIRT_REVISION[:7] not in process.stdout:
        raise RuntimeError("native executable version not identified in log")
    cube = import_cube(bundle / skirt.FITS_NAME, sed=bundle / skirt.SED_NAME,
                       experiment=bundle / skirt.META_NAME)
    pair_error, min_fraction = compare_sed(cube)
    edges = cube.wavelength_edges_micron
    width = np.diff(edges)
    flux = cube.total_flux_density
    energy_flux = float(np.dot(flux, width))
    report = {
        "command": cmd, "cwd": str(bundle), "wall_s": elapsed,
        "native_input": digest(native), "manifest": digest(bundle / skirt.META_NAME),
        "fits": cube.fits_sha256, "sed": cube.sed_sha256,
        "stdout": digest(bundle / "stdout.txt"), "stderr": digest(bundle / "stderr.txt"),
        "native_parameter_file": digest(bundle / "galaxy_parameters.xml"),
        "parameters": parameters, "wavelength_micron": cube.wavelength_micron.tolist(),
        "edges_micron": edges.tolist(), "total_sed": flux.tolist(),
        "aperture_flux": cube.aperture_flux_density.tolist(), "aperture_min_fraction": min_fraction,
        "cube_sed_max_relative_difference": pair_error,
        "band_flux_W_m2": energy_flux,
    }
    Image.fromarray(projection_rgb8(cube.project(3), bounds=(0, float(cube.surface_brightness.max())))).save(bundle / "plane-03-preview.png")
    (bundle / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(label, f"band={energy_flux:.10g}", f"aperture fraction min={min_fraction:.9g}", f"{elapsed:.1f}s", flush=True)
    return cube, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skirt", required=True, type=Path)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--resource-zip", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arg = parser.parse_args()
    exe = arg.skirt.resolve(strict=True)
    revision = subprocess.check_output(["git", "-C", str(arg.source), "rev-parse", "HEAD"], text=True).strip()
    if revision != skirt.SKIRT_REVISION:
        raise ValueError(f"wrong independent SKIRT source revision {revision}")
    if digest(arg.resource_zip) != skirt.CORE_SHA256:
        raise ValueError("expected separately downloaded Core version 8 archive")
    root = arg.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    base = dict(skirt.defaults(), packets=100_000, radial_cells=40, vertical_cells=40,
                pixels_x=64, pixels_y=48, wavelength_count=12, dust_tau=0)
    cases = {
        "clear_coarse": base,
        "clear_fine": dict(base, packets=400_000, radial_cells=80, vertical_cells=80),
        "dust_coarse": dict(base, dust_tau=.5),
        "dust_fine": dict(base, packets=400_000, radial_cells=80, vertical_cells=80, dust_tau=.5),
        "dust_packets_only": dict(base, packets=400_000, dust_tau=.5),
        "dust_mesh_only": dict(base, radial_cells=80, vertical_cells=80, dust_tau=.5),
        "dust_seed_repeat": dict(base, packets=400_000, radial_cells=80, vertical_cells=80, dust_tau=.5, seed=24018),
        "dust_cropped": dict(base, packets=400_000, radial_cells=80, vertical_cells=80, dust_tau=.5, fov_x=5000.0, fov_y=5000.0),
    }
    outputs = {name: run_case(exe, root, name, p) for name, p in cases.items()}
    fine, f = outputs["clear_fine"]
    clear_coarse, cc = outputs["clear_coarse"]
    width = np.diff(fine.wavelength_edges_micron)
    analytic = blackbody_bin_average(fine.wavelength_edges_micron)
    total = fine.total_flux_density
    useful = analytic * width >= .01 * np.dot(analytic, width)
    analytic_band_error = abs(np.dot(total, width) / np.dot(analytic, width) - 1)
    analytic_bin_error = float(np.max(np.abs(total[useful] / analytic[useful] - 1)))
    d, df = outputs["dust_fine"]
    coarse_dust, dc = outputs["dust_coarse"]
    packet_control, _ = outputs["dust_packets_only"]
    mesh_control, _ = outputs["dust_mesh_only"]
    repeat_dust, dr = outputs["dust_seed_repeat"]
    crop, cr = outputs["dust_cropped"]

    def errors(reference, test):
        a, b = reference.total_flux_density, test.total_flux_density
        use = a * width >= .01 * np.dot(a, width)
        return abs(np.dot(b, width) / np.dot(a, width) - 1), float(np.max(np.abs(b[use] / a[use] - 1)))

    coarse_err, coarse_bin = errors(d, coarse_dust)
    seed_err, seed_bin = errors(d, repeat_dust)
    mesh_err, mesh_bin = errors(d, packet_control)
    packet_err, packet_bin = errors(d, mesh_control)
    clear_err, clear_bin = errors(fine, clear_coarse)
    crop_err, crop_bin = errors(d, crop)
    crop_use = crop.total_flux_density * width >= .01 * np.dot(crop.total_flux_density, width)
    checks = {
        "clear_analytic_band": float(analytic_band_error) <= .02,
        "clear_analytic_bins": analytic_bin_error <= .10,
        "clear_refinement_band": clear_err <= .05,
        "clear_refinement_bin": clear_bin <= .15,
        "wide_cube_matches_sed": all(r["cube_sed_max_relative_difference"] <= 5e-6 for name, (_, r) in outputs.items() if name != "dust_cropped"),
        "dust_extinguishes_band": df["band_flux_W_m2"] < f["band_flux_W_m2"],
        "dust_refinement_band": coarse_err <= .05,
        "dust_refinement_bin": coarse_bin <= .15,
        "dust_mesh_refinement_band": mesh_err <= .05,
        "dust_mesh_refinement_bin": mesh_bin <= .15,
        "dust_packet_refinement_band": packet_err <= .05,
        "dust_packet_refinement_bin": packet_bin <= .15,
        "dust_seed_band": seed_err <= .05,
        "dust_seed_bin": seed_bin <= .15,
        "crop_eligible_fraction": bool(np.any(
            crop.aperture_flux_density[crop_use] / crop.total_flux_density[crop_use] < .8)),
        "crop_sed_invariance_band": crop_err <= .05,
        "crop_sed_invariance_bin": crop_bin <= .15,
    }
    checks = {name: bool(passed) for name, passed in checks.items()}
    metrics = {
        "engine_source": revision, "executable_sha256": digest(exe),
        "core_resource_sha256": digest(arg.resource_zip),
        "application_location": __import__("simularity").__file__,
        "analytic_total_sed": analytic.tolist(), "analytic_band_error": float(analytic_band_error),
        "analytic_bin_error": analytic_bin_error, "dust_coarse_errors": [float(coarse_err), coarse_bin],
        "dust_mesh_refinement_errors": [float(mesh_err), mesh_bin],
        "dust_packet_refinement_errors": [float(packet_err), packet_bin],
        "dust_seed_errors": [float(seed_err), seed_bin],
        "clear_refinement_errors": [float(clear_err), clear_bin],
        "crop_sed_errors": [float(crop_err), crop_bin],
        "checks": checks, "cases": {name: r for name, (_, r) in outputs.items()},
    }
    (root / "report.json").write_text(json.dumps(metrics, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "cases"}, indent=2))
    if not all(checks.values()):
        raise SystemExit("One or more independent SKIRT gates did not pass; report preserved.")


if __name__ == "__main__":
    main()
