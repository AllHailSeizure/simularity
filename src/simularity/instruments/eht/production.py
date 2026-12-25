"""Production 230 GHz M87* render, EHT comparison and report.

Runs the native C++ transfer engine at 512 × 512, samples Fourier
visibilities on the pinned April 11 2017 baselines, and writes the
230 GHz comparison report together with PNG figures under
``renders/``. Fetch the calibrated CSV files first with
``scripts/fetch_eht_m87.py``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

from simularity.instruments.eht.beam import (
    NOMINAL_BEAM_FWHM_UAS,
    convolve_circular_gaussian,
    uas_to_radians,
)
from simularity.instruments.eht.closure import (
    baseline_lookup,
    scan_closure_phases,
    triangle_closure_phases,
)
from simularity.instruments.eht.data import read_visibility_csv
from simularity.instruments.eht.display import (
    closure_phase_figure,
    false_color_temperature,
    save_png,
    visibility_amplitude_figure,
)
from simularity.instruments.eht import provenance
from simularity.instruments.eht.visibility import (
    sample_visibility,
    sky_coords_from_calibrated,
    visibility_amplitudes,
)
from simularity.ks.benchmark import hardware_record, speedup_factor
from simularity.transfer.camera import render_gold_test, render_riaf_230ghz
from simularity.transfer.gold2020 import GOLD_EXACT_FLUX_JY, GOLD_PRODUCTION_SIZE
from simularity.transfer.units import M87_INCLINATION_DEG

PRODUCTION_SIZE = 512
COMPACT_FLUX_JY = 0.50
DATA_DIR = Path("data") / "eht_m87"
RENDER_DIR = Path("renders")
REPORT_MD = Path("reports") / "m7_eht_230ghz.md"
REPORT_JSON = Path("reports") / "m7_eht_230ghz.json"
PARITY_SIZE = 16
SPEEDUP_SIZE = 16
PLASMA_KWARGS = {
    "n_e0": 3.0e5,
    "theta_e0": 25.0,
    "b0": 40.0,
    "scale_height": 0.45,
    "kappa_k": 0.85,
    "kappa_ff": 0.25,
    "b_geometry": "toroidal",
}


def _cpu_seconds() -> float:
    """CPU time of this process and reaped children, including Windows."""
    try:
        import resource
    except ImportError:
        return float(time.process_time())
    usage = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return float(usage.ru_utime + usage.ru_stime + children.ru_utime + children.ru_stime)


def _time_call(function, **kwargs):
    cpu0 = _cpu_seconds()
    wall0 = time.perf_counter()
    result = function(**kwargs)
    wall = time.perf_counter() - wall0
    cpu = _cpu_seconds() - cpu0
    return result, {"wall_seconds": wall, "core_seconds": cpu, "core_hours": cpu / 3600.0}


def load_observed(data_dir: Path = DATA_DIR, band: str = provenance.PRIMARY_BAND):
    path = Path(data_dir) / provenance.product_filename(band)
    if not path.exists():
        raise FileNotFoundError(
            f"missing {path}; run scripts/fetch_eht_m87.py first"
        )
    if not provenance.verify_product(band, path):
        raise RuntimeError(f"{path}: SHA-256 mismatch with the pinned product")
    return read_visibility_csv(path)


def render_production_map(*, workers: int | None = None):
    """Calibrated 512² 230 GHz RIAF map from the native transfer engine."""
    return render_riaf_230ghz(
        size=PRODUCTION_SIZE,
        inclination_deg=M87_INCLINATION_DEG,
        workers=workers,
        backend="cpp",
        plasma_kwargs=PLASMA_KWARGS,
    )


def calibrate_compact_flux(image, target_jy: float = COMPACT_FLUX_JY):
    """Scale Jy/pixel so the zero-spacing flux equals the compact-flux target."""
    measured = float(np.sum(image.jy_per_pixel))
    if measured <= 0.0:
        raise RuntimeError("rendered map has non-positive total flux")
    scale = float(target_jy) / measured
    return scale, measured


def model_visibilities(image, records, flux_scale: float):
    grid = sky_coords_from_calibrated(image)
    scaled = type(grid)(
        flux_jy=grid.flux_jy * flux_scale,
        x_rad=grid.x_rad,
        y_rad=grid.y_rad,
        pixel_rad=grid.pixel_rad,
        fov_rad=grid.fov_rad,
    )
    u = np.array([record.u_lambda for record in records], dtype=float)
    v = np.array([record.v_lambda for record in records], dtype=float)
    vis = sample_visibility(scaled, u, v)
    return scaled, vis


def _triangle_longest_baseline_glambda(row: dict) -> float:
    lengths = []
    for key in ("u_ij", "u_jk", "u_ki"):
        u, v = row[key]
        lengths.append(math.hypot(u, v) / 1.0e9)
    return max(lengths)


def compare_closure_phases(table, model_lookup: dict) -> dict:
    observed = scan_closure_phases(table)
    model_rows = []
    residuals = []
    times = []
    seen = set()
    for record in table.records:
        if record.time_utc not in seen:
            seen.add(record.time_utc)
            times.append(record.time_utc)
    for time_utc in times:
        scan = tuple(record for record in table.records if record.time_utc == time_utc)
        lookup = baseline_lookup(scan)
        for row in triangle_closure_phases(scan):
            i, j, k = row["stations"]
            v_ij = model_lookup[(time_utc, i, j)]
            v_jk = model_lookup[(time_utc, j, k)]
            v_ki = model_lookup[(time_utc, k, i)]
            model_phase = float(np.angle(v_ij * v_jk * v_ki))
            obs_phase = float(row["closure_phase_rad"])
            delta = float(np.angle(np.exp(1j * (model_phase - obs_phase))))
            residuals.append(delta)
            model_rows.append(
                {
                    "stations": [i, j, k],
                    "time_utc": time_utc,
                    "longest_baseline_glambda": _triangle_longest_baseline_glambda(row),
                    "observed_closure_phase_deg": math.degrees(obs_phase),
                    "model_closure_phase_deg": math.degrees(model_phase),
                    "residual_deg": math.degrees(delta),
                }
            )
    residual = np.asarray(residuals, dtype=float)
    return {
        "n_triangles": len(model_rows),
        "median_abs_residual_deg": float(np.median(np.abs(np.degrees(residual)))) if residual.size else None,
        "rms_residual_deg": float(np.sqrt(np.mean(residual ** 2)) * 180.0 / math.pi) if residual.size else None,
        "rows": model_rows,
        "observed_rows": observed,
    }


def gold_summary(*, workers: int | None = None) -> dict:
    rows = []
    for index in range(1, 6):
        cpp_image, cpp_timing = _time_call(
            render_gold_test, index=index, size=GOLD_PRODUCTION_SIZE, workers=workers, backend="cpp"
        )
        python_image, python_timing = _time_call(
            render_gold_test, index=index, size=PARITY_SIZE, workers=workers, backend="python"
        )
        cpp_parity, _ = _time_call(
            render_gold_test, index=index, size=PARITY_SIZE, workers=workers, backend="cpp"
        )
        exact = GOLD_EXACT_FLUX_JY[index]
        rows.append(
            {
                "index": index,
                "exact_flux_jy": exact,
                "cpp_128_flux_jy": float(cpp_image.flux_jy),
                "cpp_128_rel_error": abs(cpp_image.flux_jy - exact) / exact,
                "python_16_flux_jy": float(python_image.flux_jy),
                "cpp_16_flux_jy": float(cpp_parity.flux_jy),
                "parity_rel_flux": abs(cpp_parity.flux_jy - python_image.flux_jy)
                / max(abs(python_image.flux_jy), 1.0e-30),
                "cpp_128_timing": cpp_timing,
                "python_16_timing": python_timing,
            }
        )
    return {"production_size": GOLD_PRODUCTION_SIZE, "parity_size": PARITY_SIZE, "tests": rows}


def transfer_speedup(*, workers: int | None = None) -> dict:
    kwargs = dict(
        size=SPEEDUP_SIZE,
        inclination_deg=M87_INCLINATION_DEG,
        workers=workers,
        plasma_kwargs=PLASMA_KWARGS,
    )
    python_map, python_timing = _time_call(render_riaf_230ghz, backend="python", **kwargs)
    cpp_map, cpp_timing = _time_call(render_riaf_230ghz, backend="cpp", **kwargs)
    return {
        "size": SPEEDUP_SIZE,
        "python": python_timing,
        "cpp": cpp_timing,
        "wall_speedup": speedup_factor(python_timing["wall_seconds"], cpp_timing["wall_seconds"]),
        "core_speedup": speedup_factor(python_timing["core_seconds"], cpp_timing["core_seconds"]),
        "python_flux_jy": float(python_map.image.flux_jy),
        "cpp_flux_jy": float(cpp_map.image.flux_jy),
        "flux_rel_diff": abs(cpp_map.image.flux_jy - python_map.image.flux_jy)
        / max(abs(python_map.image.flux_jy), 1.0e-30),
    }


def _write_report(payload: dict) -> None:
    gold_lines = [
        "| Test | Exact flux (Jy) | C++ 128² flux (Jy) | rel. error | Python 16² flux (Jy) | C++ 16² flux (Jy) | py/cpp rel. flux |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["gold"]["tests"]:
        gold_lines.append(
            f"| {row['index']} | {row['exact_flux_jy']:.4f} | {row['cpp_128_flux_jy']:.4f} | "
            f"{row['cpp_128_rel_error']:.3e} | {row['python_16_flux_jy']:.4f} | "
            f"{row['cpp_16_flux_jy']:.4f} | {row['parity_rel_flux']:.3e} |"
        )
    speed = payload["speedup"]
    hardware = payload["hardware"]
    comparison = payload["comparison"]
    lines = [
        "# 230 GHz EHT interferometric comparison of M87*",
        "",
        "This report bolts a 230 GHz VLBI instrument layer onto a calibrated",
        "analytic RIAF image of M87* and compares Fourier visibilities and",
        "closure phases with the public April 11, 2017 EHT release.",
        "",
        "## Gold et al. (2020) Tests 1–5",
        "",
        "Native C++20 fluxes are measured on the published 128² grid.",
        "Python/C++ parity is measured on a matched 16² grid so the reference",
        "solver finishes on the same machine. Exact fluxes are Gold et al.",
        "Table 2.",
        "",
        *gold_lines,
        "",
        "## C++20 versus Python speedup",
        "",
        f"- CPU: {hardware.get('cpu_model', '')}",
        f"- Logical cores: {hardware.get('logical_cores', '')}",
        f"- Workers: {hardware.get('workers', '')}",
        f"- Platform: {hardware.get('platform', '')}",
        f"- Python: {hardware.get('python', '')}",
        f"- Git revision: `{hardware.get('git_revision', '')}`",
        "",
        f"Matched 230 GHz RIAF frame at {speed['size']}², inclination "
        f"{M87_INCLINATION_DEG:.1f}°.",
        "",
        "| Backend | wall (s) | core-hours | flux (Jy) |",
        "|---|---:|---:|---:|",
        f"| python | {speed['python']['wall_seconds']:.3f} | {speed['python']['core_hours']:.5f} | {speed['python_flux_jy']:.5f} |",
        f"| cpp | {speed['cpp']['wall_seconds']:.3f} | {speed['cpp']['core_hours']:.5f} | {speed['cpp_flux_jy']:.5f} |",
        "",
        f"- Wall-time speedup: {speed['wall_speedup']:.2f}×",
        f"- Core-hour speedup: {speed['core_speedup']:.2f}×",
        f"- Flux relative difference: {speed['flux_rel_diff']:.3e}",
        "",
        "## Data provenance (pinned)",
        "",
        f"- Product: `{provenance.DATA_PRODUCT}` ({provenance.CITATION})",
        f"- Date: {provenance.OBS_DATE_UTC} (MJD {provenance.MJD})",
        f"- Pipeline/stage: {provenance.PIPELINE} / {provenance.STAGE}",
        f"- Release commit: `{provenance.RELEASE_COMMIT}`",
        f"- License: {provenance.LICENSE}",
        "",
        "| Band | File | Frequency (GHz) | SHA-256 |",
        "|---|---|---:|---|",
    ]
    for band, product in provenance.metadata()["products"].items():
        lines.append(
            f"| {band} | `{product['filename']}` | {product['frequency_ghz']:.4f} | `{product['sha256']}` |"
        )
    lines += [
        "",
        "Downloads: `python3 scripts/fetch_eht_m87.py` (checksums verified).",
        "",
        "## Calibrated 230 GHz images",
        "",
        f"- Render: `backend=\"cpp\"`, size **{PRODUCTION_SIZE}×{PRODUCTION_SIZE}**, "
        f"FOV {payload['render']['fov_m']} M, spin {payload['render']['spin']}, "
        f"inclination {payload['render']['inclination_deg']}°",
        f"- Native total flux before compact-flux scaling: {payload['render']['native_flux_jy']:.4f} Jy",
        f"- Compact-flux scale: {payload['render']['flux_scale']:.4f} "
        f"(target {COMPACT_FLUX_JY:.2f} Jy)",
        f"- Pixel scale: {payload['render']['pixel_uas']:.4f} μas",
        "",
        "![230 GHz brightness temperature](../renders/eht_m87_230ghz_tb.png)",
        "",
        f"![20 μas nominal-beam preview](../renders/eht_m87_230ghz_beam20uas.png)",
        "",
        "The restoring-beam image is a visual companion only. The quantitative",
        "comparison uses Fourier visibilities and closure phases.",
        "",
        "## Observed versus model visibilities",
        "",
        f"- Observed visibilities: {comparison['n_visibilities']} "
        f"(April 11 low band, {comparison['frequency_ghz']:.4f} GHz)",
        f"- Median | |V|_model − |V|_obs | : {comparison['median_abs_amp_residual_jy']:.4f} Jy",
        f"- RMS amplitude residual: {comparison['rms_amp_residual_jy']:.4f} Jy",
        f"- Closure triangles: {comparison['n_triangles']}",
        f"- Median |Δψ|: {comparison['median_abs_residual_deg']:.2f}°",
        f"- RMS closure-phase residual: {comparison['rms_residual_deg']:.2f}°",
        "",
        "![visibility amplitudes](../renders/eht_m87_visibility_amplitude.png)",
        "",
        "![closure phases](../renders/eht_m87_closure_phase.png)",
        "",
        "## Limitations",
        "",
        "- The emission model is a smooth analytic RIAF. It does not contain",
        "  the turbulent GRMHD substructure that fills long-baseline EHT",
        "  visibilities after the first Bessel-like null.",
        "- Inclination is fixed at the fiducial 163° M87* value. Position",
        "  angle is the camera default (image +x East, +y North) and is not",
        "  fitted.",
        "- A single multiplicative compact-flux scale brings the zero-spacing",
        "  visibility to 0.50 Jy. Intra-site ALMA–APEX amplitudes near 1.2 Jy",
        "  include large-scale emission outside the 512² field of view.",
        "- The comparison uses April 11 low-band network-calibrated Stokes *I*",
        "  visibilities. High-band products are pinned and fetched but are not",
        "  jointly fitted here.",
        "- Closure phases of a smooth crescent can match the sign of the",
        "  observed asymmetry without reproducing scan-to-scan turbulent",
        "  excursions.",
        "",
        "## Reproduction",
        "",
        "```bash",
        "python3 scripts/fetch_eht_m87.py",
        "python3 -m simularity.instruments.eht",
        "```",
        "",
        f"Runtime: {payload['runtime_s']:.1f} s.",
        "",
    ]
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    REPORT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def run_production(*, workers: int | None = None) -> dict:
    started = time.perf_counter()
    workers = workers if workers is not None else max(1, os.cpu_count() or 1)
    table = load_observed()
    image = render_production_map(workers=workers)
    flux_scale, native_flux = calibrate_compact_flux(image)
    grid = sky_coords_from_calibrated(image)
    pixel_uas = grid.pixel_rad * 206264806247.09636

    tb = np.asarray(image.brightness_temperature_rj, dtype=float)
    save_png(RENDER_DIR / "eht_m87_230ghz_tb.png", false_color_temperature(tb))
    beam = convolve_circular_gaussian(
        tb * flux_scale,
        fwhm_rad=uas_to_radians(NOMINAL_BEAM_FWHM_UAS),
        pixel_rad=grid.pixel_rad,
    )
    save_png(RENDER_DIR / "eht_m87_230ghz_beam20uas.png", false_color_temperature(beam))

    scaled_grid, model_vis = model_visibilities(image, table.records, flux_scale)
    obs_amp = np.array([record.amplitude_jy for record in table.records], dtype=float)
    obs_uv = np.array([record.uv_glambda for record in table.records], dtype=float)
    model_amp = visibility_amplitudes(model_vis)
    amp_residual = model_amp - obs_amp

    model_lookup = {}
    for record, visibility in zip(table.records, model_vis):
        model_lookup[(record.time_utc, record.station_1, record.station_2)] = complex(visibility)
        model_lookup[(record.time_utc, record.station_2, record.station_1)] = complex(np.conjugate(visibility))

    closure = compare_closure_phases(table, model_lookup)
    visibility_amplitude_figure(
        RENDER_DIR / "eht_m87_visibility_amplitude.png",
        obs_uv_glambda=obs_uv,
        obs_amp_jy=obs_amp,
        model_uv_glambda=obs_uv,
        model_amp_jy=model_amp,
        title="M87* April 11 2017 visibility amplitudes",
    )
    closure_phase_figure(
        RENDER_DIR / "eht_m87_closure_phase.png",
        obs_uv_glambda=[row["longest_baseline_glambda"] for row in closure["rows"]],
        obs_phase_deg=[row["observed_closure_phase_deg"] for row in closure["rows"]],
        model_uv_glambda=[row["longest_baseline_glambda"] for row in closure["rows"]],
        model_phase_deg=[row["model_closure_phase_deg"] for row in closure["rows"]],
        title="M87* April 11 2017 closure phases",
    )

    gold = gold_summary(workers=workers)
    speedup = transfer_speedup(workers=workers)
    payload = {
        "hardware": hardware_record(workers, "production 512² RIAF render in memory"),
        "provenance": provenance.metadata(),
        "render": {
            "size": PRODUCTION_SIZE,
            "backend": "cpp",
            "fov_m": float(image.image.fov_m),
            "spin": 0.94,
            "inclination_deg": M87_INCLINATION_DEG,
            "native_flux_jy": native_flux,
            "flux_scale": flux_scale,
            "pixel_uas": pixel_uas,
            "plasma": dict(PLASMA_KWARGS),
            "zero_spacing_jy": float(scaled_grid.total_flux_jy),
        },
        "comparison": {
            "n_visibilities": len(table),
            "frequency_ghz": table.frequency_ghz,
            "median_abs_amp_residual_jy": float(np.median(np.abs(amp_residual))),
            "rms_amp_residual_jy": float(np.sqrt(np.mean(amp_residual ** 2))),
            "n_triangles": closure["n_triangles"],
            "median_abs_residual_deg": closure["median_abs_residual_deg"],
            "rms_residual_deg": closure["rms_residual_deg"],
        },
        "gold": gold,
        "speedup": speedup,
        "runtime_s": time.perf_counter() - started,
        "platform": platform.platform(),
    }
    # Keep the JSON compact: drop per-triangle rows from the committed summary.
    _write_report(payload)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=None)
    args = parser.parse_args(argv)
    payload = run_production(workers=args.workers)
    print(f"Wrote {REPORT_MD} ({payload['runtime_s']:.1f} s)")
    return 0
