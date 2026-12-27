"""Population-resolved M87* visibility and closure-phase diagnostics.

These diagnostics keep every input row and the supplied model flux scale.
They are descriptive residuals, not independent samples or a fit statistic.
"""
from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
from pathlib import Path

import numpy as np

from simularity.instruments.eht.closure import baseline_lookup, triangle_closure_phases, wrap_phase

# Five geographic sites in the pinned seven-station EHT M87 April 11 release.
INTRA_SITE_PAIRS = frozenset({("AA", "AP"), ("JC", "SM")})
WEAK_BASELINE_SNR = 3.0


def baseline_pair(record):
    return tuple(sorted((record.station_1, record.station_2)))


def is_intra_site(record) -> bool:
    return baseline_pair(record) in INTRA_SITE_PAIRS


def _residual_stats(values, *, units: str) -> dict:
    values = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("residuals must be finite")
    sse = float(np.dot(values, values))
    return {
        "count": int(values.size),
        f"sse_{units}2": sse,
        f"rms_{units}": math.sqrt(sse / values.size) if values.size else None,
        f"median_abs_{units}": float(np.median(np.abs(values))) if values.size else None,
    }


def amplitude_diagnostics(records, model_visibilities) -> dict:
    """Compute disjoint intra/inter-site and unordered per-baseline residuals."""
    records = tuple(records)
    model = np.asarray(model_visibilities, dtype=complex)
    if model.shape != (len(records),):
        raise ValueError("one complex model visibility per observed row is required")
    observed = np.asarray([record.amplitude_jy for record in records], dtype=float)
    if not np.all(np.isfinite(model)) or not np.all(np.isfinite(observed)) or np.any(observed < 0):
        raise ValueError("observations and model visibilities must be finite; amplitudes nonnegative")
    residual = np.abs(model) - observed
    intra = np.asarray([is_intra_site(record) for record in records], dtype=bool)
    groups = defaultdict(list)
    for record, value in zip(records, residual):
        groups[baseline_pair(record)].append(value)
    return {
        "all": _residual_stats(residual, units="jy"),
        "intra_site": _residual_stats(residual[intra], units="jy"),
        "inter_site": _residual_stats(residual[~intra], units="jy"),
        "baselines": {
            "-".join(pair): {
                "population": "intra_site" if pair in INTRA_SITE_PAIRS else "inter_site",
                **_residual_stats(values, units="jy"),
            }
            for pair, values in sorted(groups.items())
        },
    }


def closure_diagnostics(records, model_visibilities, *, weak_snr: float = WEAK_BASELINE_SNR) -> dict:
    """Compare all closed triangles at exact CSV timestamps, not observing scans.

    High-S/N thermal phase error propagation is an approximation: for a
    baseline it is sigma/amplitude radians, and triangle errors are combined
    in quadrature. Weak baselines are flagged rather than assigned a Gaussian
    closure-phase error. Shared baselines correlate different triangles.
    """
    records = tuple(records)
    model = np.asarray(model_visibilities, dtype=complex)
    if model.shape != (len(records),) or not np.all(np.isfinite(model)):
        raise ValueError("one finite complex model visibility per observed row is required")
    if not math.isfinite(weak_snr) or weak_snr <= 0:
        raise ValueError("weak_snr must be positive and finite")
    samples = defaultdict(list)
    seen = set()
    for record, value in zip(records, model):
        if not all(math.isfinite(v) for v in (record.amplitude_jy, record.phase_deg, record.sigma_jy)) or record.amplitude_jy < 0 or record.sigma_jy <= 0:
            raise ValueError("closure requires finite nonnegative amplitude, phase and positive sigma")
        key = (record.time_utc, baseline_pair(record))
        if key in seen:
            raise ValueError("duplicate unordered baseline at an exact timestamp")
        seen.add(key)
        samples[record.time_utc].append((record, value))
    rows = []
    for timestamp, pairs in samples.items():
        obs_lookup = baseline_lookup(record for record, _ in pairs)
        model_lookup = {}
        for record, value in pairs:
            ij = (record.station_1, record.station_2)
            ji = tuple(reversed(ij))
            model_lookup[ij] = value
            model_lookup[ji] = np.conjugate(value)
        for row in triangle_closure_phases(record for record, _ in pairs):
            i, j, k = row["stations"]
            baselines = ((i, j), (j, k), (k, i))
            obs_baselines = [obs_lookup[pair] for pair in baselines]
            snrs = [record.amplitude_jy / record.sigma_jy for record in obs_baselines]
            weak = min(snrs) < weak_snr
            intra = any(is_intra_site(record) for record in obs_baselines)
            vis = [model_lookup[pair] for pair in baselines]
            # A zero-amplitude visibility has no defined phase. Do not report
            # arg(0) as a valid physical closure phase or include it in RMS.
            defined = all(abs(v) > 0 for v in vis) and all(snr > 0 for snr in snrs)
            observed_phase = row["closure_phase_rad"]
            model_phase = wrap_phase(sum(np.angle(v) for v in vis)) if defined else None
            residual = math.degrees(wrap_phase(model_phase - observed_phase)) if defined else None
            rows.append({
                "stations": [i, j, k],
                "time_utc": timestamp,
                "longest_baseline_glambda": max(record.uv_glambda for record in obs_baselines),
                "observed_closure_phase_deg": math.degrees(observed_phase) if all(snr > 0 for snr in snrs) else None,
                "model_closure_phase_deg": math.degrees(model_phase) if defined else None,
                "residual_deg": residual,
                "contains_intra_site": intra,
                "contains_weak_baseline": weak,
                "min_baseline_snr": min(snrs),
                "thermal_sigma_deg_approx": math.degrees(math.sqrt(sum(1 / snr**2 for snr in snrs))) if not weak else None,
            })
    subsets = {
        "all": rows,
        "intra_site": [r for r in rows if r["contains_intra_site"]],
        "weak_baseline": [r for r in rows if r["contains_weak_baseline"]],
        "both_flags": [r for r in rows if r["contains_intra_site"] and r["contains_weak_baseline"]],
        "neither_flag": [r for r in rows if not r["contains_intra_site"] and not r["contains_weak_baseline"]],
    }
    def summarize(subset):
        valid = [row["residual_deg"] for row in subset if row["residual_deg"] is not None]
        return {"triangle_count": len(subset), **_residual_stats(valid, units="deg")}
    named = defaultdict(list)
    for row in subsets["neither_flag"]:
        named["-".join(row["stations"])].append(row)
    return {
        "sampling": "exact CSV timestamps (not independent scans)",
        "weak_baseline_snr_threshold": weak_snr,
        "n_timestamps": len(samples),
        "populations": {name: summarize(subset) for name, subset in subsets.items()},
        "nontrivial_triangles": {name: summarize(values) for name, values in sorted(named.items())},
        "rows": rows,
    }


def write_comparison_bundle(directory, records, model_visibilities) -> dict:
    """Write reproducible, full-precision row diagnostics and figures.

    The caller supplies model samples for the existing observations, without
    any renormalization. Files belong under a local run/data directory, not
    in a committed render matrix.
    """
    from simularity.instruments.eht.display import (
        closure_time_figure, visibility_amplitude_figure,
    )

    records = tuple(records)
    model = np.asarray(model_visibilities, dtype=complex)
    amplitude = amplitude_diagnostics(records, model)
    closure = closure_diagnostics(records, model)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "visibility_samples.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["time_utc", "station_1", "station_2", "u_lambda", "v_lambda",
                  "amplitude_jy", "phase_deg", "sigma_jy", "model_real_jy",
                  "model_imag_jy", "population"]
        writer = csv.writer(handle)
        writer.writerow(fields)
        for record, value in zip(records, model):
            writer.writerow([record.time_utc, record.station_1, record.station_2,
                             record.u_lambda, record.v_lambda, record.amplitude_jy,
                             record.phase_deg, record.sigma_jy, float(value.real),
                             float(value.imag), "intra_site" if is_intra_site(record) else "inter_site"])
    # Include the selected samples for each triangle, not just pooled RMS.
    with (directory / "closure_samples.json").open("w", encoding="utf-8") as handle:
        json.dump(closure["rows"], handle, indent=2, allow_nan=False)
    named = closure["nontrivial_triangles"]
    selected = sorted(named, key=lambda name: (-named[name]["count"], name))[:3]
    for name in selected:
        rows = [row for row in closure["rows"] if "-".join(row["stations"]) == name]
        closure_time_figure(directory / f"closure_{name}.png", rows=rows, stations=name)
    uv = [record.uv_glambda for record in records]
    visibility_amplitude_figure(
        directory / "visibility_amplitudes.png", obs_uv_glambda=uv,
        obs_amp_jy=[record.amplitude_jy for record in records],
        model_uv_glambda=uv, model_amp_jy=np.abs(model),
        intra_site_mask=[is_intra_site(record) for record in records],
        title="Visibility amplitudes by baseline population",
    )
    summary = {"amplitude": amplitude,
               "closure": {key: value for key, value in closure.items() if key != "rows"},
               "plotted_nontrivial_triangles": selected,
               "interpretation": (
                   "Unweighted descriptive residuals, not a statistical fit. "
                   "Exact-time rows are not independent scan averages. Weak-baseline "
                   "flags are illustrative; high-S/N thermal phase errors are approximate "
                   "and exclude systematic errors. Shared baselines correlate triangles."
               ),
               "scan_convention_reference": "EHT Collaboration 2019, ApJL 875 L4, https://doi.org/10.3847/2041-8213/ab0e85"}
    (directory / "comparison_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary
