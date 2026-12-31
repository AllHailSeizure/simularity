"""Run a synthetic joint-closure control at the frozen TRAINING sampling.

No measured complex visibility is decoded. Only FITS metadata, group
parameters (UVW/time/station) and per-hand weights are read after verifying
each official product's digest. A fixed analytic two-point sky supplies the
complex model for every row. This is not an M87 physical model or fit, and
the thermal draws do not account for true calibration correlations.
"""
from __future__ import annotations

import argparse
from datetime import date
from io import BytesIO
import json
from pathlib import Path

import numpy as np

from simularity.instruments.eht.polar_catalog import DOI, REVISION, products
from simularity.instruments.eht.polar_noise import ACCEPTED, sample_thermal_scan_closures
from simularity.instruments.eht.polar_scan import infer_scan_plan
from simularity.instruments.eht.polar_uvfits import CircularVisibilityTable, _decode_metadata, _fits
from simularity.instruments.eht.polar_visibility import stokes_to_circular

# Fixed, arbitrary synthetic controls; not selected from any visibility data.
DRAW_COUNT = 128
SEED = 20261231
CAP = 100.
GAP_SECONDS = 59.4
# East/North offset in microarcseconds, then I,Q,U,V in Jy.
POINTS = ((0., 0., 1., .2, .1, .03), (10., 5., .4, -.08, .12, -.02))


def training_geometry(product, directory: Path) -> CircularVisibilityTable:
    """Create a sampling-only table with a clearly non-observational placeholder."""
    if product.role != "train" or product.stage != "hops_almarot":
        raise ValueError("this synthetic control uses training HOPS ALMArot only")
    raw = product.verified_bytes(directory)
    with _fits().open(BytesIO(raw), memmap=False) as hdus:
        metadata, scales, zeros = _decode_metadata(hdus, product)
        offset = hdus[0].fileinfo()["datLoc"]
    blocks = np.frombuffer(raw, dtype=">f4", count=product.group_count * 21,
                           offset=offset).reshape(product.group_count, 21)
    # Never access real/imaginary columns (9,10,12,13,15,16,18,19).
    params = blocks[:, :9].astype(float) * scales + zeros
    weights = blocks[:, [11, 14, 17, 20]].astype(float)
    if not np.isfinite(params).all() or not np.isfinite(weights).all():
        raise ValueError("nonfinite sampling metadata")
    baseline = params[:, 3]
    if np.any(baseline != np.floor(baseline)) or np.any((baseline < 257) | (baseline > 65535)):
        raise ValueError("unsupported baseline code")
    a, b = np.divmod(baseline.astype(int), 256)
    if (np.any(a == b) or not np.isin(a, metadata.antenna_numbers).all()
            or not np.isin(b, metadata.antenna_numbers).all()):
        raise ValueError("unknown or autocorrelation baseline")
    names = np.asarray(metadata.antenna_names)
    mjd = params[:, 4] - 2400000.5 + params[:, 5]
    day = (date.fromisoformat(product.date_obs) - date(1858, 11, 17)).days
    if np.any((mjd < day) | (mjd >= day + 2)) or np.any(params[:, 6] < 0):
        raise ValueError("invalid training timestamps/integration")
    # Placeholder exists solely for the complete native layout check. The
    # scan plan never uses correlations, and the draw center below is analytic.
    return CircularVisibilityTable(
        metadata, mjd, names[a-1], names[b-1], params[:, :3] * product.frequency_hz,
        params[:, 6], params[:, 7:9], np.zeros(weights.shape, complex), weights,
    )


def analytic_samples(table):
    u, v = table.uvw_lambda[:, :2].T
    radians_per_uas = np.pi / (180 * 3600 * 1.e6)
    stokes = np.zeros((len(table), 4), complex)
    for east, north, *s in POINTS:
        phase = np.exp(-2j*np.pi*radians_per_uas*(east*u + north*v))
        stokes += phase[:, None] * np.asarray(s)
    return stokes_to_circular(stokes)


def run(directory: Path) -> dict:
    output = []
    for product in products(role="train", stage="hops_almarot"):
        table = training_geometry(product, directory)
        plan = infer_scan_plan(table, gap_seconds=GAP_SECONDS)
        model = analytic_samples(table)
        result = sample_thermal_scan_closures(
            plan, model, product_sha256=product.sha256,
            draws=DRAW_COUNT, seed=SEED, max_condition=CAP, batch_size=16,
        )
        accepted = result.accepted_per_cycle
        status = result.status
        assert np.all(accepted + result.rejected_condition_per_cycle
                      + result.rejected_numeric_per_cycle == DRAW_COUNT)
        # Explicit first three cycles, regardless of the draw outcomes.
        ids = tuple(range(min(3, len(plan.cycles))))
        joint_n = int(np.all(status[:, ids] == ACCEPTED, axis=1).sum())
        joint = {"cycles": ids, "accepted": joint_n, "attempts": DRAW_COUNT}
        if joint_n >= 2 and len(ids) >= 2:
            summary = result.joint_moments(ids)
            joint["max_abs_cross_cycle_covariance"] = float(np.max(np.abs(summary.covariance[:6, 6:])))
        output.append({
            "session": product.session, "band": product.band, "role": product.role,
            "stage": product.stage, "sha256": product.sha256, "rows": len(table),
            "scans": len(plan.scan_ranges_mjd), "candidate_cycles": plan.candidate_cycles,
            "usable_cycles": len(plan.cycles), "missing_baseline": plan.missing_baseline_cycles,
            "no_common_unflagged_time": plan.no_common_unflagged_time_cycles,
            "native_rows_used": len({row for c in plan.cycles for group in c.row_indices for row in group}),
            "cycle_draw_attempts": result.attempts * len(plan.cycles),
            "cycle_draw_accepted": int(accepted.sum()),
            "cycle_draw_rejected_condition": int(result.rejected_condition_per_cycle.sum()),
            "cycle_draw_rejected_numeric": int(result.rejected_numeric_per_cycle.sum()),
            "all_cycles_joint_accepted": int(np.all(status == ACCEPTED, axis=1).sum()),
            "whole_draw_attempts": DRAW_COUNT, "first_three_joint_diagnostic": joint,
        })
    return {
        "scope": "synthetic fixed model, TRAINING HOPS ALMArot sampling and weights only; "
                 "no observed complex visibility read, no fit or held-out evaluation",
        "DOI": DOI, "pinned_revision": REVISION, "points_east_north_uas_IQUV_Jy": POINTS,
        "draws": DRAW_COUNT, "seed": SEED, "max_condition": CAP, "scan_gap_seconds": GAP_SECONDS,
        "weight_model": "independent N(0,1/weight) per real and imaginary native hand component",
        "products": output,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="verified local official UVFITS directory")
    parser.add_argument("--output", type=Path, required=True, help="write report outside source control")
    options = parser.parse_args()
    evidence = run(options.data_dir)
    options.output.write_text(json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
