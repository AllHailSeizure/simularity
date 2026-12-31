"""Reproduce the frozen M87 polarimetry ingest controls (training rows only).

Run against the official pinned UVFITS mirror and earlier pinned Stokes-I CSVs.
No validation/held-out visibility groups are decoded. This is a decoder and
orientation diagnostic, not a scientific fit or a cross-calibration parity claim.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from astropy.io import fits
import numpy as np

from simularity.instruments.eht import catalog, polar_catalog
from simularity.instruments.eht.polar_uvfits import inspect_metadata, load_product


def _check_training(product, directory, csv_directory):
    table = load_product(product, directory, expected_role="train")
    # Independent Astropy random groups decoding; check phase, flags, UVW,
    # split dates separately to avoid summing dates in float32.
    with fits.open(directory / product.path, memmap=False) as hdus:
        groups = hdus[0].data
        hands = np.array(groups.data, dtype=float).reshape(len(table), 4, 3)
        uvw = np.stack([np.asarray(groups.par(k), dtype=float) * product.frequency_hz
                        for k in ("UU---SIN", "VV---SIN", "WW---SIN")], axis=1)
        dates = np.asarray(groups.par(4), dtype=float) - 2400000.5 + np.asarray(groups.par(5), dtype=float)
        np.testing.assert_array_equal(table.correlations_jy, hands[..., 0] + 1j * hands[..., 1])
        np.testing.assert_array_equal(table.weights, hands[..., 2])
        np.testing.assert_allclose(table.uvw_lambda, uvw, rtol=2e-15, atol=1e-6)
        np.testing.assert_array_equal(table.mjd, dates)
    result = {"path": product.path, "groups": len(table), "sha256": product.sha256,
              "positive_hands": np.count_nonzero(table.usable, axis=0).tolist(),
              "nonpositive_hands": np.count_nonzero(~table.usable, axis=0).tolist()}
    if product.stage != "hops_almarot":
        return result
    prior = next(p for p in catalog.PRODUCTS if p.year == 2017 and p.role == "train"
                 and p.session == product.session and p.band == product.band).load(csv_directory)
    by_station = defaultdict(list)
    for row in prior.records:
        by_station[(row.station_1, row.station_2)].append(row)
    sorted_rows = {}
    for key, rows in by_station.items():
        rows.sort(key=lambda r: float(r.time_utc))
        sorted_rows[key] = (np.array([float(r.time_utc)*3600 for r in rows]), rows)
    same_uv, reverse_uv, same_phase, reverse_phase = [], [], [], []
    for i, (a, b, mjd) in enumerate(zip(table.station_1, table.station_2, table.mjd)):
        sign = 1 if (a, b) in sorted_rows else -1
        key = (a, b) if sign == 1 else (b, a)
        if key not in sorted_rows:
            continue
        times, rows = sorted_rows[key]
        seconds = (mjd - prior.mjd)*86400
        j = np.searchsorted(times, seconds)
        nearest = min((max(j-1, 0), min(j, len(times)-1)), key=lambda k: abs(times[k]-seconds))
        if abs(times[nearest]-seconds) > 0.1:
            continue
        row = rows[nearest]
        uv = sign * np.array([row.u_lambda, row.v_lambda])
        same_uv.append(float(np.linalg.norm(uv-table.uvw_lambda[i, :2])))
        reverse_uv.append(float(np.linalg.norm(uv+table.uvw_lambda[i, :2])))
        if table.usable[i, :2].all():
            # Different calibration products: descriptive phase check only.
            v = table.correlations_jy[i, :2].mean()
            z = row.visibility if sign == 1 else row.visibility.conjugate()
            if abs(v) > 0 and abs(z) > 0:
                same_phase.append(float(abs(np.angle(v*z.conjugate(), deg=True))))
                reverse_phase.append(float(abs(np.angle(v.conjugate()*z.conjugate(), deg=True))))
    if not same_uv or not same_phase:
        raise ValueError("no matching training observation pairs for orientation diagnostic")
    result["orientation_diagnostic"] = {
        "matched_rows": len(same_uv), "matched_positive_parallel_hands": len(same_phase),
        "uv_direct_median_lambda": float(np.median(same_uv)),
        "uv_direct_p95_lambda": float(np.percentile(same_uv, 95)),
        "uv_reversed_median_lambda": float(np.median(reverse_uv)),
        "phase_direct_median_deg": float(np.median(same_phase)),
        "phase_conjugated_median_deg": float(np.median(reverse_phase)),
    }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("uvfits_directory", type=Path)
    parser.add_argument("stokes_i_csv_directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    metadata = [inspect_metadata(p, args.uvfits_directory) for p in polar_catalog.PRODUCTS]
    records = [_check_training(p, args.uvfits_directory, args.stokes_i_csv_directory)
               for p in polar_catalog.products(role="train")]
    report = {"revision": polar_catalog.REVISION, "metadata_verified": len(metadata),
              "train_only_groups": sum(r["groups"] for r in records),
              "train_only_nonpositive_hands": sum(sum(r["nonpositive_hands"]) for r in records),
              "independent_astropy_decoder_agreed": True, "products": records,
              "validation_or_heldout_measurements_decoded": False,
              "note": "Stages and bands are correlated, counts are not independent samples."}
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
