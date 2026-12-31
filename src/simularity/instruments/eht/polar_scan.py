"""Explicit common-time scan quadrangles for polarized visibility diagnostics.

A scan-averaged closure need not cancel time-dependent station Jones matrices.
Use this as an observation/model transformation, not a Gaussian likelihood.
Weighted model averages must use original per-row sampled visibilities (NOT a
mean uv coordinate). Overlapping cycles share source rows and are correlated.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

from simularity.instruments.eht.polar_catalog import CORRELATIONS
from simularity.instruments.eht.polar_uvfits import CircularVisibilityTable
from simularity.instruments.eht.polar_visibility import reverse_circular_baseline


class ScanMeanError(ValueError):
    """The weighted scan mean is not representable despite valid input rows."""


@dataclass(frozen=True)
class ScanCycle:
    """One directed AB, CB, CD, AD cycle and its exact common timestamps."""
    scan_index: int
    stations: tuple[str, str, str, str]
    mjd: tuple[float, ...]
    row_indices: tuple[tuple[int, ...], ...]
    reverse: tuple[tuple[bool, ...], ...]
    # Native row-order weights, not already reversed. Tuples freeze the plan.
    weights: tuple[tuple[tuple[float, ...], ...], ...]

    def average(self, values):
        """Apply identical weights/orientations to aligned observed/model rows.

        This method does not draw noise. For joint forward simulation, draw
        each native row/hand once and reuse that full array for every cycle.
        """
        h = np.asarray(values, dtype=np.complex128)
        if h.ndim < 2 or h.shape[-1] != 4:
            raise ValueError("expected aligned native four-hand visibility rows")
        means, total_weights = [], []
        for indices, reverse, native_weights in zip(self.row_indices, self.reverse, self.weights):
            if not indices or min(indices) < 0 or max(indices) >= h.shape[-2]:
                raise ValueError("scan plan row missing from visibility array")
            samples = h[..., list(indices), :].copy()
            w = np.asarray(native_weights, dtype=float).copy()
            mask = np.asarray(reverse, dtype=bool)
            if (w.shape != samples.shape[-2:] or mask.shape != (len(indices),)
                    or not np.isfinite(w).all() or np.any(w <= 0)):
                raise ValueError("invalid scan row weights or orientation")
            if np.any(mask):
                # Every leading draw uses the same native row orientation;
                # the baseline helper reverses the complex samples and flags.
                selected = samples[..., mask, :]
                samples[..., mask, :], _ = reverse_circular_baseline(
                    selected, np.broadcast_to(w[mask], selected.shape)
                )
                # Weights are shared across draws, in the same reversed hand order.
                w[mask] = w[mask][:, [0, 1, 3, 2]]
            if not np.isfinite(samples).all():
                raise ValueError("nonfinite scan visibility")
            tw = w.sum(axis=0)
            if not np.isfinite(tw).all() or np.any(tw <= 0):
                raise ValueError("invalid scan total weight")
            with np.errstate(over="ignore", invalid="ignore"):
                mean = np.sum(samples * (w / tw), axis=-2)
            if not np.isfinite(mean).all():
                raise ScanMeanError("nonfinite scan mean")
            means.append(mean)
            total_weights.append(tw)
        return np.stack(means, axis=-2), np.asarray(total_weights)


@dataclass(frozen=True)
class ScanPlan:
    product_sha256: str
    row_count: int
    gap_seconds: float
    scan_ranges_mjd: tuple[tuple[float, float], ...]
    cycles: tuple[ScanCycle, ...]
    candidate_cycles: int
    missing_baseline_cycles: int
    no_common_unflagged_time_cycles: int

    def average(self, values):
        """Return one mean and per-hand total weight per directed baseline.

        The caller must supply rows in the original product's order, with
        optional leading batch axes for joint forward draws. Means have shape
        (..., cycles, 4, 4); total weights are shared by batches, (cycles, 4, 4).
        The same native row can appear in several cycles: weights do not
        establish independent errors between the returned cycles.
        """
        h = np.asarray(values)
        if h.ndim < 2 or h.shape[-2:] != (self.row_count, 4):
            raise ValueError("visibility array does not match scan plan row count")
        result = [cycle.average(h) for cycle in self.cycles]
        if not result:
            return np.empty((*h.shape[:-2], 0, 4, 4), complex), np.empty((0, 4, 4), float)
        means, weights = zip(*result)
        return np.stack(means, axis=-3), np.asarray(weights)


def infer_scan_plan(table: CircularVisibilityTable, *, gap_seconds: float) -> ScanPlan:
    """Infer scan gaps explicitly; these boundaries are not verified schedules.

    Split unique exact MJD timestamps at gaps strictly greater than the caller's
    declared threshold. For each of three cycles per station quadruple, keep
    only exact times where all four baselines have all four positive weights.
    Report the full candidate denominator and the reason each empty cycle was
    excluded. Do not pick closures by measured amplitudes or condition number.
    """
    if not math.isfinite(gap_seconds) or gap_seconds <= 0:
        raise ValueError("positive finite scan gap required")
    t = np.asarray(table.mjd, dtype=float)
    a, b = np.asarray(table.station_1), np.asarray(table.station_2)
    w = np.asarray(table.weights, dtype=float)
    n = len(t)
    if (t.shape != (n,) or a.shape != (n,) or b.shape != (n,) or w.shape != (n,4)
            or not np.isfinite(t).all() or not np.isfinite(w).all()
            or np.any(a == b)):
        raise ValueError("invalid scan input axes, stations or weights")
    if (table.metadata.correlation_order != CORRELATIONS
            or table.metadata.product.group_count != n
            or np.shape(table.correlations_jy) != (n, 4)
            or np.shape(table.uvw_lambda) != (n, 3)
            or np.shape(table.integration_s) != (n,)
            or np.shape(table.opacity) != (n, 2)):
        raise ValueError("scan requires complete product row axes in native correlation order")
    if not (np.isin(a, table.metadata.antenna_names).all()
            and np.isin(b, table.metadata.antenna_names).all()):
        raise ValueError("unknown scan station")
    times = np.unique(t)
    scans = np.split(times, np.flatnonzero(np.diff(times)*86400 > gap_seconds) + 1) if n else []
    time_scan = {float(time): i for i, scan in enumerate(scans) for time in scan}
    by_scan = [defaultdict(dict) for _ in scans]
    for i, time in enumerate(t):
        key = tuple(sorted((str(a[i]), str(b[i]))))
        edges = by_scan[time_scan[float(time)]]
        if float(time) in edges[key]:
            raise ValueError("duplicate unordered baseline at exact scan time")
        edges[key][float(time)] = i
    ranges = tuple((float(s[0]),float(s[-1])) for s in scans)
    cycles = []
    candidate = missing = no_common = 0
    for j, edges in enumerate(by_scan):
        stations = sorted({s for key in edges for s in key})
        for aa, bb, cc, dd in combinations(stations, 4):
            for x,y,z,q in ((aa,bb,cc,dd),(aa,cc,bb,dd),(aa,bb,dd,cc)):
                candidate += 1
                directed = ((x,y),(z,y),(z,q),(x,q))
                unordered = tuple(tuple(sorted(k)) for k in directed)
                if any(k not in edges for k in unordered):
                    missing += 1
                    continue
                valid_times = [{tm for tm,i in edges[k].items() if np.all(w[i]>0)}
                               for k in unordered]
                common = tuple(sorted(set.intersection(*valid_times)))
                if not common:
                    no_common += 1
                    continue
                rows = tuple(tuple(edges[k][tm] for tm in common) for k in unordered)
                reversals = tuple(tuple((str(a[i]),str(b[i])) != pair for i in ri)
                                  for pair,ri in zip(directed,rows))
                weights = tuple(tuple(tuple(float(v) for v in w[i]) for i in ri) for ri in rows)
                cycles.append(ScanCycle(j,(x,y,z,q),common,rows,reversals,weights))
    return ScanPlan(table.metadata.product.sha256,n,float(gap_seconds),ranges,
                    tuple(cycles),candidate,missing,no_common)
