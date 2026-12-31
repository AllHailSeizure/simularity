"""Model-centered, shared-row thermal closure-trace sensitivity diagnostics.

The supplied center must be a frozen model's native four-hand samples, in the
exact product order; this code never loads observational values. One presumed
independent Gaussian real and imaginary component per native row/hand has
variance 1/weight (the UVFITS convention in pinned eht-imaging
94a78c717ed53ac04e458cf76531d2393fef1f62, io/load.py and
observing/obs_helpers.py::cerror). This is an
explicit conditional thermal model, not a model of calibration or the true
correlated EHT noise. Both traces and overlapping scan cycles share those
draws. Conditional moments are descriptive, NOT a Gaussian likelihood.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import re

import numpy as np

from simularity.instruments.eht.polar_scan import ScanMeanError, ScanPlan
from simularity.instruments.eht.polar_visibility import closure_trace_product

ACCEPTED = 0
REJECTED_CONDITION = 1
REJECTED_NUMERIC = 2


@dataclass(frozen=True)
class JointClosureMoments:
    """Empirical moments conditional on every selected cycle passing."""

    cycle_indices: tuple[int, ...]
    attempts: int
    accepted: int
    # Per cycle: Re(T1), Im(T1), Re(T2), Im(T2), Re(product), Im(product).
    mean: np.ndarray
    covariance: np.ndarray


@dataclass(frozen=True)
class ThermalClosureDraws:
    """Draw-major joint closure diagnostics with explicit rejection masks.

    The last axis of samples is (T_ABCD, T_ADCB, their product). Rejected
    cells remain complex NaN, never dropped, zeroed or resampled.
    """

    plan: ScanPlan
    seed: int
    max_condition: float
    samples: np.ndarray
    status: np.ndarray

    @property
    def product_sha256(self) -> str:
        return self.plan.product_sha256

    @property
    def attempts(self) -> int:
        return self.status.shape[0]

    @property
    def accepted_per_cycle(self) -> np.ndarray:
        return np.sum(self.status == ACCEPTED, axis=0)

    @property
    def rejected_condition_per_cycle(self) -> np.ndarray:
        return np.sum(self.status == REJECTED_CONDITION, axis=0)

    @property
    def rejected_numeric_per_cycle(self) -> np.ndarray:
        return np.sum(self.status == REJECTED_NUMERIC, axis=0)

    def joint_moments(self, cycle_indices: tuple[int, ...]) -> JointClosureMoments:
        """Describe shared-draw covariance, preserving the conditional denominator.

        Select cycles without using observed measurements. Complete-case
        conditioning can bias moments and the ratios may have heavy tails.
        In particular, these moments must not be treated as independent error
        bars or evidence that a Gaussian likelihood is appropriate.
        """
        ids = tuple(cycle_indices)
        if (not ids or len(set(ids)) != len(ids)
                or any(type(i) is not int or not 0 <= i < self.status.shape[1] for i in ids)):
            raise ValueError("nonempty, distinct explicit cycle indices required")
        mask = np.all(self.status[:, ids] == ACCEPTED, axis=1)
        n = int(mask.sum())
        if n < 2:
            raise ValueError(f"joint covariance needs >= 2 accepted draws ({n}/{self.attempts})")
        chosen = self.samples[mask][:, ids, :]
        v = np.stack((chosen.real, chosen.imag), axis=-1).reshape(n, -1)
        with np.errstate(over="ignore", invalid="ignore"):
            mean = v.mean(axis=0)
            covariance = np.cov(v, rowvar=False, ddof=1)
        if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
            raise ValueError("nonfinite conditional closure moments")
        return JointClosureMoments(ids, self.attempts, n, mean, covariance)


def _row_noise(plan: ScanPlan) -> tuple[np.ndarray, np.ndarray]:
    """Recover a unique native weight vector for every selected native row.

    Reject contradictory plans, rather than drawing independent noise for
    copies of the same native row. The plan's weights are native, not reversed.
    """
    if (type(plan.row_count) is not int or plan.row_count <= 0
            or not plan.cycles
            or any(type(n) is not int or n < 0 for n in (
                plan.candidate_cycles, plan.missing_baseline_cycles, plan.no_common_unflagged_time_cycles
            ))
            or plan.candidate_cycles != (
                len(plan.cycles) + plan.missing_baseline_cycles + plan.no_common_unflagged_time_cycles
            )):
        raise ValueError("invalid or empty scan plan")
    seen_cycles = set()
    by_row = {}
    for cycle in plan.cycles:
        ident = cycle.scan_index, cycle.stations
        if (type(cycle.scan_index) is not int
                or not 0 <= cycle.scan_index < len(plan.scan_ranges_mjd)
                or ident in seen_cycles or len(cycle.stations) != 4
                or len(set(cycle.stations)) != 4
                or len(cycle.row_indices) != 4 or len(cycle.reverse) != 4 or len(cycle.weights) != 4):
            raise ValueError("ambiguous or duplicate scan cycle")
        seen_cycles.add(ident)
        time = np.asarray(cycle.mjd, dtype=float)
        if time.ndim != 1 or not len(time) or not np.isfinite(time).all() or np.any(np.diff(time) <= 0):
            raise ValueError("scan cycle common times must be finite and strictly increasing")
        lo, hi = plan.scan_ranges_mjd[cycle.scan_index]
        if not (math.isfinite(lo) and math.isfinite(hi) and lo <= time[0] <= time[-1] <= hi):
            raise ValueError("scan cycle timestamps outside declared scan")
        used = set()
        a, b, c, d = cycle.stations
        directed = ((a, b), (c, b), (c, d), (a, d))
        for pair, indices, reverse, native_weights in zip(
            directed, cycle.row_indices, cycle.reverse, cycle.weights
        ):
            w = np.asarray(native_weights, dtype=float)
            if (len(indices) != len(time) or len(reverse) != len(time)
                    or any(type(v) is not bool for v in reverse)
                    or w.shape != (len(time), 4) or not np.isfinite(w).all() or np.any(w <= 0)):
                raise ValueError("invalid scan cycle rows, weights or orientation")
            for stamp, row, backwards, weights in zip(time, indices, reverse, w):
                if type(row) is not int or not 0 <= row < plan.row_count or row in used:
                    raise ValueError("duplicate or invalid native row within scan cycle")
                used.add(row)
                station_pair = pair[::-1] if backwards else pair
                identity = (cycle.scan_index, float(stamp), station_pair)
                if row in by_row:
                    former_identity, former_weights = by_row[row]
                    if former_identity != identity:
                        raise ValueError("inconsistent native baseline/time for shared scan row")
                    if not np.array_equal(former_weights, weights):
                        raise ValueError("inconsistent native weights for shared scan row")
                by_row[row] = (identity, weights)
    rows = np.asarray(sorted(by_row), dtype=int)
    w = np.asarray([by_row[i][1] for i in rows], dtype=float)
    with np.errstate(over="ignore", divide="ignore"):
        variance = 1.0 / w
        sigma = np.sqrt(variance)
    if not np.isfinite(sigma).all() or np.any(sigma <= 0):
        raise ValueError("native thermal variance is not finite and positive")
    return rows, sigma


def _batched_closures(hands, weights, max_condition):
    """Evaluate the same two trace products as the scalar diagnostic.

    Use batched solves to avoid a Python loop for every draw/cycle. If a
    LAPACK call fails, isolate the failures with the existing scalar diagnostic.
    """
    matrices = np.empty((*hands.shape[:-1], 2, 2), complex)
    matrices[..., 0, 0] = hands[..., 0]
    matrices[..., 1, 1] = hands[..., 1]
    matrices[..., 0, 1] = hands[..., 2]
    matrices[..., 1, 0] = hands[..., 3]
    status = np.full(hands.shape[:2], REJECTED_CONDITION, dtype=np.uint8)
    samples = np.full((*status.shape, 3), complex(np.nan, np.nan))
    try:
        condition = np.linalg.cond(matrices)
        good = np.all(np.isfinite(condition) & (condition <= max_condition), axis=-1)
        if not np.any(good):
            return samples, status
        a, b, c, d = np.moveaxis(matrices[good], 1, 0)
        def right_div(x, y):
            return np.linalg.solve(y.swapaxes(-1, -2), x.swapaxes(-1, -2)).swapaxes(-1, -2)

        with np.errstate(over="ignore", invalid="ignore"):
            t1 = np.trace(right_div(a, b) @ right_div(c, d), axis1=-2, axis2=-1) / 2
            t2 = np.trace(right_div(d, c) @ right_div(b, a), axis1=-2, axis2=-1) / 2
            raw = np.stack((t1, t2, t1*t2), axis=-1)
        finite = np.isfinite(raw).all(axis=-1)
        samples[good] = np.where(finite[:, None], raw, complex(np.nan, np.nan))
        status[good] = np.where(finite, ACCEPTED, REJECTED_NUMERIC)
        return samples, status
    except np.linalg.LinAlgError:
        # A single LAPACK failure must not discard the rest of a realization.
        for j, k in np.ndindex(status.shape):
            try:
                cond = np.linalg.cond(matrices[j, k])
                if np.any(~np.isfinite(cond) | (cond > max_condition)):
                    continue
                c = closure_trace_product(*hands[j, k], weights=weights[k], max_condition=max_condition)
                samples[j, k] = c.trace_abcd, c.trace_adcb, c.product
                status[j, k] = ACCEPTED
            except (ValueError, np.linalg.LinAlgError):
                status[j, k] = REJECTED_NUMERIC
        return samples, status


def sample_thermal_scan_closures(
    plan: ScanPlan,
    model_hands,
    *,
    product_sha256: str,
    draws: int,
    seed: int,
    max_condition: float,
    batch_size: int = 64,
) -> ThermalClosureDraws:
    """Propagate independent per-native-row thermal noise to joint closures.

    Require the explicitly aligned model's source product hash. In each draw,
    sample a single complex fluctuation for each used native row/hand, before
    baseline reversal or weighted averaging. The random stream is draw-major
    in sorted native-row order; batch_size bounds transient memory only, not
    the random draws or acceptance criteria. Retain all attempted draws,
    including individual condition/numerical rejections. No observations,
    station gains, leakage correction, time-variable Jones model, or actual
    correlated instrumental noise are supplied by this diagnostic.
    """
    if (not isinstance(product_sha256, str)
            or re.fullmatch("[0-9a-f]{64}", product_sha256) is None
            or product_sha256 != plan.product_sha256):
        raise ValueError("model product hash differs from frozen scan plan")
    if (type(draws) is not int or draws <= 0 or type(seed) is not int or seed < 0
            or type(batch_size) is not int or batch_size <= 0
            or not math.isfinite(max_condition) or max_condition < 1):
        raise ValueError("positive draws/batch, nonnegative integer seed and finite condition cap >= 1 required")
    rows, sigma = _row_noise(plan)
    model = np.asarray(model_hands, dtype=np.complex128)
    if model.shape != (plan.row_count, 4) or not np.isfinite(model).all():
        raise ValueError("finite aligned model four-hand samples required")
    rng = np.random.default_rng(seed)
    samples = np.empty((draws, len(plan.cycles), 3), complex)
    status = np.empty((draws, len(plan.cycles)), dtype=np.uint8)
    for start in range(0, draws, batch_size):
        size = min(batch_size, draws-start)
        z = rng.standard_normal((size, len(rows), 4, 2))
        native = np.broadcast_to(model, (size, *model.shape)).copy()
        with np.errstate(over="ignore", invalid="ignore"):
            native[:, rows, :] += (z[..., 0] + 1j*z[..., 1]) * sigma
        # Overflow in an individual native draw is a numerical rejection,
        # not a new independent draw. Only cycles depending on that row are
        # invalid; avoid losing unaffected cycles during the averaging.
        invalid = ~np.isfinite(native).all(axis=-1)
        safe = np.where(invalid[..., None], 0.0, native)
        mean_failures = np.zeros((size, len(plan.cycles)), dtype=bool)
        try:
            means, weights = plan.average(safe)
        except ScanMeanError:
            # Invalid weights/configuration still raise their original errors;
            # only numerical scan-mean failures are stochastic rejections.
            # Rare averaging overflow: isolate the failed draw/cycle,
            # retaining all unaffected draws, rather than dropping a batch.
            means = np.zeros((size, len(plan.cycles), 4, 4), dtype=complex)
            weights = np.empty((len(plan.cycles), 4, 4), dtype=float)
            for k, cycle in enumerate(plan.cycles):
                _, weights[k] = cycle.average(np.zeros_like(model))
                for j in range(size):
                    try:
                        means[j, k], _ = cycle.average(safe[j])
                    except ScanMeanError:
                        mean_failures[j, k] = True
        x, flag = _batched_closures(means, weights, max_condition)
        for k, cycle in enumerate(plan.cycles):
            dependent = [i for indices in cycle.row_indices for i in indices]
            bad = np.any(invalid[:, dependent], axis=-1) | mean_failures[:, k]
            x[bad, k] = complex(np.nan, np.nan)
            flag[bad, k] = REJECTED_NUMERIC
        samples[start:start+size] = x
        status[start:start+size] = flag
    return ThermalClosureDraws(plan, seed, float(max_condition), samples, status)
