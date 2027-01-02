"""Conditional amplitude/closure likelihood for calibrated Stokes I VLBI.

For independent circular Gaussian thermal noise in the complex visibility,
the amplitude is Rice-distributed. Conditional on the observed amplitude,
the baseline phase residual has a von Mises distribution with concentration
A_obs A_model / sigma**2. Station phase gains cancel in closure. Select
edge-disjoint triangles at each exact timestamp: their conditional phase
errors are independent under this baseline-noise model, even when triangles
share stations. The amplitude and conditional phase terms factor the joint
density, rather than counting amplitudes twice.

No claim of independent scans is made. Calibration covariance across
timestamps is not represented by these CSVs; quantify sensitivity to the
noise assumptions and use whole-session validation.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import itertools
import math
from typing import Mapping

import numpy as np
from scipy.special import i0e, logsumexp

from simularity.instruments.eht.data import VisibilityTable
from simularity.instruments.eht.diagnostics import is_intra_site
from simularity.instruments.eht.closure import wrap_phase


def rice_log_kernel(observed, predicted, sigma):
    """Log Rice density minus the data-only log(observed) term.

    This kernel is finite at zero measured amplitude (density itself is
    then zero); differences are valid likelihood ratios on fixed data.
    sigma is the standard deviation of either complex quadrature, in Jy.
    """
    a, m, s = np.broadcast_arrays(np.asarray(observed, float),
                                  np.asarray(predicted, float),
                                  np.asarray(sigma, float))
    if (not np.all(np.isfinite(a)) or not np.all(np.isfinite(m))
            or not np.all(np.isfinite(s)) or np.any(a < 0)
            or np.any(m < 0) or np.any(s <= 0)):
        raise ValueError("Rice amplitudes must be finite and nonnegative; sigma positive")
    k = (a / s) * (m / s)
    if not np.all(np.isfinite(k)):
        raise ValueError("Rice concentration overflow")
    return -2 * np.log(s) - 0.5 * ((a - m) / s)**2 + np.log(i0e(k))


def _log_closure_grid(delta, k, nodes):
    # Pair the larger concentrations analytically, integrating over the
    # smallest. I0(sqrt(k1^2+k2^2+2*k1*k2*cos(delta-t))) is the exact
    # convolution of the two exponentials before normalization.
    k0, k1, k2 = k.T[:, :, None]
    t = np.arange(nodes, dtype=float)[None, :] * (2 * np.pi / nodes) - np.pi
    half = 0.5 * (delta[:, None] - t)
    radius = np.hypot(k1 - k2, 2 * np.sqrt(k1 * k2) * np.cos(half))
    # Stable radius-(k1+k2), including the near-aligned limit.
    delta_radius = -4*k1*k2*np.sin(half)**2 / (radius + k1 + k2)
    integrand = -2*k0*np.sin(t/2)**2 + delta_radius + np.log(i0e(radius))
    return (logsumexp(integrand, axis=1) - math.log(nodes) - math.log(2*np.pi)
            - np.sum(np.log(i0e(k)), axis=1))


def conditional_closure_logpdf(residual_rad, concentrations, *, atol=1e-8,
                               max_nodes=65536):
    """Normalized circular density for the sum of three conditional phases.

    Convolution is evaluated in log space by analytic integration of two
    von Mises factors and adaptive periodic quadrature of the third. A
    zero concentration gives an exactly uniform closure, including model
    visibility nulls. All three factors are symmetric, so orientation
    changes their means but not the residual density.
    """
    residual = np.asarray(residual_rad, float)
    k = np.asarray(concentrations, float)
    if k.shape != residual.shape + (3,):
        raise ValueError("three concentrations required per closure residual")
    if (not np.all(np.isfinite(residual)) or not np.all(np.isfinite(k))
            or np.any(k < 0) or not math.isfinite(atol) or atol <= 0
            or max_nodes < 256 or max_nodes & (max_nodes - 1)):
        raise ValueError("invalid circular quadrature inputs")
    flat = np.asarray(wrap_phase(residual)).reshape(-1)
    flat_k = np.sort(k.reshape(-1, 3), axis=1)
    result = np.full(flat.size, -math.log(2*np.pi))
    use = np.flatnonzero(flat_k[:, 0] > 0)
    # Bucket by initial grid size so one high-S/N closure doesn't impose
    # its resolution on every weak closure. Two successive refinements
    # must agree; fail loudly rather than floor a small density.
    buckets = defaultdict(list)
    for idx in use:
        # The integral's peak width scales at worst with the middle and
        # smaller concentrations. The convergence check controls accuracy.
        requested = max(64, int(math.ceil(8 * math.sqrt(float(flat_k[idx, 0] + flat_k[idx, 1])))))
        nodes = 1 << (requested - 1).bit_length()
        nodes = min(nodes, max_nodes // 4)
        buckets[nodes].append(int(idx))
    for initial, indices in buckets.items():
        for start in range(0, len(indices), 64):
            active = np.asarray(indices[start:start+64], dtype=int)
            nodes = initial
            previous = _log_closure_grid(flat[active], flat_k[active], nodes)
            consecutive = np.zeros(active.size, dtype=int)
            while active.size:
                nodes *= 2
                current = _log_closure_grid(flat[active], flat_k[active], nodes)
                consecutive = np.where(np.abs(current-previous) <= atol, consecutive+1, 0)
                done = consecutive >= 2
                result[active[done]] = current[done]
                if np.all(done):
                    break
                if nodes >= max_nodes:
                    raise RuntimeError("closure circular quadrature did not converge")
                active = active[~done]
                previous = current[~done]
                consecutive = consecutive[~done]
    return result.reshape(residual.shape)


def closure_gaussian_quadratic(residual, design, baseline_variance):
    """Local unwrapped high-S/N covariance diagnostic, not the fit objective."""
    d = np.asarray(design, float)
    r = np.asarray(residual, float)
    var = np.asarray(baseline_variance, float)
    if (d.ndim != 2 or r.shape != (d.shape[0],) or var.shape != (d.shape[1],)
            or not all(np.all(np.isfinite(x)) for x in (d, r, var)) or np.any(var <= 0)):
        raise ValueError("invalid closure covariance inputs")
    weighted = d * np.sqrt(var)
    if np.linalg.matrix_rank(weighted) != d.shape[0]:
        raise ValueError("closure design must have independent rows")
    covariance = weighted @ weighted.T
    try:
        white = np.linalg.solve(np.linalg.cholesky(covariance), r)
    except np.linalg.LinAlgError as exc:
        raise ValueError("closure design must have independent rows") from exc
    return float(white @ white)


@dataclass(frozen=True)
class LikelihoodResult:
    amplitude_nll: float
    closure_nll: float
    gain_prior_nll: float
    amplitudes: int
    closures: int
    excluded_intra_site: int
    available_inter_site_triangles: int

    @property
    def nll(self):
        return self.amplitude_nll + self.closure_nll + self.gain_prior_nll


class ConditionalEHTLikelihood:
    """One observing product; pre-select an edge-disjoint closure subset.

    The compact-source fit excludes intra-site amplitudes and triangles
    containing intra-site baselines. At each exact timestamp sort triangles
    by descending minimum measured S/N, then canonical station IDs; greedily
    choose those with no repeated baseline. Selection is frozen from
    measured amplitudes only, independent of model parameters. The conditional
    phase factors remain statistically valid under this selection.

    Gain parameters are log amplitude gains, with explicitly supplied
    zero-mean normal prior widths (per station in this product). Unspecified
    gains are fixed at one. A fractional isotropic systematic noise floor
    may be provided as a sensitivity assumption, not measured covariance.
    """
    def __init__(self, table: VisibilityTable, *, fractional_systematic: float,
                 log_gain_sigma: Mapping[str, float] | None = None):
        if not math.isfinite(fractional_systematic) or fractional_systematic < 0:
            raise ValueError("fractional systematic must be finite and nonnegative")
        self.fractional_systematic = fractional_systematic
        self.records = tuple(table.records)
        self.observed = np.array([r.amplitude_jy for r in self.records])
        self.sigma = np.array([r.sigma_jy for r in self.records])
        self.phase = np.deg2rad([r.phase_deg for r in self.records])
        self.u = np.array([r.u_lambda for r in self.records])
        self.v = np.array([r.v_lambda for r in self.records])
        if (not self.records or not all(np.all(np.isfinite(a)) for a in
                (self.observed, self.sigma, self.phase, self.u, self.v))
                or np.any(self.observed < 0) or np.any(self.sigma <= 0)):
            raise ValueError("invalid visibility observations")
        self.include = np.array([not is_intra_site(r) for r in self.records])
        if not np.any(self.include):
            raise ValueError("no inter-site baselines")
        self.log_gain_sigma = dict(log_gain_sigma or {})
        if (set(self.log_gain_sigma) - set(table.stations)
                or any(not math.isfinite(s) or s <= 0 for s in self.log_gain_sigma.values())):
            raise ValueError("unknown station or invalid log-gain prior")
        grouped = defaultdict(dict)
        seen = set()
        for i, r in enumerate(self.records):
            if r.station_1 == r.station_2:
                raise ValueError("autocorrelation is not a visibility baseline")
            pair = tuple(sorted((r.station_1, r.station_2)))
            # Numeric timestamps are canonicalized by the reader; use
            # absolute UTC where available, otherwise preserve fixture key.
            timestamp = r.utc_datetime if r.mjd_anchor is not None else r.time_utc
            key = (timestamp, pair)
            if key in seen:
                raise ValueError("duplicate baseline at an exact timestamp")
            seen.add(key)
            if self.include[i]:
                sign = 1 if pair[0] == r.station_1 else -1
                grouped[timestamp][pair] = (i, sign)
        indices, signs = [], []
        self.available_triangles = 0
        for pairs in grouped.values():
            stations = sorted({s for p in pairs for s in p})
            candidates = []
            for a, b, c in itertools.combinations(stations, 3):
                edges = ((a,b),(b,c),(a,c))
                if not all(edge in pairs for edge in edges):
                    continue
                rows = [pairs[edge] for edge in edges]
                ids = tuple(i for i, _ in rows)
                factors = (rows[0][1], rows[1][1], -rows[2][1])
                score = min(self.observed[i]/self.sigma[i] for i in ids)
                candidates.append((-score, (a,b,c), ids, factors))
            self.available_triangles += len(candidates)
            used = set()
            for _, _, ids, factors in sorted(candidates):
                if used.intersection(ids):
                    continue
                indices.append(ids)
                signs.append(factors)
                used.update(ids)
        self.triangle_indices = np.asarray(indices, dtype=int).reshape(-1,3)
        self.triangle_signs = np.asarray(signs, dtype=float).reshape(-1,3)

    def evaluate(self, model_visibilities, *, log_gains: Mapping[str,float] | None = None):
        model = np.asarray(model_visibilities, complex)
        if model.shape != self.observed.shape or not np.all(np.isfinite(model)):
            raise ValueError("one finite complex model visibility per observed row required")
        log_gains = dict(log_gains or {})
        if set(log_gains) - set(self.log_gain_sigma) or any(
                not math.isfinite(x) for x in log_gains.values()):
            raise ValueError("unknown, unprioritized or nonfinite gain")
        gain = np.exp([log_gains.get(r.station_1,0.) + log_gains.get(r.station_2,0.)
                       for r in self.records])
        if not np.all(np.isfinite(gain)) or np.any(gain <= 0):
            raise ValueError("gain overflow or underflow")
        amplitude = np.abs(model) * gain
        sigma = np.hypot(self.sigma, self.fractional_systematic * amplitude)
        mask = self.include
        amplitude_nll = -float(np.sum(rice_log_kernel(self.observed[mask],
                                                     amplitude[mask], sigma[mask])))
        inds = self.triangle_indices
        residual = np.sum((self.phase[inds]-np.angle(model[inds]))*self.triangle_signs, axis=1)
        k = (self.observed[inds]/sigma[inds])*(amplitude[inds]/sigma[inds])
        closure_nll = -float(np.sum(conditional_closure_logpdf(residual, k)))
        prior = .5*sum((log_gains.get(station,0.)/width)**2
                        for station,width in self.log_gain_sigma.items())
        return LikelihoodResult(amplitude_nll, closure_nll, prior, int(mask.sum()),
                                len(inds), len(mask)-int(mask.sum()), self.available_triangles)


def conditional_nll_error_bound(likelihood: ConditionalEHTLikelihood,
                                model_visibilities, absolute_error_jy, *,
                                log_gains: Mapping[str, float] | None = None) -> float:
    """Conditional sufficient error budget for the continuous fit likelihood.

    Supply a separately established absolute complex-visibility error radius
    in Jy for *each* observed row, before the fixed amplitude gains. A
    coarse/fine difference, RMS error, or image flux difference is not such
    a certificate. Both models use the same fixed gains, selected closure
    triangles, observed data, and fractional systematic. No phase error
    division by a visibility amplitude is required, even at a model null.

    The analytic bound is obtained before marginalizing the unobserved
    baseline phases. This routine evaluates that bound in ordinary floating
    point; it does not certify rounding or closure quadrature error, and is
    not a substitute for independent numerical convergence.
    """
    model = np.asarray(model_visibilities, complex)
    error = np.asarray(absolute_error_jy, float)
    if (model.shape != likelihood.observed.shape or error.shape != model.shape
            or not np.all(np.isfinite(model)) or not np.all(np.isfinite(error))
            or np.any(error < 0)):
        raise ValueError("one finite model and nonnegative error radius per row required")
    gains = dict(log_gains or {})
    if set(gains) - set(likelihood.log_gain_sigma) or any(
            not math.isfinite(x) for x in gains.values()):
        raise ValueError("unknown, unprioritized or nonfinite gain")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            gain = np.exp([gains.get(r.station_1, 0.) + gains.get(r.station_2, 0.)
                           for r in likelihood.records])
            if not np.all(np.isfinite(gain)) or np.any(gain <= 0):
                raise ValueError("gain overflow or underflow")
            # Intra-site rows have no amplitude or closure term. Selected
            # triangles are edge-disjoint, so count each remaining row once.
            mask = likelihood.include
            a = likelihood.observed[mask]
            m = np.abs(model[mask]) * gain[mask]
            d = error[mask] * gain[mask]
            if np.any((error[mask] > 0) & (d == 0)):
                raise ValueError("visibility error radius underflow")
            f = likelihood.fractional_systematic
            s = np.hypot(likelihood.sigma[mask], f * m)
            s_min = np.hypot(likelihood.sigma[mask], f * np.maximum(0., m-d))
            # For |v'-v|<=d, the difference of the variances is at most
            # f² d(2m+d). Dividing by the minimum possible variance gives
            # a bound on their relative change without subtracting them.
            variance_ratio = (f * d / s_min) * (f * (2*m+d) / s_min)
            residual = (a + m) / s_min
            perturbation = d / s_min
            # For every complex datum z of observed amplitude a:
            # | |z-v'|² - |z-v|² | <= d(2(a+m)+d).
            # Bound the normalization, residual change and inverse-variance
            # change separately. Positive integration over unknown phases
            # preserves the pointwise log-density-ratio bound. The fixed
            # gain prior cancels; there is no second amplitude count.
            row = (np.log1p(variance_ratio)
                   + .5 * perturbation * (2*residual + perturbation)
                   + .5 * ((a+m)/s)**2 * variance_ratio)
            if not np.all(np.isfinite(row)) or np.any((d > 0) & (row <= 0)):
                raise ValueError("numerical error bound outside representable range")
            total = math.fsum(row)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("numerical error bound outside representable range") from exc
    return total
