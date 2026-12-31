"""Signed polarized Fourier samples and calibration-invariant diagnostics.

Sky basis: positive Q along North/South, positive U at +45 degrees East of
North, V=(RR-LL)/2 under the convention I=(RR+LL)/2. Fourier transform uses the
existing EHT East/North, negative-exponent sampler. GRITE outputs must be
converted into this sky basis explicitly before passing them here. In particular,
a signed transport-basis assertion is not established by these instrument tests.

The circular coherency and closure trace conventions follow Broderick & Pesce
(2020), https://arxiv.org/abs/2010.00612, equations 6--8 and 12. Closure traces
are diagnostics, not additional independent data or an absolute EVPA estimator.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from simularity.instruments.eht.visibility import ImageGrid, sample_separable_visibility


def _four(values):
    result = np.asarray(values, dtype=np.complex128)
    if result.ndim < 1 or result.shape[-1] != 4 or not np.all(np.isfinite(result)):
        raise ValueError("expected finite complex array with four components on the last axis")
    return result


def stokes_to_circular(stokes):
    """I,Q,U,V Fourier samples -> RR,LL,RL,LR (native UVFITS hand order)."""
    i, q, u, v = np.moveaxis(_four(stokes), -1, 0)
    return np.stack((i+v, i-v, q+1j*u, q-1j*u), axis=-1)


def circular_to_stokes(hands):
    """Complex visibilities, not real pixel values. No missing-hand inference."""
    rr, ll, rl, lr = np.moveaxis(_four(hands), -1, 0)
    return np.stack(((rr+ll)/2, (rl+lr)/2, (rl-lr)/(2j), (rr-ll)/2), axis=-1)


def reverse_circular_baseline(hands, weights):
    """Reverse the baseline: Hermitian transpose, including the cross-hand flags.

    Caller also negates uvw and swaps station metadata. Nonpositive weights
    are kept unchanged as flags (except for the required RL/LR permutation).
    """
    values = _four(hands)
    w = np.asarray(weights, dtype=float)
    if w.shape != values.shape or not np.all(np.isfinite(w)):
        raise ValueError("expected matching finite per-hand weights")
    order = [0, 1, 3, 2]
    return values[..., order].conjugate(), w[..., order].copy()


def grite_static_screen_to_north(stokes, alpha, beta):
    """Passive rotation of real native GRITE pixel Stokes into projected North/East.

    Only the standard unrolled, inward static camera is covered: alpha and beta
    are the dimensionless pinhole coordinates, not angles in radians or sky
    coordinates (native +alpha is West, +beta is North). The caller must check
    the native output's declared basis and camera provenance before using this.
    GRITE seeds e1 by projecting the observer azimuthal axis and e2 = n × e1
    for the future photon n=(1,beta,-alpha)/h. Projected North is -e_theta
    perpendicular to n. Its angle relative to e1 is atan2(n_r,n_theta*n_phi).

    I and V do not change under this proper screen rotation. This does NOT
    calibrate a magnetic-field convention or certify the polarized transfer
    coefficients, and cannot be used for rolled/custom camera tetrads.
    """
    raw = np.asarray(stokes)
    if (raw.ndim < 1 or raw.shape[-1] != 4 or np.iscomplexobj(raw)
            or not np.isfinite(raw).all()):
        raise ValueError("expected finite real native Stokes pixels")
    a, b = np.asarray(alpha), np.asarray(beta)
    if (a.shape != raw.shape[:-1] or b.shape != a.shape
            or np.iscomplexobj(a) or np.iscomplexobj(b)
            or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("explicit finite native pinhole coordinates for each Stokes pixel required")
    h = np.hypot(np.hypot(1., a), b)
    if not np.isfinite(h).all():
        raise ValueError("invalid native screen normalization")
    nr, nt, nphi = 1./h, b/h, -a/h
    # Reject the projection degeneracies instead of assuming a different
    # fallback basis outside the explicitly supported static camera geometry.
    if np.any(np.square(nr)+np.square(nt) < 1e-16) or np.any(np.square(nr)+np.square(nphi) < 1e-16):
        raise ValueError("degenerate native or North sky projection")
    psi = np.arctan2(nr, nt*nphi)
    c, qsin = np.cos(2*psi), np.sin(2*psi)
    result = np.asarray(raw, dtype=float).copy()
    q, u = result[...,1].copy(), result[...,2].copy()
    result[...,1] = c*q+qsin*u
    result[...,2] = -qsin*q+c*u
    if not np.isfinite(result).all():
        raise ValueError("nonfinite rotated Stokes")
    return result


def sample_stokes_visibilities(grid: ImageGrid, q_jy, u_jy, v_jy, u_lambda, v_lambda,
                               *, position_angle_rad: float = 0.0):
    """Four signed complex DFTs of one co-registered Jy/pixel I,Q,U,V image.

    The input grid must be unrotated. A positive physical image rotation East
    of North rotates its coordinates and its polarization angle together:
    Q+iU -> exp(2i*PA)(Q+iU). Circular polarization is unchanged. No smoothing,
    normalization, clipping, or inferred polarization is applied.
    """
    if not math.isfinite(position_angle_rad) or grid.x_pix is not None or grid.y_pix is not None:
        raise ValueError("finite PA and an unrotated common sky grid required")
    maps = tuple(np.asarray(x) for x in (grid.flux_jy, q_jy, u_jy, v_jy))
    if any(np.iscomplexobj(x) or x.shape != maps[0].shape or not np.isfinite(x).all() for x in maps):
        raise ValueError("four finite real co-registered Stokes maps required")
    samples = np.stack([sample_separable_visibility(replace(grid, flux_jy=x), u_lambda, v_lambda,
                       position_angle_rad=position_angle_rad) for x in maps], axis=-1)
    c, s = math.cos(2*position_angle_rad), math.sin(2*position_angle_rad)
    q, u = samples[..., 1].copy(), samples[..., 2].copy()
    samples[..., 1] = c*q-s*u
    samples[..., 2] = s*q+c*u
    return samples


def _coherency(hands):
    rr, ll, rl, lr = _four(hands)
    return np.array([[rr, rl], [lr, ll]], dtype=np.complex128)


@dataclass(frozen=True)
class ClosureTraceDiagnostic:
    trace_abcd: complex
    trace_adcb: complex
    product: complex
    condition_numbers: tuple[float, float, float, float]


def closure_trace_product(ab, cb, cd, ad, *, weights, max_condition: float) -> ClosureTraceDiagnostic:
    """T_ABCD T_ADCB for one contemporaneous quadrangle of four baselines.

    Each vector is in native RR,LL,RL,LR order and each corresponding weight
    must be finite and positive. All four matrices are inverted in one of the
    two traces, so all must pass a caller-predeclared condition-number cap.
    No pseudoinverse or implicit hand imputation. The caller must align times,
    stations, frequency, flags and calibration stages. No uncertainty model is
    implied: both traces share the same noisy inputs and are correlated.
    """
    if not math.isfinite(max_condition) or max_condition < 1.0:
        raise ValueError("finite matrix condition-number cap >= 1 required")
    values = tuple(_four(x) for x in (ab, cb, cd, ad))
    w = np.asarray(weights, dtype=float)
    if any(x.shape != (4,) for x in values) or w.shape != (4, 4):
        raise ValueError("exactly four single-baseline four-hand vectors and weights required")
    if not np.isfinite(w).all() or np.any(w <= 0):
        raise ValueError("closure trace requires all four unflagged positive-weight hands per baseline")
    a, b, c, d = matrices = tuple(_coherency(x) for x in values)
    try:
        conditions = tuple(float(np.linalg.cond(x)) for x in matrices)
        if any(not math.isfinite(x) or x > max_condition for x in conditions):
            raise ValueError("singular or ill-conditioned closure trace matrix")
        # Right matrix division by solving transposed systems; not an inverse
        # approximation or an elementwise division.
        def trace(x, y, z, w):
            return complex(np.trace(np.linalg.solve(y.T, x.T).T @ np.linalg.solve(w.T, z.T).T)/2)
        t1, t2 = trace(a, b, c, d), trace(d, c, b, a)
    except np.linalg.LinAlgError as exc:
        raise ValueError("singular closure trace matrix") from exc
    product = t1*t2
    if not np.isfinite([t1, t2, product]).all():
        raise ValueError("nonfinite closure trace diagnostic")
    return ClosureTraceDiagnostic(t1, t2, product, conditions)
