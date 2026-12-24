"""Hit-map caching and W-stat optimization for the MCG–6-30-15 fit.

Ray tracing is decoupled from ``(q, Γ, K_cont, K_line, ...)``: M5.1
equatorial hit maps ``(r, g_inf, mu_em)`` are precomputed and cached on an
``(a_*, θ_o)`` grid, the emissivity index ``q`` re-weights the cached maps
directly, and the continuous parameters are optimized in the inner loop
through the M6.2 forward-folding layer.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from simularity.bl.observer.observer import Event
from simularity.ks.backend import BACKEND_CPP, default_workers
from simularity.ks.camera import CartesianObserver
from simularity.disc.disc import ThinDisc
from simularity.disc.observables import DiscHitMap, trace_disc_image
from simularity.xmm.response import EpicPn
from simularity.xmm.source import SourceModel, SourceParameters

_DEFAULT_CACHE = Path("data") / "hitmap_cache"


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("fit parameters must be finite")


class HitMapCache:
    """Precomputed equatorial hit maps on an ``(a_*, θ_o)`` grid.

    Maps are traced once with the given camera geometry and stored as
    ``.npz`` archives under ``cache_dir`` (kept out of git). The field of
    view is set by ``half_width`` in impact-parameter units of ``M`` so
    the disc stays full-frame at any camera radius.
    """

    def __init__(
        self,
        cache_dir=None,
        *,
        r_o: float = 100.0,
        size: int = 40,
        half_width: float = 25.0,
        r_out: float = 20.0,
        backend: str = BACKEND_CPP,
        rtol: float = 1.0e-10,
        atol: float = 1.0e-12,
        workers: int | None = None,
    ):
        _finite(r_o, half_width, r_out, rtol, atol)
        if size < 1:
            raise ValueError("size must be positive")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else _DEFAULT_CACHE
        self.r_o = float(r_o)
        self.size = int(size)
        self.half_width = float(half_width)
        self.r_out = float(r_out)
        self.backend = backend
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.workers = workers
        self._memory: dict[tuple[float, float], DiscHitMap] = {}

    @property
    def fov(self) -> float:
        """Pinhole field of view covering ``half_width`` at ``r_o``."""
        return 2.0 * math.atan(self.half_width / self.r_o)

    def _key(self, a_star: float, theta_deg: float) -> tuple[float, float]:
        return (round(float(a_star), 6), round(float(theta_deg), 6))

    def _path(self, a_star: float, theta_deg: float) -> Path:
        signature = hashlib.sha256(
            json.dumps(
                {
                    "a_star": self._key(a_star, theta_deg)[0],
                    "theta": self._key(a_star, theta_deg)[1],
                    "r_o": self.r_o,
                    "size": self.size,
                    "half_width": self.half_width,
                    "r_out": self.r_out,
                    "rtol": self.rtol,
                    "atol": self.atol,
                    "schema": 1,
                },
                sort_keys=True,
            ).encode()
        ).hexdigest()[:16]
        return self.cache_dir / f"hitmap_{signature}.npz"

    def get(self, a_star: float, theta_deg: float) -> DiscHitMap:
        """Return the cached hit map, tracing and storing it on first use."""
        key = self._key(a_star, theta_deg)
        if key in self._memory:
            return self._memory[key]
        path = self._path(*key)
        if path.exists():
            archive = np.load(path)
            hit_map = DiscHitMap(
                hit=archive["hit"],
                r=archive["r"],
                phi=archive["phi"],
                g=archive["g"],
                mu_em=archive["mu_em"],
                order=archive["order"],
                x=archive["x"],
                y=archive["y"],
                delta_omega=archive["delta_omega"],
                fov=float(archive["fov"]),
                g_inf=archive["g_inf"],
                camera_radius=float(archive["camera_radius"]),
            )
        else:
            event = Event(1.0, key[0], self.r_o, math.radians(key[1]), 0.0)
            camera = CartesianObserver.from_bl(event, "static")
            disc = ThinDisc(1.0, key[0], self.r_out)
            hit_map = trace_disc_image(
                camera,
                disc,
                self.size,
                self.size,
                self.fov,
                rtol=self.rtol,
                atol=self.atol,
                backend=self.backend,
                workers=default_workers(self.workers),
            )
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                path,
                hit=hit_map.hit,
                r=hit_map.r,
                phi=hit_map.phi,
                g=hit_map.g,
                mu_em=hit_map.mu_em,
                order=hit_map.order,
                x=hit_map.x,
                y=hit_map.y,
                delta_omega=hit_map.delta_omega,
                fov=hit_map.fov,
                g_inf=hit_map.g_inf,
                camera_radius=hit_map.camera_radius,
            )
        self._memory[key] = hit_map
        return hit_map


# Inner-loop parameter vector: (q, log10 k_line, gamma, log10 k_cont,
# log10 n_h, log10 k_narrow, log10 n_h_pc, f_cover). Logarithms keep the
# normalizations positive; fixed components are dropped from the vector.
def _pack(params: SourceParameters, free: tuple[str, ...]) -> np.ndarray:
    values = []
    for name in free:
        value = getattr(params, name)
        if name in ("k_line", "k_cont", "k_narrow", "n_h", "n_h_pc"):
            value = math.log10(max(value, 1.0e-30))
        values.append(value)
    return np.asarray(values, dtype=float)


def _unpack(vector, free: tuple[str, ...], base: SourceParameters) -> SourceParameters:
    updates = {}
    for name, value in zip(free, vector):
        if name in ("k_line", "k_cont", "k_narrow", "n_h", "n_h_pc"):
            value = 10.0 ** float(value)
        updates[name] = float(value)
    return SourceParameters(**{**params_as_dict(base), **updates})


def params_as_dict(params: SourceParameters) -> dict:
    return {
        "q": params.q,
        "k_line": params.k_line,
        "gamma": params.gamma,
        "k_cont": params.k_cont,
        "n_h": params.n_h,
        "k_narrow": params.k_narrow,
        "sigma_narrow": params.sigma_narrow,
        "n_h_pc": params.n_h_pc,
        "f_cover": params.f_cover,
    }


DEFAULT_BOUNDS = {
    "q": (1.0, 6.0),
    "k_line": (-8.0, -1.0),
    "gamma": (1.0, 3.0),
    "k_cont": (-6.0, 1.0),
    "n_h": (18.0, 24.0),
    "k_narrow": (-8.0, -1.0),
    "n_h_pc": (18.0, 26.0),
    "f_cover": (0.0, 1.0),
}


@dataclass(frozen=True)
class FitResult:
    """Best-fit parameters, statistic and approximate covariances."""

    params: SourceParameters
    wstat: float
    n_channels: int
    n_free: int
    errors: dict
    success: bool
    n_eval: int
    mask_checksum: str

    @property
    def dof(self) -> int:
        return self.n_channels - self.n_free

    @property
    def reduced_wstat(self) -> float:
        return self.wstat / max(self.dof, 1)


def _mask_checksum(mask: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(mask, dtype=bool).tobytes()).hexdigest()[:16]


def fit_source(
    model: SourceModel,
    epic: EpicPn,
    initial: SourceParameters,
    *,
    free: tuple[str, ...] = ("q", "k_line", "gamma", "k_cont", "k_narrow"),
    mask=None,
    response_matrix=None,
    bounds: dict | None = None,
) -> FitResult:
    """Minimize the W-stat of a source model against EPIC-pn data.

    The objective forward-folds the binned model through the ARF/RMF on
    every evaluation. Normalizations are fitted in ``log10`` so they stay
    positive. Errors come from the inverse numerical Hessian of the
    W-stat at the minimum (``cov ≈ 2 H^{-1}`` for a ``-2 ln L`` metric).
    """
    mask = epic.mask if mask is None else np.asarray(mask, dtype=bool)
    matrix = epic.response_matrix() if response_matrix is None else response_matrix
    bounds = DEFAULT_BOUNDS if bounds is None else bounds
    for name in free:
        if name not in bounds:
            raise ValueError(f"no default bounds for free parameter {name!r}")
    edges = epic.energy_edges

    def objective(vector) -> float:
        params = _unpack(vector, free, initial)
        folded = epic.fold(model.binned_photon_flux(edges, params), matrix)
        return epic.wstat(folded, mask)

    x0 = _pack(initial, free)
    lower = [bounds[name][0] for name in free]
    upper = [bounds[name][1] for name in free]
    for value, lo, hi in zip(x0, lower, upper):
        if not lo <= value <= hi:
            raise ValueError("initial parameters must lie inside the bounds")
    result = minimize(
        objective,
        x0,
        method="L-BFGS-B",
        bounds=list(zip(lower, upper)),
        options={"maxiter": 500, "ftol": 1.0e-6, "gtol": 1.0e-5},
    )
    best = _unpack(result.x, free, initial)
    errors = _hessian_errors(objective, result.x, free)
    return FitResult(
        params=best,
        wstat=float(result.fun),
        n_channels=int(np.count_nonzero(mask)),
        n_free=len(free),
        errors=errors,
        success=bool(result.success),
        n_eval=int(result.nfev),
        mask_checksum=_mask_checksum(mask),
    )


def _hessian_errors(objective, x: np.ndarray, free: tuple[str, ...]) -> dict:
    """Diagonal ``1σ`` errors from a central-difference Hessian of ``W``."""
    n = x.size
    hessian = np.empty((n, n), dtype=float)
    steps = np.array([max(1.0e-3, 1.0e-3 * abs(v)) for v in x])
    f0 = objective(x)
    f_plus = np.empty(n)
    f_minus = np.empty(n)
    for i in range(n):
        step = np.zeros(n)
        step[i] = steps[i]
        f_plus[i] = objective(x + step)
        f_minus[i] = objective(x - step)
        hessian[i, i] = (f_plus[i] - 2.0 * f0 + f_minus[i]) / steps[i] ** 2
    for i in range(n):
        for j in range(i + 1, n):
            step_i = np.zeros(n)
            step_j = np.zeros(n)
            step_i[i] = steps[i]
            step_j[j] = steps[j]
            fpp = objective(x + step_i + step_j)
            fpm = objective(x + step_i - step_j)
            fmp = objective(x - step_i + step_j)
            fmm = objective(x - step_i - step_j)
            hessian[i, j] = hessian[j, i] = (fpp - fpm - fmp + fmm) / (4.0 * steps[i] * steps[j])
    try:
        covariance = 2.0 * np.linalg.inv(hessian)
        variances = np.diag(covariance)
    except np.linalg.LinAlgError:
        variances = np.full(n, np.nan)
    errors = {}
    for name, variance in zip(free, variances):
        errors[name] = float(math.sqrt(variance)) if variance > 0.0 else float("nan")
    return errors
