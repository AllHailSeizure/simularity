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
from simularity.ks.backend import BACKEND_CPP, default_workers, require_backend
from simularity.ks.camera import CartesianObserver
from simularity.disc.disc import ThinDisc
from simularity.disc.observables import DiscHitMap, require_resolved_hit_map, trace_disc_image
from simularity.xmm.response import EpicPn
from simularity.xmm.source import SourceModel, SourceParameters

_DEFAULT_CACHE = Path("data") / "hitmap_cache"

# Persistent hit-map identity. Bump ``HITMAP_TRACER_VERSION`` whenever the
# tracer, stored hit-map fields, or XMM geometry conventions change in a
# way that would make an older archive numerically incompatible. Version
# ``xmm-hitmap-3`` invalidates maps written before the Wave 1 geodesic /
# disc updates and the Wave 2 ``g_inf`` / geometric-mass fields.
HITMAP_CACHE_SCHEMA = 4
HITMAP_TRACER_VERSION = "xmm-hitmap-4"

# Parameters fitted in log10 space (normalizations and columns); their
# Hessian errors are in dex, not linear units.
LOG10_PARAMS = ("k_line", "k_cont", "k_narrow", "n_h", "n_h_pc")


def _float_token(value: float) -> str:
    """Lossless IEEE-754 identity token for a finite float."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("cache identity requires finite floats")
    return value.hex()


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("fit parameters must be finite")


class HitMapCache:
    """Precomputed equatorial hit maps on an ``(a_*, θ_o)`` grid.

    Maps are traced once with the given camera geometry and stored as
    ``.npz`` archives under ``cache_dir`` (kept out of git). The field of
    view is set by ``half_width`` in impact-parameter units of ``M`` so
    the disc stays full-frame at any camera radius.

    Cache identity is lossless in the requested spin and inclination
    (IEEE-754 hex tokens) and includes the tracer backend, solver
    tolerances, pixel shift, schema and ``HITMAP_TRACER_VERSION``. The
    requested geometry is passed unchanged to the tracer.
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
        pixel_shift: tuple[float, float] = (0.0, 0.0),
        tracer_version: str | None = None,
    ):
        _finite(r_o, half_width, r_out, rtol, atol, pixel_shift[0], pixel_shift[1])
        if size < 1:
            raise ValueError("size must be positive")
        self.cache_dir = Path(cache_dir) if cache_dir is not None else _DEFAULT_CACHE
        self.r_o = float(r_o)
        self.size = int(size)
        self.half_width = float(half_width)
        self.r_out = float(r_out)
        self.backend = require_backend(backend)
        from simularity.ks.backend import native_engine_provenance
        from simularity.ks.render import _native_engine_identity
        self.engine = native_engine_provenance()
        self.native_binary = _native_engine_identity()
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.workers = workers
        self.pixel_shift = (float(pixel_shift[0]), float(pixel_shift[1]))
        self.tracer_version = (
            HITMAP_TRACER_VERSION if tracer_version is None else str(tracer_version)
        )
        if not self.tracer_version:
            raise ValueError("tracer_version must be a non-empty string")
        self._memory: dict[tuple[str, str], DiscHitMap] = {}

    @property
    def fov(self) -> float:
        """Pinhole field of view covering ``half_width`` at ``r_o``."""
        return 2.0 * math.atan(self.half_width / self.r_o)

    @property
    def pixel_spacing_m(self) -> float:
        """Projected impact-parameter pixel spacing ``2 * half_width / size``."""
        return 2.0 * self.half_width / float(self.size)

    def _key(self, a_star: float, theta_deg: float) -> tuple[str, str]:
        _finite(a_star, theta_deg)
        return (_float_token(a_star), _float_token(theta_deg))

    def _identity(self, a_star: float, theta_deg: float) -> dict:
        key = self._key(a_star, theta_deg)
        return {
            "a_star": key[0],
            "theta": key[1],
            "r_o": _float_token(self.r_o),
            "size": self.size,
            "half_width": _float_token(self.half_width),
            "r_out": _float_token(self.r_out),
            "rtol": _float_token(self.rtol),
            "atol": _float_token(self.atol),
            "backend": self.backend,
            "grite": self.engine,
            "native_binary": self.native_binary,
            "pixel_shift_x": _float_token(self.pixel_shift[0]),
            "pixel_shift_y": _float_token(self.pixel_shift[1]),
            "tracer_version": self.tracer_version,
            "schema": HITMAP_CACHE_SCHEMA,
        }

    def _path(self, a_star: float, theta_deg: float) -> Path:
        signature = hashlib.sha256(
            json.dumps(self._identity(a_star, theta_deg), sort_keys=True).encode()
        ).hexdigest()[:20]
        return self.cache_dir / f"hitmap_{signature}.npz"

    def get(self, a_star: float, theta_deg: float) -> DiscHitMap:
        """Return the cached hit map, tracing and storing it on first use."""
        a_star = float(a_star)
        theta_deg = float(theta_deg)
        key = self._key(a_star, theta_deg)
        if key in self._memory:
            return self._memory[key]
        path = self._path(a_star, theta_deg)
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
                status=np.asarray(archive["status"]) if "status" in archive.files else None,
                geometric_mass=(
                    float(archive["geometric_mass"])
                    if "geometric_mass" in archive.files
                    else 1.0
                ),
            )
            require_resolved_hit_map(hit_map)
        else:
            event = Event(1.0, a_star, self.r_o, math.radians(theta_deg), 0.0)
            camera = CartesianObserver.from_bl(event, "static")
            disc = ThinDisc(1.0, a_star, self.r_out)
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
                pixel_shift=self.pixel_shift,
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
                status=np.asarray(hit_map.status, dtype="U16"),
                geometric_mass=1.0 if hit_map.geometric_mass is None else float(hit_map.geometric_mass),
            )
        require_resolved_hit_map(hit_map)
        self._memory[key] = hit_map
        return hit_map


# Inner-loop parameter vector: (q, log10 k_line, gamma, log10 k_cont,
# log10 n_h, log10 k_narrow, log10 n_h_pc, f_cover). Logarithms keep the
# normalizations positive; fixed components are dropped from the vector.
def _pack(params: SourceParameters, free: tuple[str, ...]) -> np.ndarray:
    values = []
    for name in free:
        value = getattr(params, name)
        if name in LOG10_PARAMS:
            value = math.log10(max(value, 1.0e-30))
        values.append(value)
    return np.asarray(values, dtype=float)


def _unpack(vector, free: tuple[str, ...], base: SourceParameters) -> SourceParameters:
    updates = {}
    for name, value in zip(free, vector):
        if name in LOG10_PARAMS:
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

    @property
    def aic(self) -> float:
        return self.wstat + 2.0 * self.n_free


def fit_is_usable(fit: FitResult) -> bool:
    """Whether a fit may enter winner or rival selection."""
    if not fit.success:
        return False
    if not math.isfinite(fit.wstat):
        return False
    values = (
        fit.params.q,
        fit.params.k_line,
        fit.params.gamma,
        fit.params.k_cont,
        fit.params.n_h,
        fit.params.k_narrow,
        fit.params.sigma_narrow,
        fit.params.n_h_pc,
        fit.params.f_cover,
    )
    return all(math.isfinite(value) for value in values)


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
    errors = _hessian_errors(objective, result.x, free, bounds=list(zip(lower, upper)))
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


def _hessian_errors(objective, x: np.ndarray, free: tuple[str, ...], bounds=None) -> dict:
    """Diagonal ``1σ`` errors from a finite-difference Hessian of ``W``.

    Bound-aware: a parameter sitting on (or within one step of) a fit
    bound uses a one-sided stencil, so no objective evaluation leaves the
    parameter domain — e.g. ``f_cover`` below 0 or above 1 raises in
    ``partial_covering_transmission``. A non-positive curvature still
    reports ``NaN``.
    """
    n = x.size
    if bounds is None:
        bounds = [(-math.inf, math.inf)] * n
    hessian = np.empty((n, n), dtype=float)
    steps = np.array([max(1.0e-3, 1.0e-3 * abs(v)) for v in x])
    for i, (lo, hi) in enumerate(bounds):
        if math.isfinite(lo) and math.isfinite(hi):
            # One-sided stencils reach 2h into the interval.
            steps[i] = min(steps[i], 0.25 * (hi - lo))
    # Stencil direction per parameter: 0 central, +1 forward, -1 backward.
    direction = np.zeros(n, dtype=int)
    for i in range(n):
        lo, hi = bounds[i]
        if x[i] - steps[i] < lo:
            direction[i] = 1
        elif x[i] + steps[i] > hi:
            direction[i] = -1
    f0 = objective(x)

    def at(i: int, di: float, j: int | None = None, dj: float = 0.0) -> float:
        point = x.copy()
        point[i] += di
        if j is not None:
            point[j] += dj
        return objective(point)

    for i in range(n):
        h = steps[i]
        if direction[i] == 0:
            hessian[i, i] = (at(i, h) - 2.0 * f0 + at(i, -h)) / h**2
        elif direction[i] == 1:
            hessian[i, i] = (at(i, 2.0 * h) - 2.0 * at(i, h) + f0) / h**2
        else:
            hessian[i, i] = (f0 - 2.0 * at(i, -h) + at(i, -2.0 * h)) / h**2
    for i in range(n):
        for j in range(i + 1, n):
            h_i, h_j = steps[i], steps[j]
            if direction[i] == 0 and direction[j] == 0:
                value = (
                    at(i, h_i, j, h_j) - at(i, h_i, j, -h_j) - at(i, -h_i, j, h_j) + at(i, -h_i, j, -h_j)
                ) / (4.0 * h_i * h_j)
            elif direction[i] == 0:
                s = float(direction[j])
                value = (
                    at(i, h_i, j, s * h_j) - at(i, -h_i, j, s * h_j) - at(i, h_i) + at(i, -h_i)
                ) / (2.0 * h_i * s * h_j)
            elif direction[j] == 0:
                s = float(direction[i])
                value = (
                    at(i, s * h_i, j, h_j) - at(i, s * h_i, j, -h_j) - at(j, h_j) + at(j, -h_j)
                ) / (2.0 * s * h_i * h_j)
            else:
                s_i, s_j = float(direction[i]), float(direction[j])
                value = (
                    at(i, s_i * h_i, j, s_j * h_j) - at(i, s_i * h_i) - at(j, s_j * h_j) + f0
                ) / (s_i * s_j * h_i * h_j)
            hessian[i, j] = hessian[j, i] = value
    try:
        covariance = 2.0 * np.linalg.inv(hessian)
        variances = np.diag(covariance)
    except np.linalg.LinAlgError:
        variances = np.full(n, np.nan)
    errors = {}
    for name, variance in zip(free, variances):
        errors[name] = float(math.sqrt(variance)) if variance > 0.0 else float("nan")
    return errors
