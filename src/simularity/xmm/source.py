"""Astrophysical X-ray source model for the MCG–6-30-15 ``3.0–10.0 keV`` fit.

Components:

- Relativistic thin-disc Fe Kα line from M5 + M6.1: per-hit photons are
  binned exactly at their observed energy (never sampled at bin
  midpoints), with absorption applied per hit.
- Hard X-ray power-law continuum ``N_cont(E) = K E^{-Γ}`` with
  analytic unabsorbed bin integrals and absorbed quadrature split at edges.
- Neutral photoelectric absorption ``exp(-N_H σ(E))`` with the
  Morrison & McCammon (1983) cross-section on ``0.03–10 keV`` and a
  documented high-energy continuation above ``10 keV``.
- Optional narrow 6.4 keV Gaussian for the distant-torus core, so the
  broad-line parameters ``(a_*, θ_o, q)`` are not biased trying to absorb
  the narrow core; unabsorbed bins use the error function, absorbed bins
  integrate the energy-dependent transmission through the line.
- Optional partial-covering absorber ``(1 - f) + f exp(-N_H σ(E))`` for
  the absorption-vs-broadening degeneracy tests of M6.4.

Known limitation: this minimal continuum has no ``> 7 keV`` Compton
reflection hump or edge, so residual structure above ~7 keV is expected
and reported honestly rather than fitted away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import erf

from simularity.disc.observables import DiscHitMap
from simularity.xmm.units import FE_KA_REST_KEV, PhysicalBridge, _bin_delta_weights, _energy_edges

# Morrison & McCammon (1983, ApJ 270, 119) photoelectric cross-section
# polynomial ranges: σ(E) = (c0 + c1 E + c2 E^2) E^-3 × 1e-24 cm^2 per H
# atom, E in keV, valid 0.03–10 keV with cosmic abundances.
#
# The pinned EPIC-pn RMF for ObsID 0029740101 extends to 16.005 keV, and
# incident photons above 10 keV redistribute into the 3–10 keV detector
# mask. Energies above the MM83 table therefore cannot be treated as
# unabsorbed. Above 10 keV this module continues the last MM83 range
# (c0, c1, c2) = (701.2, 25.2, 0.0), which is the documented high-energy
# MM83 form σ(E) ∝ (c0 + c1 E) E^{-3}. The continuation matches the
# tabulated 10 keV value exactly. Compton scattering is neglected, as in
# the rest of this photoelectric model.
#
# Energies that are non-finite, non-positive, or below the 0.03 keV table
# minimum are rejected rather than silently assigned σ = 0.
_MM83_E_MIN_KEV = 0.030
_MM83_E_MAX_KEV = 10.000
_MM83_RANGES = (
    (0.030, 0.100, 17.3, 608.1, -215.0),
    (0.100, 0.284, 34.6, 267.9, -476.1),
    (0.284, 0.400, 78.1, 18.8, 4.3),
    (0.400, 0.532, 71.4, 66.8, -51.4),
    (0.532, 0.707, 95.5, 145.8, -61.1),
    (0.707, 0.867, 308.9, -380.6, 294.0),
    (0.867, 1.303, 120.6, 169.3, -47.7),
    (1.303, 1.840, 141.3, 146.8, -31.5),
    (1.840, 2.471, 202.7, 104.7, -17.0),
    (2.471, 3.210, 342.7, 18.7, 0.0),
    (3.210, 4.038, 352.2, 18.7, 0.0),
    (4.038, 7.111, 433.9, -2.4, 0.75),
    (7.111, 8.331, 629.0, 30.9, 0.0),
    (8.331, 10.000, 701.2, 25.2, 0.0),
)
_MM83_HIGH_C0 = 701.2
_MM83_HIGH_C1 = 25.2
_MM83_HIGH_C2 = 0.0

_GAUSS_LEGENDRE_X, _GAUSS_LEGENDRE_W = np.polynomial.legendre.leggauss(16)
_MM83_BOUNDARIES = np.array([row[1] for row in _MM83_RANGES])


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("source-model parameters must be finite")


def _mm83_polynomial(energy, c0: float, c1: float, c2: float) -> np.ndarray:
    return (c0 + c1 * energy + c2 * energy * energy) * np.power(energy, -3.0) * 1.0e-24


def photoelectric_sigma_cm2(energy) -> np.ndarray:
    """Photoelectric cross-section ``σ(E)`` in cm^2 per H atom.

    Uses the Morrison & McCammon (1983) table on ``[0.03, 10] keV``.
    The last tabulated interval is closed at 10 keV. Above 10 keV the
    last MM83 polynomial is continued, matching ``σ(10 keV)`` and
    following the high-energy ``E^{-3}`` photoabsorption scaling.
    Non-finite, non-positive, or sub-table energies raise ``ValueError``.
    """
    energy = np.asarray(energy, dtype=float)
    if energy.size and not np.all(np.isfinite(energy)):
        raise ValueError("photoelectric energy must be finite")
    if np.any(energy <= 0.0):
        raise ValueError("photoelectric energy must be positive")
    if np.any(energy < _MM83_E_MIN_KEV):
        raise ValueError(
            f"photoelectric energy below the MM83 table minimum {_MM83_E_MIN_KEV} keV"
        )
    out = np.empty(energy.shape, dtype=float)
    assigned = np.zeros(energy.shape, dtype=bool)
    last_index = len(_MM83_RANGES) - 1
    for index, (lo, hi, c0, c1, c2) in enumerate(_MM83_RANGES):
        if index == last_index:
            inside = (energy >= lo) & (energy <= hi)
        else:
            inside = (energy >= lo) & (energy < hi)
        e = energy[inside]
        out[inside] = _mm83_polynomial(e, c0, c1, c2)
        assigned[inside] = True
    high = energy > _MM83_E_MAX_KEV
    if np.any(high):
        e = energy[high]
        out[high] = _mm83_polynomial(e, _MM83_HIGH_C0, _MM83_HIGH_C1, _MM83_HIGH_C2)
        assigned[high] = True
    if not np.all(assigned):
        raise ValueError("photoelectric energy is outside the supported MM83 domain")
    return out


def neutral_transmission(energy, n_h_cm2: float) -> np.ndarray:
    """Neutral photoelectric transmission ``exp(-N_H σ(E))``."""
    _finite(n_h_cm2)
    if n_h_cm2 < 0.0:
        raise ValueError("N_H must be non-negative")
    return np.exp(-n_h_cm2 * photoelectric_sigma_cm2(energy))


def partial_covering_transmission(energy, n_h_cm2: float, covering: float) -> np.ndarray:
    """Partial-covering transmission ``(1 - f) + f exp(-N_H σ(E))``."""
    _finite(n_h_cm2, covering)
    if n_h_cm2 < 0.0 or not 0.0 <= covering <= 1.0:
        raise ValueError("require N_H >= 0 and 0 <= f <= 1")
    return (1.0 - covering) + covering * neutral_transmission(energy, n_h_cm2)


def power_law_binned(energy_edges, gamma: float, k_cont: float) -> np.ndarray:
    """Exact bin integrals of ``K E^{-Γ}`` (``photons s^-1 cm^-2`` per bin)."""
    _finite(gamma, k_cont)
    if k_cont < 0.0:
        raise ValueError("continuum normalization must be non-negative")
    edges = _energy_edges(energy_edges)
    lo, hi = edges[:-1], edges[1:]
    if abs(gamma - 1.0) < 1.0e-12:
        return k_cont * np.log(hi / lo)
    return k_cont * (np.power(hi, 1.0 - gamma) - np.power(lo, 1.0 - gamma)) / (1.0 - gamma)


def gaussian_line_binned(energy_edges, centre: float, sigma: float, norm: float) -> np.ndarray:
    """Exact bin integrals of a Gaussian line (``photons s^-1 cm^-2`` per bin)."""
    _finite(centre, sigma, norm)
    if sigma <= 0.0 or norm < 0.0:
        raise ValueError("require sigma > 0 and norm >= 0")
    edges = _energy_edges(energy_edges)
    z = (edges - centre) / (math.sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)(z))
    return norm * np.diff(cdf)


def _split_quadrature(edges, breakpoints, integrand, *, domain=None) -> np.ndarray:
    """Integrate smooth pieces then sum them back into the caller's bins."""
    lo = edges[0] if domain is None else max(edges[0], domain[0])
    hi = edges[-1] if domain is None else min(edges[-1], domain[1])
    if hi <= lo:
        return np.zeros(edges.size - 1)
    pieces = np.unique(np.concatenate((
        [lo, hi], edges[(edges > lo) & (edges < hi)],
        breakpoints[(breakpoints > lo) & (breakpoints < hi)],
    )))
    left, right = pieces[:-1], pieces[1:]
    half = (right - left) / 2.0
    samples = (left + half)[:, None] + half[:, None] * _GAUSS_LEGENDRE_X
    values = half * (integrand(samples) @ _GAUSS_LEGENDRE_W)
    bins = np.searchsorted(edges, left, side="right") - 1
    return np.bincount(bins, weights=values, minlength=edges.size - 1)


def _absorbed_power_law_binned(energy_edges, gamma, k_cont, transmission_fn) -> np.ndarray:
    """Integrate ``K E^{-Γ} T(E)`` split at every MM83 boundary."""
    edges = _energy_edges(energy_edges)
    if edges[0] < _MM83_E_MIN_KEV:
        raise ValueError("photoelectric energy below the MM83 table minimum")
    return _split_quadrature(
        edges, _MM83_BOUNDARIES,
        lambda e: k_cont * np.power(e, -gamma) * transmission_fn(e),
    )


def _absorbed_gaussian_binned(energy_edges, centre, sigma, norm, transmission_fn):
    """Integrate Gaussian times transmission in standardized coordinates.

    Unit-width subdivisions resolve the Gaussian even if the entire line
    falls in a single wide energy bin. Beyond 39 standard deviations the
    Gaussian density underflows to zero in double precision.
    """
    edges = _energy_edges(energy_edges)
    _finite(centre, sigma, norm)
    if sigma <= 0.0 or norm < 0.0:
        raise ValueError("require sigma > 0 and norm >= 0")
    if norm == 0.0:
        return np.zeros(edges.size - 1)
    with np.errstate(over="ignore"):
        z_edges = (edges - centre) / sigma
        z_boundaries = (_MM83_BOUNDARIES - centre) / sigma
    return _split_quadrature(
        z_edges, np.concatenate((z_boundaries, np.arange(-38.0, 39.0))),
        lambda z: norm / math.sqrt(2.0 * math.pi) * np.exp(-0.5 * z * z)
        * transmission_fn(centre + sigma * z),
        domain=(-39.0, 39.0),
    )


@dataclass(frozen=True)
class SourceParameters:
    """Free source-model parameters for the ``3.0–10.0 keV`` fit.

    ``k_line`` is the unabsorbed observed relativistic-line photon flux
    (``photons s^-1 cm^-2``; the profile is normalized, so the ``(M,
    D_L)`` bridge factors cancel into it). ``k_cont`` is the continuum
    normalization at 1 keV (``photons s^-1 cm^-2 keV^-1``) and
    ``k_narrow`` the integrated narrow-core photon flux (``photons s^-1
    cm^-2``). ``n_h`` is the neutral line-of-sight column in cm^-2;
    ``n_h_pc`` and ``f_cover`` parameterize the optional
    partial-covering absorber.
    """

    q: float = 3.0
    k_line: float = 1.0e-4
    gamma: float = 1.9
    k_cont: float = 1.0e-2
    n_h: float = 4.3e20
    k_narrow: float = 0.0
    sigma_narrow: float = 0.05
    n_h_pc: float = 0.0
    f_cover: float = 0.0


@dataclass(frozen=True)
class SourceModel:
    """Binned source model on the instrument energy grid.

    The relativistic line needs a :class:`PhysicalBridge` and a cached
    disc hit map; ``q`` re-weights the cached ``(r, g_inf, mu_em)`` map
    directly, so no rays are re-traced when the emissivity index changes.
    """

    bridge: PhysicalBridge
    hit_map: DiscHitMap
    angular_law: str = "isotropic"
    rest_energy: float = FE_KA_REST_KEV
    use_narrow: bool = True
    use_partial_covering: bool = False
    a_star: float = field(default=0.0, compare=False)
    theta_o_deg: float = field(default=0.0, compare=False)

    def line_profile_binned(self, energy_edges, params: SourceParameters) -> np.ndarray:
        """Absorbed relativistic line (``photons s^-1 cm^-2`` per bin).

        The binned profile is normalized to its **unabsorbed** total on
        this energy grid, so ``k_line`` is the unabsorbed observed line
        photon flux (``photons s^-1 cm^-2``). For the power-law
        emissivity the ``(M, D_L)`` bridge factors cancel into that
        single fitted normalization — the explicit M6.1 degeneracy — and
        only the profile *shape* constrains ``(a_*, θ_o, q)``.
        """
        edges = _energy_edges(energy_edges)
        line_centres, line_weights = self.bridge.line_photon_weights(
            self.hit_map,
            q=params.q,
            angular_law=self.angular_law,
            rest_energy=self.rest_energy,
            emitted_norm=1.0,
        )
        unabsorbed_total = float(np.sum(_bin_delta_weights(edges, line_centres, line_weights)))
        if unabsorbed_total <= 0.0 or params.k_line <= 0.0:
            return np.zeros(edges.size - 1, dtype=float)
        line_transmission = neutral_transmission(line_centres, params.n_h)
        if self.use_partial_covering:
            line_transmission = line_transmission * partial_covering_transmission(
                line_centres, params.n_h_pc, params.f_cover
            )
        absorbed = _bin_delta_weights(edges, line_centres, line_weights * line_transmission)
        return params.k_line * absorbed / unabsorbed_total

    def components_binned(self, energy_edges, params: SourceParameters) -> dict[str, np.ndarray]:
        """Per-component absorbed photon flux (``photons s^-1 cm^-2`` per bin)."""
        edges = _energy_edges(energy_edges)
        line = self.line_profile_binned(edges, params)

        # Continuum: absorbed power law by per-bin quadrature.
        def continuum_transmission(e):
            transmission = neutral_transmission(e, params.n_h)
            if self.use_partial_covering:
                transmission = transmission * partial_covering_transmission(
                    e, params.n_h_pc, params.f_cover
                )
            return transmission

        continuum = _absorbed_power_law_binned(
            edges, params.gamma, params.k_cont, continuum_transmission
        )

        # Narrow distant-torus core at the host redshift (no GR shift).
        narrow = np.zeros(edges.size - 1, dtype=float)
        if self.use_narrow and params.k_narrow > 0.0:
            mu = self.rest_energy / (1.0 + self.bridge.redshift)
            if params.n_h == 0.0 and (
                not self.use_partial_covering or params.n_h_pc == 0.0 or params.f_cover == 0.0
            ):
                narrow = gaussian_line_binned(edges, mu, params.sigma_narrow, params.k_narrow)
            else:
                narrow = _absorbed_gaussian_binned(
                    edges, mu, params.sigma_narrow, params.k_narrow, continuum_transmission
                )

        return {"line": line, "continuum": continuum, "narrow": narrow}

    def binned_photon_flux(self, energy_edges, params: SourceParameters) -> np.ndarray:
        """Total absorbed model photon flux (``photons s^-1 cm^-2`` per bin)."""
        components = self.components_binned(energy_edges, params)
        return components["line"] + components["continuum"] + components["narrow"]
