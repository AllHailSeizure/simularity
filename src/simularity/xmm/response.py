"""XMM-Newton EPIC-pn forward folding and Poisson statistics.

Folds a physical model photon flux ``N(E)`` (``photons s^-1 cm^-2`` per
RMF energy bin) through ``ARF(E) × RMF(E → PI) × T_exp`` to predicted
detector counts per channel, and scores unsubtracted source + background
counts with the Poisson profile likelihood (W-stat) or an optional grouped
χ². The standardized analysis band is ``3.0–10.0 keV``, cleanly above
MCG–6-30-15's soft warm-absorber complex.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.xmm.ogip import Arf, PhaSpectrum, Rmf

BAND_MIN_KEV = 3.0
BAND_MAX_KEV = 10.0


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("response parameters must be finite")


def energy_band_mask(
    rmf: Rmf,
    quality: np.ndarray,
    energy_min: float = BAND_MIN_KEV,
    energy_max: float = BAND_MAX_KEV,
) -> np.ndarray:
    """Channel mask: ``QUALITY == 0`` and fully inside ``[energy_min, energy_max]``.

    A channel enters the mask only when its whole ``[E_MIN, E_MAX]`` range
    lies inside the band, so partially overlapping edge channels with
    incomplete response stay out.
    """
    _finite(energy_min, energy_max)
    if not 0.0 < energy_min < energy_max:
        raise ValueError("energy band requires 0 < E_min < E_max")
    quality = np.asarray(quality, dtype=np.int64)
    if quality.shape != rmf.ebounds_channel.shape:
        raise ValueError("quality must match the RMF channel grid")
    in_band = (rmf.ebounds_e_min >= energy_min) & (rmf.ebounds_e_max <= energy_max)
    return (quality == 0) & in_band


def dense_response(rmf: Rmf) -> np.ndarray:
    """Dense ``(n_channels, n_energies)`` redistribution matrix."""
    return rmf.to_dense()


def fold_counts(
    binned_photon_flux,
    arf: Arf,
    response_matrix: np.ndarray,
    exposure: float,
    areascal=None,
) -> np.ndarray:
    """Fold ``N(E)`` to expected source counts per channel.

    ``binned_photon_flux`` is the model photon flux (``photons s^-1
    cm^-2``) in each RMF/ARF energy bin. The result is
    ``T_exp × AREASCAL × R · (ARF ⊙ N)`` in counts per detector channel.
    """
    _finite(exposure)
    if exposure <= 0.0:
        raise ValueError("exposure must be positive")
    flux = np.asarray(binned_photon_flux, dtype=float)
    if flux.shape != arf.specresp.shape:
        raise ValueError("model flux must be binned on the ARF/RMF energy grid")
    matrix = np.asarray(response_matrix, dtype=float)
    if matrix.shape != (arf.specresp.size, flux.size) and matrix.shape[1] != flux.size:
        raise ValueError("response matrix must have shape (n_channels, n_energies)")
    counts = exposure * (matrix @ (arf.specresp * flux))
    if areascal is not None:
        counts = counts * np.asarray(areascal, dtype=float)
    return counts


def background_ratio(
    source: PhaSpectrum,
    background: PhaSpectrum,
) -> np.ndarray:
    """Per-channel source/background exposure-area ratio ``r_i``.

    ``r_i = (T_src BACKSCAL_src) / (T_bkg BACKSCAL_bkg)`` scales the
    expected background-region counts into the source extraction region.
    """
    ratio = (source.exposure * source.backscal) / (background.exposure * background.backscal)
    if np.any(~np.isfinite(ratio)) or np.any(ratio < 0.0):
        raise ValueError("background ratio must be finite and non-negative")
    return ratio


def _wstat_terms(
    source_counts,
    background_counts,
    model_counts,
    ratio,
    mask,
) -> np.ndarray:
    """Poisson profile-likelihood W-stat on the masked channels.

    ``s`` are the unsubtracted source-region counts, ``b`` the
    background-region counts, ``m`` the predicted source counts and
    ``r`` the source/background ratio. The profiled background ``β``
    (expected counts in the background region) solves

        r(r+1) β² + [(r+1) m − r(s+b)] β − b m = 0,

    and ``W = 2 Σ [m + (1+r)β − s − b + s ln(s/(m+rβ)) + b ln(b/β)]``.
    With ``r → 0`` this reduces to Cash's C-stat.
    """
    s = np.asarray(source_counts, dtype=float)[mask]
    b = np.asarray(background_counts, dtype=float)[mask]
    m = np.asarray(model_counts, dtype=float)[mask]
    r = np.asarray(ratio, dtype=float)[mask]
    if not (s.size == b.size == m.size == r.size):
        raise ValueError("counts, model and ratio must share one masked length")
    if np.any(m < 0.0) or np.any(r < 0.0):
        raise ValueError("model counts and ratio must be non-negative")

    discriminant = np.square((r + 1.0) * m - r * (s + b)) + 4.0 * r * (r + 1.0) * b * m
    denom = 2.0 * r * (r + 1.0)
    nonzero = denom > 0.0
    beta = np.where(nonzero, 0.0, b)  # r == 0: β profiles to b, giving Cash's C-stat
    beta[nonzero] = (
        -((r[nonzero] + 1.0) * m[nonzero] - r[nonzero] * (s[nonzero] + b[nonzero]))
        + np.sqrt(discriminant[nonzero])
    ) / denom[nonzero]
    beta = np.maximum(beta, 0.0)

    source_term = m + r * beta
    w = m + (1.0 + r) * beta - s - b
    positive_s = s > 0.0
    w[positive_s] += s[positive_s] * np.log(s[positive_s] / source_term[positive_s])
    positive_b = b > 0.0
    w[positive_b] += b[positive_b] * np.log(b[positive_b] / beta[positive_b])
    return w


def wstat(source_counts, background_counts, model_counts, ratio, mask) -> float:
    """Poisson profile-likelihood W-stat on ungrouped masked channels."""
    return float(2.0 * np.sum(_wstat_terms(
        source_counts, background_counts, model_counts, ratio, mask
    )))


def wstat_contributions(source_counts, background_counts, model_counts, ratio, mask):
    """Additive ungrouped W-stat contributions in masked-channel order."""
    return 2.0 * _wstat_terms(source_counts, background_counts, model_counts, ratio, mask)


def chi2_grouped(
    source_counts,
    background_counts,
    model_counts,
    ratio,
    mask,
    *,
    min_counts: float = 25.0,
) -> tuple[float, int]:
    """Grouped χ² on background-subtracted counts over the masked channels.

    Consecutive masked channels accumulate until the group holds at least
    ``min_counts`` source counts. Each group scores net counts
    ``Σ s − Σ r b`` against the model ``Σ m`` with Poisson variance
    ``Σ (s + r² b)``. Returns ``(χ², n_groups)``.
    """
    _finite(min_counts)
    if min_counts <= 0.0:
        raise ValueError("min_counts must be positive")
    s = np.asarray(source_counts, dtype=float)[mask]
    b = np.asarray(background_counts, dtype=float)[mask]
    m = np.asarray(model_counts, dtype=float)[mask]
    r = np.asarray(ratio, dtype=float)[mask]
    chi2 = 0.0
    groups = 0
    acc_s = acc_rb = acc_m = acc_var = 0.0
    for si, bi, mi, ri in zip(s, b, m, r):
        acc_s += si
        acc_rb += ri * bi
        acc_m += mi
        acc_var += si + ri * ri * bi
        if acc_s >= min_counts:
            if acc_var > 0.0:
                chi2 += (acc_s - acc_rb - acc_m) ** 2 / acc_var
                groups += 1
            acc_s = acc_rb = acc_m = acc_var = 0.0
    if acc_s > 0.0 and acc_var > 0.0:
        chi2 += (acc_s - acc_rb - acc_m) ** 2 / acc_var
        groups += 1
    return float(chi2), groups


@dataclass(frozen=True)
class EpicPn:
    """EPIC-pn source + background spectra with ARF/RMF and a band mask."""

    source: PhaSpectrum
    background: PhaSpectrum
    arf: Arf
    rmf: Rmf
    energy_min: float = BAND_MIN_KEV
    energy_max: float = BAND_MAX_KEV

    def __post_init__(self) -> None:
        if self.source.channel.shape != self.rmf.ebounds_channel.shape:
            raise ValueError("source PHA and RMF must share the channel grid")
        if not np.array_equal(self.source.channel, self.rmf.ebounds_channel):
            raise ValueError("source PHA and RMF channel identifiers differ")
        if self.background.channel.shape != self.source.channel.shape:
            raise ValueError("source and background PHA must share the channel grid")
        if not np.array_equal(self.background.channel, self.source.channel):
            raise ValueError("source and background PHA channel identifiers differ")
        if self.arf.energ_lo.shape != self.rmf.energ_lo.shape:
            raise ValueError("ARF and RMF must share the energy grid")
        if not (
            np.allclose(self.arf.energ_lo, self.rmf.energ_lo, rtol=1e-6, atol=1e-8)
            and np.allclose(self.arf.energ_hi, self.rmf.energ_hi, rtol=1e-6, atol=1e-8)
        ):
            raise ValueError("ARF and RMF energy bin boundaries differ")
        # Edge-vector spectral integration cannot represent real gaps.
        # Validate both grids before any fitting or folding.
        self.arf.energy_edges
        self.rmf.energy_edges
        self.rmf._check_channels()
        _finite(self.energy_min, self.energy_max)
        if not 0.0 < self.energy_min < self.energy_max:
            raise ValueError("energy band requires 0 < E_min < E_max")

    @property
    def mask(self) -> np.ndarray:
        """Standard ``QUALITY`` + energy-band channel mask."""
        return energy_band_mask(self.rmf, self.source.quality, self.energy_min, self.energy_max)

    @property
    def ratio(self) -> np.ndarray:
        return background_ratio(self.source, self.background)

    @property
    def energy_edges(self) -> np.ndarray:
        return self.rmf.energy_edges

    def response_matrix(self) -> np.ndarray:
        return self.rmf.to_dense()

    def fold(self, binned_photon_flux, response_matrix=None) -> np.ndarray:
        """Expected source counts per channel for a binned model flux."""
        matrix = self.rmf.to_dense() if response_matrix is None else response_matrix
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape[0] != self.source.channel.size:
            raise ValueError("response matrix must have shape (n_channels, n_energies)")
        return fold_counts(
            binned_photon_flux,
            self.arf,
            matrix,
            self.source.exposure,
            areascal=self.source.areascal,
        )

    def wstat(self, model_counts, mask=None) -> float:
        """W-stat of predicted source counts against the masked data."""
        return wstat(
            self.source.counts,
            self.background.counts,
            model_counts,
            self.ratio,
            self.mask if mask is None else mask,
        )
