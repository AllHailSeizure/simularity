"""Spectrum-to-disc attribution maps and quantitative degeneracy comparison.

Band-to-disc attribution weights each pixel of the full-frame simulated
disc image by its ARF/RMF-folded contribution to counts in a selected
observed energy band (e.g. the Fe Kα red wing ``4.0–5.5 keV`` versus the
blue horn ``6.0–6.6 keV``). Summing the per-pixel attributed counts over
the frame reproduces the model's total folded line counts in the band to
machine precision.

The degeneracy comparison scores competing models on the **exact same
channel mask** and applies an explicit statistical bound
(``ΔW ≤ 2.71`` or ``ΔAIC ≤ 2``) to declare "similarly good fit".
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simularity.disc.observables import DiscHitMap
from simularity.xmm.response import EpicPn
from simularity.xmm.source import SourceModel, SourceParameters
from simularity.xmm.units import PhysicalBridge

RED_WING_BAND_KEV = (4.0, 5.5)
BLUE_HORN_BAND_KEV = (6.0, 6.6)
DELTA_W_BOUND = 2.71
DELTA_AIC_BOUND = 2.0


def _finite(*values: float) -> None:
    if not all(math.isfinite(v) for v in values):
        raise ValueError("attribution parameters must be finite")


def band_channel_mask(epic: EpicPn, band: tuple[float, float]) -> np.ndarray:
    """Good-quality channels fully inside the observed ``band`` (keV)."""
    band_min, band_max = band
    _finite(band_min, band_max)
    if not 0.0 < band_min < band_max:
        raise ValueError("band requires 0 < E_min < E_max")
    in_band = (epic.rmf.ebounds_e_min >= band_min) & (epic.rmf.ebounds_e_max <= band_max)
    return (epic.source.quality == 0) & in_band


def _row_band_response(epic: EpicPn, response_matrix: np.ndarray, channels: np.ndarray) -> np.ndarray:
    """Per-energy-row detected-counts response into the band channels.

    ``band_response[j] = T_exp × ARF(E_j) × Σ_{i ∈ band} AREASCAL_i R(i | E_j)``,
    matching the per-channel ``AREASCAL`` factor ``fold_counts`` applies.
    """
    matrix = np.asarray(response_matrix, dtype=float)
    band_matrix = matrix[channels, :] * epic.source.areascal[channels, np.newaxis]
    return epic.source.exposure * epic.arf.specresp * band_matrix.sum(axis=0)


def band_attribution_map(
    model: SourceModel,
    epic: EpicPn,
    band: tuple[float, float],
    params: SourceParameters,
    *,
    response_matrix=None,
    rest_energy: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel folded Fe Kα counts in the observed detector band.

    Returns ``(counts_map, band_channels)``: ``counts_map`` has the hit
    map's image shape and holds each pixel's expected detector counts in
    the band, including per-hit absorption and the pixel's physical solid
    angle. Non-hit pixels are zero. ``rest_energy`` defaults to the
    model's own line rest energy so attribution stays consistent with
    ``folded_line_band_counts``.
    """
    if rest_energy is None:
        rest_energy = model.rest_energy
    bridge: PhysicalBridge = model.bridge
    hit_map: DiscHitMap = model.hit_map
    channels = band_channel_mask(epic, band)
    matrix = epic.response_matrix() if response_matrix is None else response_matrix
    band_response = _row_band_response(epic, matrix, channels)

    centres, weights = bridge.line_photon_weights(
        hit_map,
        q=params.q,
        angular_law=model.angular_law,
        rest_energy=rest_energy,
        emitted_norm=1.0,
    )
    from simularity.xmm.source import (
        neutral_transmission,
        partial_covering_transmission,
        _bin_delta_weights,
    )

    transmission = neutral_transmission(centres, params.n_h)
    if model.use_partial_covering:
        transmission = transmission * partial_covering_transmission(
            centres, params.n_h_pc, params.f_cover
        )
    # Same normalization as SourceModel.line_profile_binned: k_line is the
    # unabsorbed observed line photon flux on this energy grid.
    edges = epic.energy_edges
    unabsorbed_total = float(np.sum(_bin_delta_weights(edges, centres, weights)))
    if unabsorbed_total <= 0.0:
        return np.zeros(hit_map.shape, dtype=float), channels
    weights = weights * transmission * params.k_line / unabsorbed_total

    rows = np.searchsorted(edges, centres, side="right") - 1
    valid = (rows >= 0) & (rows < band_response.size)
    per_hit = np.zeros(centres.size, dtype=float)
    per_hit[valid] = weights[valid] * band_response[rows[valid]]

    counts_map = np.zeros(hit_map.shape, dtype=float)
    hit = hit_map.hit & np.isfinite(hit_map.g_inf)
    counts_map[hit] = per_hit
    return counts_map, channels


def folded_line_band_counts(
    model: SourceModel,
    epic: EpicPn,
    band: tuple[float, float],
    params: SourceParameters,
    *,
    response_matrix=None,
) -> float:
    """Total folded Fe Kα counts in the band from the binned model."""
    channels = band_channel_mask(epic, band)
    matrix = epic.response_matrix() if response_matrix is None else response_matrix
    components = model.components_binned(epic.energy_edges, params)
    folded = epic.fold(components["line"], matrix)
    return float(np.sum(folded[channels]))


@dataclass(frozen=True)
class DegeneracyResult:
    """Two models scored on one identical channel mask."""

    wstat_a: float
    wstat_b: float
    n_free_a: int
    n_free_b: int
    n_channels: int
    mask_checksum_a: str
    mask_checksum_b: str

    @property
    def delta_w(self) -> float:
        """``W_A − W_B`` on the shared mask."""
        return self.wstat_a - self.wstat_b

    @property
    def aic_a(self) -> float:
        return self.wstat_a + 2.0 * self.n_free_a

    @property
    def aic_b(self) -> float:
        return self.wstat_b + 2.0 * self.n_free_b

    @property
    def delta_aic(self) -> float:
        return self.aic_a - self.aic_b

    @property
    def masks_identical(self) -> bool:
        return self.mask_checksum_a == self.mask_checksum_b

    def similarly_good(self, bound: float = DELTA_W_BOUND) -> bool:
        """Whether the models tie within the explicit ``ΔW`` bound."""
        _finite(bound)
        if not self.masks_identical:
            raise ValueError("degeneracy comparison requires identical channel masks")
        return abs(self.delta_w) <= bound


def compare_fits(fit_a, fit_b, *, bound: float = DELTA_W_BOUND) -> dict:
    """Degeneracy comparison of two :class:`FitResult` on one mask.

    Enforces identical ``3.0–10.0 keV`` channel masks and reports
    ``ΔW``, AIC values and ``ΔAIC`` with the explicit bound.
    """
    if fit_a.n_channels != fit_b.n_channels:
        raise ValueError("fits must share the masked channel count")
    result = DegeneracyResult(
        wstat_a=fit_a.wstat,
        wstat_b=fit_b.wstat,
        n_free_a=fit_a.n_free,
        n_free_b=fit_b.n_free,
        n_channels=fit_a.n_channels,
        mask_checksum_a=fit_a.mask_checksum,
        mask_checksum_b=fit_b.mask_checksum,
    )
    if not result.masks_identical:
        raise ValueError("degeneracy comparison requires identical channel masks")
    return {
        "wstat_a": result.wstat_a,
        "wstat_b": result.wstat_b,
        "delta_w": result.delta_w,
        "aic_a": result.aic_a,
        "aic_b": result.aic_b,
        "delta_aic": result.delta_aic,
        "n_channels": result.n_channels,
        "bound": float(bound),
        "similarly_good": result.similarly_good(bound),
        "masks_identical": result.masks_identical,
    }
