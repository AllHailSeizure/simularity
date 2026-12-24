"""XMM-Newton instrument response and MCG–6-30-15 comparison (M6).

``simularity.xmm.units`` is the instrument-agnostic M6.1 physical-units
bridge ``(M, D_L, z)`` from dimensionless disc hit maps to photon flux
``N(E)``; the same interface serves M7's human-eye camera. The remaining
modules are the M6.2 OGIP/EPIC-pn forward-folding layer, the M6.3 source
model and fitter, and the M6.4 attribution and degeneracy workflow.
"""

from simularity.xmm.units import (
    C_CM_S,
    FE_KA_REST_KEV,
    G_CGS,
    KEV_ERG,
    M_SUN_G,
    MPC_CM,
    PhysicalBridge,
    gravitational_radius_cm,
    luminosity_distance_mpc,
)
from simularity.xmm.ogip import (
    Arf,
    PhaSpectrum,
    Rmf,
    read_arf,
    read_pha,
    read_rmf,
)
from simularity.xmm.response import (
    BAND_MAX_KEV,
    BAND_MIN_KEV,
    EpicPn,
    background_ratio,
    chi2_grouped,
    energy_band_mask,
    fold_counts,
    wstat,
)
from simularity.xmm.source import (
    SourceModel,
    SourceParameters,
    gaussian_line_binned,
    neutral_transmission,
    partial_covering_transmission,
    photoelectric_sigma_cm2,
    power_law_binned,
)
from simularity.xmm.fit import (
    DEFAULT_BOUNDS,
    FitResult,
    HitMapCache,
    fit_source,
)
from simularity.xmm.attribution import (
    BLUE_HORN_BAND_KEV,
    DELTA_AIC_BOUND,
    DELTA_W_BOUND,
    RED_WING_BAND_KEV,
    DegeneracyResult,
    band_attribution_map,
    band_channel_mask,
    compare_fits,
    folded_line_band_counts,
)
from simularity.xmm import provenance

__all__ = [
    "Arf",
    "BAND_MAX_KEV",
    "BAND_MIN_KEV",
    "BLUE_HORN_BAND_KEV",
    "C_CM_S",
    "DEFAULT_BOUNDS",
    "DELTA_AIC_BOUND",
    "DELTA_W_BOUND",
    "DegeneracyResult",
    "EpicPn",
    "FE_KA_REST_KEV",
    "FitResult",
    "G_CGS",
    "HitMapCache",
    "KEV_ERG",
    "M_SUN_G",
    "MPC_CM",
    "PhaSpectrum",
    "PhysicalBridge",
    "RED_WING_BAND_KEV",
    "Rmf",
    "SourceModel",
    "SourceParameters",
    "background_ratio",
    "band_attribution_map",
    "band_channel_mask",
    "chi2_grouped",
    "compare_fits",
    "energy_band_mask",
    "fit_source",
    "fold_counts",
    "folded_line_band_counts",
    "gaussian_line_binned",
    "gravitational_radius_cm",
    "luminosity_distance_mpc",
    "neutral_transmission",
    "partial_covering_transmission",
    "photoelectric_sigma_cm2",
    "power_law_binned",
    "provenance",
    "read_arf",
    "read_pha",
    "read_rmf",
    "wstat",
]
