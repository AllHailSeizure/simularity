"""Merge Hipparcos and Gaia DR3 onto the unified catalog schema.

Gaia saturates at the bright end, so Hipparcos stars with Johnson
``V < 3`` (the Hipparcos proxy for Gaia ``G < 3``) are kept as-is.
Gaia stars with ``G >= 3`` are added unless they match a bright
Hipparcos star by HIP identifier or angular separation. Fainter
Hipparcos stars that match a kept Gaia source are dropped so the
merged catalog does not double-count.
"""

from __future__ import annotations

import numpy as np

from simularity.sky.index import CatalogIndex
from simularity.sky.provenance import (
    GAIA_BRIGHT_G_MIN,
    GAIA_DEFAULT_G_MAX,
    merged_metadata,
)
from simularity.sky.schema import StarCatalog, concatenate_catalogs

DEFAULT_MATCH_RADIUS_ARCSEC = 2.0


def _hip_id_map(catalog: StarCatalog) -> dict[int, int]:
    mapping: dict[int, int] = {}
    for index, hip in enumerate(catalog.stars["hip_id"]):
        hip = int(hip)
        if hip >= 0 and hip not in mapping:
            mapping[hip] = index
    return mapping


def _matches_reference(
    candidate: StarCatalog,
    reference: StarCatalog,
    *,
    match_radius_arcsec: float,
) -> np.ndarray:
    """Boolean mask: candidate stars that match a reference star."""
    matched = np.zeros(len(candidate), dtype=bool)
    if len(candidate) == 0 or len(reference) == 0:
        return matched
    hip_map = _hip_id_map(reference)
    for i, hip in enumerate(candidate.stars["hip_id"]):
        hip = int(hip)
        if hip >= 0 and hip in hip_map:
            matched[i] = True
    remaining = np.flatnonzero(~matched)
    if remaining.size == 0:
        return matched
    index = CatalogIndex(reference)
    radius_deg = match_radius_arcsec / 3600.0
    for i in remaining:
        nearest, separation = index.nearest(
            float(candidate.ra_deg[i]), float(candidate.dec_deg[i])
        )
        if separation <= radius_deg:
            matched[i] = True
    return matched


def merge_hipparcos_gaia(
    hipparcos: StarCatalog,
    gaia: StarCatalog,
    *,
    bright_limit: float = GAIA_BRIGHT_G_MIN,
    match_radius_arcsec: float = DEFAULT_MATCH_RADIUS_ARCSEC,
    g_max: float | None = None,
) -> StarCatalog:
    """Deduplicated Hipparcos bright end plus Gaia DR3 faint subset.

    Hipparcos rows with Johnson ``V < bright_limit`` keep their original
    coordinates and fluxes. Gaia rows with native ``G >= bright_limit``
    are appended when they do not match those bright Hipparcos stars.
    Remaining Hipparcos rows fill gaps that Gaia does not cover.
    """
    if bright_limit <= 0.0:
        raise ValueError("bright_limit must be positive")
    hip_bright = hipparcos.subset(hipparcos.mag < bright_limit)
    hip_faint = hipparcos.subset(hipparcos.mag >= bright_limit)
    gaia_g = np.where(np.isfinite(gaia.g_mag), gaia.g_mag, gaia.mag)
    gaia_faint = gaia.subset(gaia_g >= bright_limit)

    gaia_keep = ~_matches_reference(
        gaia_faint, hip_bright, match_radius_arcsec=match_radius_arcsec
    )
    gaia_kept = gaia_faint.subset(gaia_keep)

    hip_faint_keep = ~_matches_reference(
        hip_faint, gaia_kept, match_radius_arcsec=match_radius_arcsec
    )
    hip_faint_kept = hip_faint.subset(hip_faint_keep)

    if g_max is None:
        recorded = gaia.provenance.get("g_max", GAIA_DEFAULT_G_MAX)
        g_max = float(recorded)
    provenance = merged_metadata(g_max=g_max)
    provenance["bright_limit"] = float(bright_limit)
    provenance["match_radius_arcsec"] = float(match_radius_arcsec)
    provenance["n_hipparcos_bright"] = len(hip_bright)
    provenance["n_gaia_kept"] = len(gaia_kept)
    provenance["n_hipparcos_faint_kept"] = len(hip_faint_kept)
    merged = concatenate_catalogs(
        [hip_bright, gaia_kept, hip_faint_kept], provenance=provenance
    )
    merged.provenance["n_stars"] = len(merged)
    return merged


def count_duplicate_positions(
    catalog: StarCatalog, *, match_radius_arcsec: float = DEFAULT_MATCH_RADIUS_ARCSEC
) -> int:
    """Number of star pairs closer than the match radius, excluding self."""
    if len(catalog) < 2:
        return 0
    index = CatalogIndex(catalog)
    radius_deg = match_radius_arcsec / 3600.0
    duplicates = 0
    for i in range(len(catalog)):
        hits = index.cone_search(
            float(catalog.ra_deg[i]), float(catalog.dec_deg[i]), radius_deg
        )
        duplicates += int(np.sum(hits > i))
    return duplicates
