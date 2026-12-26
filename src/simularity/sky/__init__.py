"""Deterministic astronomical star catalogs on a unified binary schema.

The default catalog is the pinned ESA Hipparcos main catalogue. An
optional Gaia DR3 bright subset can be merged onto the same
``(ra, dec, flux, T_eff / B-V)`` schema, keeping Hipparcos for the
saturated bright end. Spatial lookups use a unit-sphere ``cKDTree``.
"""

from simularity.sky.gaia import (
    bright_subset_adql,
    load_gaia_catalog,
    parse_gaia_csv,
)
from simularity.sky.hipparcos import (
    load_hipparcos_catalog,
    parse_hipparcos_file,
    parse_hipparcos_lines,
)
from simularity.sky.merge import merge_hipparcos_gaia
from simularity.sky.photometry import (
    ballesteros_teff,
    flux_from_magnitude,
    gaia_bp_rp_to_b_v,
    gaia_g_to_johnson_v,
)
from simularity.sky.provenance import (
    gaia_metadata,
    hipparcos_metadata,
    merged_metadata,
)
from simularity.sky.schema import (
    SOURCE_GAIA,
    SOURCE_HIPPARCOS,
    StarCatalog,
    concatenate_catalogs,
)

__all__ = [
    "SOURCE_GAIA",
    "SOURCE_HIPPARCOS",
    "StarCatalog",
    "ballesteros_teff",
    "bright_subset_adql",
    "concatenate_catalogs",
    "flux_from_magnitude",
    "gaia_bp_rp_to_b_v",
    "gaia_g_to_johnson_v",
    "gaia_metadata",
    "hipparcos_metadata",
    "load_gaia_catalog",
    "load_hipparcos_catalog",
    "merge_hipparcos_gaia",
    "merged_metadata",
    "parse_gaia_csv",
    "parse_hipparcos_file",
    "parse_hipparcos_lines",
]
