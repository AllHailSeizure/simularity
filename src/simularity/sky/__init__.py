"""Deterministic astronomical star catalogs on a unified binary schema.

The default catalog is the pinned ESA Hipparcos main catalogue. An
optional Gaia DR3 bright subset can be merged onto the same
``(ra, dec, flux, T_eff / B-V)`` schema, keeping Hipparcos for the
saturated bright end. Spatial lookups use a unit-sphere ``cKDTree``.

The physical-sky layer adds a pinned linear star-subtracted Milky Way
background, exact finite-observer ``g_sky`` shifts, and flux-conserving
lensed star projection.
"""

from simularity.sky.backend import (
    BACKEND_CPP,
    BACKEND_PYTHON,
    default_backend,
    native_available,
)
from simularity.sky.frames import (
    GALACTIC_TO_ICRS,
    ICRS_TO_GALACTIC,
    bl_sky_to_icrs,
    galactic_to_icrs_matrix,
    icrs_to_galactic_matrix,
)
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
from simularity.sky.license import (
    is_allowed_sky_map_license,
    require_allowed_sky_map_license,
)
from simularity.sky.manifest import (
    physical_sky_manifest,
    physical_sky_manifest_json,
    validate_physical_sky_manifest,
)
from simularity.sky.merge import merge_hipparcos_gaia
from simularity.sky.milkyway import (
    SkyMap,
    load_milkyway_map,
    milkyway_metadata,
    sky_map_from_array,
    synthetic_marker_map,
)
from simularity.sky.render import render_physical_sky, render_traced_sky
from simularity.sky.photometry import (
    ballesteros_teff,
    flux_from_magnitude,
    gaia_bp_rp_to_b_v,
    gaia_g_to_johnson_v,
)
from simularity.sky.project import (
    einstein_radius,
    point_source_magnification,
    project_stars_quads,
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
from simularity.sky.shift import (
    g_sky,
    g_sky_from_photon,
    g_sky_static_schwarzschild,
    liouville_intensity,
    minkowski_doppler,
)

__all__ = [
    "BACKEND_CPP",
    "BACKEND_PYTHON",
    "GALACTIC_TO_ICRS",
    "ICRS_TO_GALACTIC",
    "SOURCE_GAIA",
    "SOURCE_HIPPARCOS",
    "SkyMap",
    "StarCatalog",
    "ballesteros_teff",
    "bl_sky_to_icrs",
    "bright_subset_adql",
    "concatenate_catalogs",
    "default_backend",
    "einstein_radius",
    "flux_from_magnitude",
    "g_sky",
    "g_sky_from_photon",
    "g_sky_static_schwarzschild",
    "gaia_bp_rp_to_b_v",
    "gaia_g_to_johnson_v",
    "gaia_metadata",
    "galactic_to_icrs_matrix",
    "hipparcos_metadata",
    "icrs_to_galactic_matrix",
    "is_allowed_sky_map_license",
    "liouville_intensity",
    "load_gaia_catalog",
    "load_hipparcos_catalog",
    "load_milkyway_map",
    "merge_hipparcos_gaia",
    "native_available",
    "merged_metadata",
    "milkyway_metadata",
    "minkowski_doppler",
    "parse_gaia_csv",
    "parse_hipparcos_file",
    "parse_hipparcos_lines",
    "physical_sky_manifest",
    "physical_sky_manifest_json",
    "point_source_magnification",
    "project_stars_quads",
    "render_physical_sky",
    "render_traced_sky",
    "require_allowed_sky_map_license",
    "sky_map_from_array",
    "synthetic_marker_map",
    "validate_physical_sky_manifest",
]
