"""Resolve offline sky assets and archive one actual traced KS sky frame."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np

from simularity.bl.geodesic.board import sky_colour
from simularity.sequence.schema import SequenceError
from simularity.sky.milkyway import (
    MILKYWAY_SHA256, MILKYWAY_LUMINANCE_SCALE_CD_M2, load_milkyway_map, milkyway_metadata,
)
from simularity.sky.provenance import sha256_file
from simularity.sky.render import render_traced_sky
from simularity.sky.schema import StarCatalog, unit_vectors

REFINEMENT_DEFAULTS = {
    "max_refinement_depth": 0,
    "refinement_distortion": .15,
    "refinement_ray_budget": 2_000_000,
}
CAPABILITIES = ("geodesic", "physical_sky")
# Required by this executor even though the generic physical-sky archive schema
# permits legacy archives containing only g_sky and sky_radiance_xyz.
SKY_GRID_FIELDS = (
    "sky_observed_omega", "sky_source_omega", "sky_star_coverage",
    "sky_resolved_star_omega", "sky_captured_star_omega", "sky_unresolved_star_omega",
)
SKY_XYZ_FIELDS = ("sky_background_xyz", "sky_star_xyz")
SKY_COUNT_FIELDS = ("sky_adaptive_ray_count", "sky_adaptive_leaf_count",
                    "sky_stellar_temperature_fallback_count")
SKY_INDEX_FIELDS = ("sky_unresolved_critical_star_indices",)


def asset_paths(sky: Mapping[str, Any]) -> dict[str, Path]:
    """Require both explicit local assets; never download on detached launch."""
    if any(key not in sky for key in ("catalog", "map")):
        raise SequenceError("sequence physical-sky overrides require local catalog and map paths")
    paths = {key: Path(sky[key]) for key in ("catalog", "map")}
    for key, path in paths.items():
        if not path.is_file():
            raise SequenceError(f"physical-sky {key} asset is missing: {path}")
    return paths


def asset_identity(sky: Mapping[str, Any]) -> dict[str, str]:
    """Check optional expected hashes, then record actual byte identities."""
    paths = asset_paths(sky)
    actual = {key: sha256_file(path) for key, path in paths.items()}
    for key, digest in actual.items():
        expected = sky.get(f"{key}_sha256")
        if expected is not None and expected.lower() != digest:
            raise SequenceError(f"physical-sky {key} SHA-256 does not match the expected pin")
    if actual["map"] == MILKYWAY_SHA256:
        if sky.get("map_star_subtracted") is False:
            raise SequenceError("pinned NASA sky map is star-subtracted")
    elif sky.get("map_star_subtracted") is not True:
        raise SequenceError(
            "non-pinned sky map requires map_star_subtracted=true to avoid double-counting catalog stars"
        )
    return actual


def refinement_settings(sky: Mapping[str, Any]) -> dict[str, Any]:
    return {key: sky.get(key, value) for key, value in REFINEMENT_DEFAULTS.items()}


def physical_scale(sky: Mapping[str, Any], assets: Mapping[str, str]) -> dict[str, Any]:
    """Report measured file checksums without guessing catalog origin/license."""
    catalog = {
        "filename": Path(sky["catalog"]).name,
        "sha256": assets["catalog"],
        "format": "SIMSKY01",
        "frame": "ICRS",
        "photometry": "catalog flux and per-star temperature as stored; invalid temperature falls back to 5772 K",
        "projection": "traced conforming triangles; finite solid-angle Jacobians",
        "coverage_note": "reported resolved angular area is not proof of converged point-source flux",
    }
    if assets["map"] == MILKYWAY_SHA256:
        map_meta = milkyway_metadata()
    else:
        map_meta = {
            "map": "local_exr",
            "filename": Path(sky["map"]).name,
            "sha256": assets["map"],
            "star_subtracted": True,
            "star_subtracted_provenance": "caller declaration",
            "frame": "ICRS",
            "projection": "plate carree",
            "ra_increases": "left",
            "colorspace": "scene-linear Rec.709 RGB",
            "radiometry": {
                "source_units": "relative linear radiance",
                "xyz_units": "cd m^-2",
                "color_space": "CIE_1931_XYZ",
                "luminance_scale_cd_m2": MILKYWAY_LUMINANCE_SCALE_CD_M2,
            },
        }
    map_meta["background_sampling"] = "escaped centre-ray sample; no subpixel background integration"
    return {"sky_catalog": catalog, "sky_map": map_meta}


def render_sky_fields(camera, sky, size, fov, options):
    """Use the stored finite KS observer, not a static/weak-field approximation."""
    paths = asset_paths(sky)
    asset_identity(sky)
    catalog = StarCatalog.load(paths["catalog"])
    # A binary file has no source license metadata; do not infer it from a filename.
    # Validate physical coordinates/flux before a spatial index or transfer uses it.
    if (not np.all(np.isfinite(catalog.ra_deg))
            or not np.all(np.isfinite(catalog.dec_deg))
            or np.any(catalog.dec_deg < -90) or np.any(catalog.dec_deg > 90)
            or not np.all(np.isfinite(catalog.flux)) or np.any(catalog.flux < 0)):
        raise SequenceError("physical-sky catalog contains invalid coordinates or flux")
    sky_map = load_milkyway_map(path=paths["map"], fetch=False)
    if not np.all(np.isfinite(sky_map.pixels)) or np.any(sky_map.pixels < 0):
        raise SequenceError("physical-sky map contains invalid radiance")
    result = render_traced_sky(
        camera, size, fov, sky_map, unit_vectors(catalog.ra_deg, catalog.dec_deg),
        catalog.flux, star_temperatures_k=catalog.t_eff_k,
        **refinement_settings(sky), **options,
    )
    # Same centre rays for geodesic diagnostics and physical radiance.
    theta, phi, g = result["theta"], result["phi"], result["g_sky"]
    classes = result["ray_class"]
    rgb = np.empty((size, size, 3), dtype=np.uint8)
    for j, i in np.ndindex((size, size)):
        rgb[j, i] = sky_colour(theta[j, i], phi[j, i], classes[j, i])
    fields = {
        "theta": theta, "phi": phi, "g": g, "g4": g**4,
        "temperature_ratio": g, "ray_class": classes, "rgb": rgb,
        "g_sky": g, "sky_radiance_xyz": result["radiance_xyz"],
        "sky_background_xyz": result["background_xyz"], "sky_star_xyz": result["star_xyz"],
        "sky_observed_omega": result["observed_omega"], "sky_source_omega": result["source_omega"],
        "sky_star_coverage": result["star_coverage"],
        "sky_resolved_star_omega": result["resolved_star_omega_grid"],
        "sky_captured_star_omega": result["captured_star_omega_grid"],
        "sky_unresolved_star_omega": result["unresolved_star_omega_grid"],
        "sky_adaptive_ray_count": result["adaptive_ray_count"],
        "sky_adaptive_leaf_count": result["adaptive_leaf_count"],
        "sky_stellar_temperature_fallback_count": result["stellar_temperature_fallback_count"],
        "sky_unresolved_critical_star_indices": result["unresolved_critical_star_indices"],
    }
    return fields, list(CAPABILITIES)
