"""Locked ``manifest_json`` helper for physical-sky archives.

``config_json`` remains the source of truth for spacetime, observer,
and solver settings. This helper writes only the capability manifest:
schema version, capabilities, field units, and sky provenance.
"""

from __future__ import annotations

import json

SCHEMA_VERSION = 1
CAPABILITIES = ("geodesic", "physical_sky")
CONFIG_JSON_KEYS = frozenset(
    {
        "spin",
        "charge",
        "r",
        "theta",
        "phi",
        "observer",
        "beta",
        "size",
        "fov",
        "yaw",
        "disc",
        "disc_r_out",
        "backend",
        "rtol",
        "atol",
        "workers",
        "provenance",
    }
)
PHYSICAL_SKY_FIELDS = {
    "g_sky": {"units": "dimensionless", "color_space": None},
    "sky_radiance_xyz": {"units": "cd m^-2", "color_space": "CIE_1931_XYZ"},
}


def physical_sky_manifest(
    *,
    sky_catalog: dict | str | None = None,
    sky_map: dict | str | None = None,
    extra_fields: dict | None = None,
) -> dict:
    """Build the locked physical-sky ``manifest_json`` object."""
    fields = {name: dict(spec) for name, spec in PHYSICAL_SKY_FIELDS.items()}
    if extra_fields:
        for name, spec in extra_fields.items():
            if name in CONFIG_JSON_KEYS:
                raise ValueError(f"manifest_json must not duplicate config_json key {name!r}")
            fields[name] = dict(spec)
    physical_scale = {}
    if sky_catalog is not None:
        physical_scale["sky_catalog"] = sky_catalog
    if sky_map is not None:
        physical_scale["sky_map"] = sky_map
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "capabilities": list(CAPABILITIES),
        "fields": fields,
    }
    if physical_scale:
        manifest["physical_scale"] = physical_scale
    return manifest


def physical_sky_manifest_json(
    *,
    sky_catalog: dict | str | None = None,
    sky_map: dict | str | None = None,
    extra_fields: dict | None = None,
) -> str:
    """Serialize the physical-sky manifest as UTF-8 JSON."""
    return json.dumps(
        physical_sky_manifest(
            sky_catalog=sky_catalog, sky_map=sky_map, extra_fields=extra_fields
        ),
        indent=2,
        allow_nan=False,
    ) + "\n"


def validate_physical_sky_manifest(manifest: dict) -> dict:
    """Check the locked physical-sky field and unit contract."""
    if not isinstance(manifest, dict):
        raise ValueError("manifest_json must be an object")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("schema_version must be 1")
    capabilities = manifest.get("capabilities")
    if capabilities != list(CAPABILITIES):
        raise ValueError('capabilities must be ["geodesic", "physical_sky"]')
    fields = manifest.get("fields")
    if not isinstance(fields, dict):
        raise ValueError("fields must be an object")
    for name, spec in PHYSICAL_SKY_FIELDS.items():
        if fields.get(name) != spec:
            raise ValueError(f"field {name} does not match the locked contract")
    overlap = CONFIG_JSON_KEYS.intersection(manifest)
    if overlap:
        raise ValueError(f"manifest_json duplicated config_json keys: {sorted(overlap)}")
    scale = manifest.get("physical_scale", {})
    if scale is None:
        scale = {}
    if not isinstance(scale, dict):
        raise ValueError("physical_scale must be an object")
    unknown = set(scale) - {"sky_catalog", "sky_map"}
    if unknown:
        raise ValueError(f"physical_scale has unsupported keys: {sorted(unknown)}")
    return manifest
