"""Volumetric synchrotron ``manifest_json`` contract for ``fields.npz``.

``config_json`` remains the source of truth for spacetime, observer and
solver settings. This helper writes only the locked capability manifest:
``schema_version``, ``capabilities``, ``fields`` and the baked-in
``physical_scale`` block. Config keys are never copied into the manifest.
"""

from __future__ import annotations

import json
from typing import Any

SCHEMA_VERSION = 1
CAPABILITIES = ("geodesic", "volumetric_synchrotron")
SPECIFIC_INTENSITY_UNITS = "erg s^-1 cm^-2 Hz^-1 sr^-1"
OPTICAL_DEPTH_UNITS = "dimensionless"

# Keys that belong in config_json / config.json, never in manifest_json.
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
        "grmhd",
        "sky",
    }
)

VOLUMETRIC_FIELDS = {
    "specific_intensity_cgs": {
        "units": SPECIFIC_INTENSITY_UNITS,
        "color_space": None,
    },
    "optical_depth": {
        "units": OPTICAL_DEPTH_UNITS,
        "color_space": None,
    },
}


def grmhd_source_record(
    *,
    r_high: float,
    r_low: float,
    sigma_cut: float,
    filename: str | None = None,
    doi: str | None = None,
) -> dict[str, Any]:
    """Provenance block baked into volumetric GRMHD intensity."""
    record: dict[str, Any] = {
        "R_high": float(r_high),
        "R_low": float(r_low),
        "sigma_cut": float(sigma_cut),
    }
    if filename is not None:
        record["filename"] = str(filename)
    if doi is not None:
        record["doi"] = str(doi)
    return record


def volumetric_synchrotron_manifest(
    *,
    mass_msun: float,
    distance_pc: float,
    freq_hz: float,
    grmhd_source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the locked volumetric synchrotron ``manifest_json`` object."""
    physical_scale: dict[str, Any] = {
        "M_solar": float(mass_msun),
        "distance_pc": float(distance_pc),
        "freq_hz": float(freq_hz),
    }
    if grmhd_source is not None:
        physical_scale["grmhd_source"] = dict(grmhd_source)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "capabilities": list(CAPABILITIES),
        "fields": {
            name: {"units": spec["units"], "color_space": spec["color_space"]}
            for name, spec in VOLUMETRIC_FIELDS.items()
        },
        "physical_scale": physical_scale,
    }
    _reject_config_keys(manifest)
    return manifest


def manifest_json(manifest: dict[str, Any] | None = None, **kwargs) -> str:
    """Serialize a volumetric manifest as the UTF-8 JSON stored in ``fields.npz``."""
    payload = volumetric_synchrotron_manifest(**kwargs) if manifest is None else dict(manifest)
    _reject_config_keys(payload)
    return json.dumps(payload, indent=2, allow_nan=False) + "\n"


def volumetric_field_arrays(intensity_nu, optical_depth) -> dict[str, Any]:
    """Map a transfer image onto the canonical volumetric field names."""
    return {
        "specific_intensity_cgs": intensity_nu,
        "optical_depth": optical_depth,
    }


def _reject_config_keys(manifest: dict[str, Any]) -> None:
    leaked = CONFIG_JSON_KEYS.intersection(manifest)
    if leaked:
        raise ValueError(
            "manifest_json must not duplicate config_json keys: "
            + ", ".join(sorted(leaked))
        )
    physical = manifest.get("physical_scale")
    if isinstance(physical, dict):
        leaked_scale = CONFIG_JSON_KEYS.intersection(physical)
        if leaked_scale:
            raise ValueError(
                "physical_scale must not duplicate config_json keys: "
                + ", ".join(sorted(leaked_scale))
            )
