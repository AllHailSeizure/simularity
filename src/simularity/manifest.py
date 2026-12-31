"""Versioned ``fields.npz`` capability manifests and archive loading.

``config_json`` remains the source of truth for spacetime, observer
ray-bundle and solver settings. ``manifest_json`` records only the
archive schema version, composable capabilities, saved-array units and
optional baked-in physical scales. Legacy archives that store
``config_json`` without ``manifest_json`` stay readable: capabilities
and fields are inferred from the arrays that are present.

Runtime validation uses the standard library and the packaged
``manifest.v1.schema.json`` catalog. Instruments declare the
capabilities and fields they need and reject archives that lack them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from simularity.schemas import load_manifest_schema

MANIFEST_SCHEMA_VERSION = 1
METADATA_KEYS = frozenset({"config_json", "manifest_json"})
CONFIG_SIDECAR_NAME = "config.json"
FIELDS_ARCHIVE_NAME = "fields.npz"
STATUS_NAME = "run_status.json"

_SCHEMA = load_manifest_schema()
CAPABILITIES = tuple(_SCHEMA["properties"]["capabilities"]["items"]["enum"])
CONFIG_JSON_KEYS = tuple(_SCHEMA["x-simularity-config-keys"])
FIELD_CATALOG = {
    capability: {
        name: {"units": spec["units"], "color_space": spec["color_space"]}
        for name, spec in fields.items()
    }
    for capability, fields in _SCHEMA["x-simularity-field-catalog"].items()
}
OPTIONAL_FIELDS = {
    capability: frozenset(
        name for name, spec in fields.items() if spec.get("optional")
    )
    for capability, fields in _SCHEMA["x-simularity-field-catalog"].items()
}


def required_capability_fields(capability: str) -> tuple[str, ...]:
    """Return catalog fields that must be present for ``capability``."""
    optional = OPTIONAL_FIELDS.get(capability, frozenset())
    return tuple(name for name in FIELD_CATALOG[capability] if name not in optional)


EXTRA_FIELD_SPECS = {
    "n_steps": {"units": "count", "color_space": None},
    "n_eval": {"units": "count", "color_space": None},
}
CAPABILITY_MARKERS = {
    "geodesic": ("ray_class",),
    "thin_disc": ("hit",),
    "volumetric_synchrotron": ("specific_intensity_cgs",),
    "physical_sky": ("g_sky", "sky_radiance_xyz"),
}
PHYSICAL_SCALE_KEYS = frozenset(_SCHEMA["properties"]["physical_scale"]["properties"])
GRMHD_SOURCE_KEYS = frozenset(_SCHEMA["$defs"]["grmhd_source"]["properties"])
THIN_DISC_LIVE_SCALE_KEYS = frozenset({"M_solar", "mdot_eddington"})

INSTRUMENT_REQUIREMENTS = {
    "checkerboard": {
        "capabilities": ("geodesic",),
        "fields": ("ray_class", "theta", "phi", "g", "rgb"),
    },
    "thin_disc": {
        "capabilities": ("thin_disc",),
        "fields": ("hit", "r", "phi", "g", "mu_em", "order", "x", "y", "delta_omega"),
    },
    "xmm": {
        "capabilities": ("thin_disc",),
        "fields": ("hit", "r", "phi", "g", "mu_em", "order", "delta_omega", "g_inf"),
    },
    "eht": {
        "capabilities": ("volumetric_synchrotron",),
        "fields": ("specific_intensity_cgs", "optical_depth"),
    },
    "human_eye": {
        "capabilities": ("thin_disc",),
        "fields": ("hit", "r", "g", "delta_omega"),
    },
    "physical_sky": {
        "capabilities": ("physical_sky",),
        "fields": ("g_sky", "sky_radiance_xyz"),
    },
}

RETRACE_CONFIG_KEYS = ("backend", "rtol", "atol")
RETRACE_PROVENANCE_KEYS = ("package", "version", "commit")


class ManifestError(ValueError):
    """A manifest, archive or instrument requirement is invalid."""


@dataclass(frozen=True)
class LoadedArchive:
    """Inspectable view of a ``fields.npz`` archive.

    ``config`` is taken from the embedded ``config_json``. A sidecar
    ``config.json`` is never treated as authoritative.
    """

    path: Path
    arrays: dict[str, np.ndarray]
    config: dict[str, Any]
    manifest: dict[str, Any]
    legacy: bool
    sidecar_config: dict[str, Any] | None
    run_status: dict[str, Any] | None

    @property
    def capabilities(self) -> tuple[str, ...]:
        return tuple(self.manifest["capabilities"])

    @property
    def fields(self) -> dict[str, dict[str, Any]]:
        return dict(self.manifest["fields"])


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and not isinstance(value, bool)


def _npz_text(value: Any) -> str:
    array = np.asarray(value)
    if array.shape == ():
        item = array.item()
        if isinstance(item, bytes):
            return item.decode("utf-8")
        return str(item)
    if array.dtype.kind in {"U", "S"} and array.size == 1:
        item = array.reshape(-1)[0]
        if isinstance(item, bytes):
            return item.decode("utf-8")
        return str(item)
    raise ManifestError("JSON archive fields must be scalar strings")


def dumps_manifest(manifest: Mapping[str, Any]) -> str:
    """Serialize a validated manifest as UTF-8 JSON text."""
    validated = validate_manifest(manifest)
    return json.dumps(validated, indent=2, allow_nan=False) + "\n"


def parse_manifest_json(text: str) -> dict[str, Any]:
    """Parse and validate a ``manifest_json`` string."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ManifestError("manifest_json must be valid JSON") from exc
    return validate_manifest(payload)


def _field_spec_for(name: str) -> dict[str, Any]:
    for catalog in FIELD_CATALOG.values():
        if name in catalog:
            spec = catalog[name]
            return {"units": spec["units"], "color_space": spec["color_space"]}
    if name in EXTRA_FIELD_SPECS:
        spec = EXTRA_FIELD_SPECS[name]
        return {"units": spec["units"], "color_space": spec["color_space"]}
    return {"units": "unspecified", "color_space": None}


def infer_capabilities(array_names: Iterable[str]) -> list[str]:
    """Infer composable capabilities from arrays present in an archive."""
    names = set(array_names) - METADATA_KEYS
    capabilities = []
    for capability in CAPABILITIES:
        markers = CAPABILITY_MARKERS[capability]
        if any(marker in names for marker in markers):
            capabilities.append(capability)
    return capabilities


def fields_from_arrays(array_names: Iterable[str]) -> dict[str, dict[str, Any]]:
    """Map every saved physical array to units and color space."""
    fields = {}
    for name in array_names:
        if name in METADATA_KEYS:
            continue
        fields[name] = _field_spec_for(name)
    return fields


def build_manifest(
    array_names: Iterable[str],
    *,
    capabilities: Iterable[str] | None = None,
    physical_scale: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a schema-version-1 manifest for the arrays being saved."""
    names = [name for name in array_names if name not in METADATA_KEYS]
    resolved = list(capabilities) if capabilities is not None else infer_capabilities(names)
    manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "capabilities": resolved,
        "fields": fields_from_arrays(names),
    }
    if physical_scale:
        manifest["physical_scale"] = dict(physical_scale)
    return validate_manifest(manifest)


def infer_legacy_manifest(array_names: Iterable[str]) -> dict[str, Any]:
    """Build a manifest for a legacy archive that only stored ``config_json``."""
    return build_manifest(array_names)


def _validate_field_entry(name: str, spec: Any) -> dict[str, Any]:
    if not isinstance(spec, dict):
        raise ManifestError(f"fields.{name} must be an object")
    extra = spec.keys() - {"units", "color_space"}
    if extra:
        raise ManifestError(f"fields.{name} has unknown keys: {', '.join(sorted(extra))}")
    units = spec.get("units")
    if not isinstance(units, str) or not units:
        raise ManifestError(f"fields.{name}.units must be a non-empty string")
    if "color_space" not in spec:
        raise ManifestError(f"fields.{name}.color_space is required")
    color_space = spec["color_space"]
    if color_space is not None and not isinstance(color_space, str):
        raise ManifestError(f"fields.{name}.color_space must be a string or null")
    return {"units": units, "color_space": color_space}


def _validate_physical_scale(scale: Any, capabilities: Iterable[str]) -> dict[str, Any]:
    if not isinstance(scale, dict):
        raise ManifestError("physical_scale must be an object")
    unknown = scale.keys() - PHYSICAL_SCALE_KEYS
    if unknown:
        raise ManifestError(f"unknown physical_scale fields: {', '.join(sorted(unknown))}")
    capabilities = set(capabilities)
    if "thin_disc" in capabilities and "volumetric_synchrotron" not in capabilities:
        baked = THIN_DISC_LIVE_SCALE_KEYS & scale.keys()
        if baked:
            raise ManifestError(
                "dimensionless thin-disc archives must omit live scale keys: "
                + ", ".join(sorted(baked))
            )
    validated: dict[str, Any] = {}
    for key in ("M_solar", "mdot_eddington", "distance_pc", "freq_hz"):
        if key not in scale:
            continue
        if not _is_number(scale[key]):
            raise ManifestError(f"physical_scale.{key} must be a finite number")
        validated[key] = float(scale[key])
    if "grmhd_source" in scale:
        source = scale["grmhd_source"]
        if not isinstance(source, dict):
            raise ManifestError("physical_scale.grmhd_source must be an object")
        extra = source.keys() - GRMHD_SOURCE_KEYS
        if extra:
            raise ManifestError(
                "unknown grmhd_source fields: " + ", ".join(sorted(extra))
            )
        cleaned = {}
        for key, value in source.items():
            if key in {"filename", "doi", "heating_model"}:
                if not isinstance(value, str) or not value:
                    raise ManifestError(f"grmhd_source.{key} must be a non-empty string")
                cleaned[key] = value
            elif not _is_number(value):
                raise ManifestError(f"grmhd_source.{key} must be a finite number")
            elif key in {"gamma_proton", "gamma_electron"} and value <= 1.0:
                raise ManifestError(f"grmhd_source.{key} must exceed 1")
            else:
                cleaned[key] = float(value)
        validated["grmhd_source"] = cleaned
    for key in ("sky_catalog", "sky_map"):
        if key not in scale:
            continue
        value = scale[key]
        if isinstance(value, str):
            if not value:
                raise ManifestError(f"physical_scale.{key} must be a non-empty string")
        elif not isinstance(value, dict):
            raise ManifestError(f"physical_scale.{key} must be a string or object")
        validated[key] = value
    return validated


def validate_manifest(manifest: Any) -> dict[str, Any]:
    """Validate ``manifest_json`` against the version-1 contract."""
    if not isinstance(manifest, dict):
        raise ManifestError("manifest_json must be a JSON object")
    allowed = {"schema_version", "capabilities", "fields", "physical_scale"}
    extra = manifest.keys() - allowed
    if extra:
        duplicated = extra & set(CONFIG_JSON_KEYS)
        if duplicated:
            raise ManifestError(
                "manifest_json must not duplicate config_json keys: "
                + ", ".join(sorted(duplicated))
            )
        raise ManifestError(f"unknown manifest_json keys: {', '.join(sorted(extra))}")
    version = manifest.get("schema_version")
    if type(version) is not int or version != MANIFEST_SCHEMA_VERSION:
        raise ManifestError(f"manifest schema_version must be {MANIFEST_SCHEMA_VERSION}")
    capabilities = manifest.get("capabilities")
    if not isinstance(capabilities, list) or not all(isinstance(item, str) for item in capabilities):
        raise ManifestError("capabilities must be a list of strings")
    if len(capabilities) != len(set(capabilities)):
        raise ManifestError("capabilities must be unique")
    unknown_caps = [item for item in capabilities if item not in CAPABILITIES]
    if unknown_caps:
        raise ManifestError(f"unknown capabilities: {', '.join(unknown_caps)}")
    fields = manifest.get("fields")
    if not isinstance(fields, dict):
        raise ManifestError("fields must be an object")
    validated_fields = {
        name: _validate_field_entry(name, spec) for name, spec in fields.items()
    }
    for capability in capabilities:
        for name, spec in FIELD_CATALOG[capability].items():
            if name not in validated_fields:
                continue
            recorded = validated_fields[name]
            if recorded["units"] != spec["units"] or recorded["color_space"] != spec["color_space"]:
                raise ManifestError(
                    f"fields.{name} must use units {spec['units']!r} and "
                    f"color_space {spec['color_space']!r}"
                )
    validated: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "capabilities": list(capabilities),
        "fields": validated_fields,
    }
    if "physical_scale" in manifest:
        validated["physical_scale"] = _validate_physical_scale(
            manifest["physical_scale"], capabilities
        )
    return validated


def require_capabilities(manifest: Mapping[str, Any], required: Iterable[str]) -> None:
    """Reject a manifest that lacks any required capability."""
    present = set(manifest.get("capabilities", ()))
    missing = [item for item in required if item not in present]
    if missing:
        raise ManifestError("missing required capabilities: " + ", ".join(missing))


def require_fields(archive: LoadedArchive | Mapping[str, Any], required: Iterable[str]) -> None:
    """Reject an archive that lacks any required saved field."""
    if isinstance(archive, LoadedArchive):
        present = set(archive.arrays) - METADATA_KEYS
        declared = set(archive.fields)
    else:
        present = set(archive)
        declared = present
    missing = [name for name in required if name not in present or name not in declared]
    if missing:
        raise ManifestError("missing required fields: " + ", ".join(missing))


def require_instrument(archive: LoadedArchive, instrument: str) -> None:
    """Reject an archive that cannot feed ``instrument``."""
    try:
        spec = INSTRUMENT_REQUIREMENTS[instrument]
    except KeyError as exc:
        raise ManifestError(f"unknown instrument: {instrument}") from exc
    require_capabilities(archive.manifest, spec["capabilities"])
    require_fields(archive, spec["fields"])


def compatible_instruments(archive: LoadedArchive) -> tuple[str, ...]:
    """Return instrument names whose required capabilities and fields are present."""
    names = []
    for name in INSTRUMENT_REQUIREMENTS:
        try:
            require_instrument(archive, name)
        except ManifestError:
            continue
        names.append(name)
    return tuple(names)


def _available_identity(value: Any) -> bool:
    """True when a retrace identity field is present and usable."""
    if value is None:
        return False
    if isinstance(value, str) and not value.strip():
        return False
    return True


def retrace_verification(
    saved_config: Mapping[str, Any] | None,
    current: Mapping[str, Any] | None,
) -> str:
    """Label a single-ray retrace ``verified`` or ``unverified``.

    Backend, solver tolerances and package/source provenance must all
    match. Missing, null or empty identity fields, including a wheel
    ``commit`` of ``None``, yield ``unverified``.
    """
    if not isinstance(saved_config, Mapping) or not isinstance(current, Mapping):
        return "unverified"
    for key in RETRACE_CONFIG_KEYS:
        if key not in saved_config or key not in current:
            return "unverified"
        if not _available_identity(saved_config[key]) or not _available_identity(current[key]):
            return "unverified"
        if saved_config[key] != current[key]:
            return "unverified"
    saved_prov = saved_config.get("provenance")
    current_prov = current.get("provenance")
    if not isinstance(saved_prov, Mapping) or not isinstance(current_prov, Mapping):
        return "unverified"
    for key in RETRACE_PROVENANCE_KEYS:
        if key not in saved_prov or key not in current_prov:
            return "unverified"
        if not _available_identity(saved_prov[key]) or not _available_identity(current_prov[key]):
            return "unverified"
        if saved_prov[key] != current_prov[key]:
            return "unverified"
    if saved_config["backend"] in ("cpp", "native"):
        # A package revision is not enough to identify a rebuilt native
        # extension or an independently updated, pinned GRITE engine.
        for key in ("grite", "native"):
            if key not in saved_prov or key not in current_prov:
                return "unverified"
            if not _available_identity(saved_prov[key]) or not _available_identity(current_prov[key]):
                return "unverified"
            if saved_prov[key] != current_prov[key]:
                return "unverified"
        binary = saved_prov["native"]
        if (not isinstance(binary, str) or len(binary) != 64
                or any(c not in "0123456789abcdef" for c in binary)):
            return "unverified"
        engine = saved_prov["grite"]
        if (not isinstance(engine, Mapping) or engine.get("name") != "GRITE"
                or not isinstance(engine.get("version"), str)
                or not engine["version"]
                or not isinstance(engine.get("revision"), str)
                or len(engine["revision"]) != 40
                or any(c not in "0123456789abcdef" for c in engine["revision"])):
            return "unverified"
    return "verified"


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestError(f"{path.name} must be a readable JSON object") from exc
    if not isinstance(payload, dict):
        raise ManifestError(f"{path.name} must be a JSON object")
    return payload


def _archive_paths(path: Path) -> tuple[Path, Path]:
    path = Path(path)
    if path.is_dir():
        return path, path / FIELDS_ARCHIVE_NAME
    if path.name == FIELDS_ARCHIVE_NAME or path.suffix == ".npz":
        return path.parent, path
    raise ManifestError("archive path must be a run directory or a .npz file")


def load_archive(path: str | Path, *, require_complete: bool = False) -> LoadedArchive:
    """Load an archive, treating embedded ``config_json`` as authoritative.

    A sidecar ``config.json`` or ``run_status.json`` ``run_id`` that
    disagrees with the archive is rejected so mixed generations cannot
    be displayed together. Legacy archives without ``manifest_json``
    remain readable.
    """
    directory, archive_path = _archive_paths(Path(path))
    if not archive_path.is_file():
        raise ManifestError(f"missing archive: {archive_path}")
    with np.load(archive_path, allow_pickle=False) as handle:
        arrays = {name: handle[name] for name in handle.files}
    if "config_json" not in arrays:
        raise ManifestError("archive is missing embedded config_json")
    try:
        config = json.loads(_npz_text(arrays["config_json"]))
    except json.JSONDecodeError as exc:
        raise ManifestError("embedded config_json must be valid JSON") from exc
    if not isinstance(config, dict):
        raise ManifestError("embedded config_json must be a JSON object")

    sidecar = None
    sidecar_path = directory / CONFIG_SIDECAR_NAME
    if sidecar_path.is_file():
        sidecar = _read_json_object(sidecar_path)
        if sidecar != config:
            raise ManifestError(
                "sidecar config.json does not match embedded config_json"
            )

    status = None
    status_path = directory / STATUS_NAME
    if status_path.is_file():
        status = _read_json_object(status_path)
        status_run_id = status.get("run_id")
        sidecar_run_id = None if sidecar is None else sidecar.get("run_id")
        config_run_id = config.get("run_id")
        ids = [item for item in (status_run_id, sidecar_run_id, config_run_id) if item is not None]
        if ids and len(set(ids)) != 1:
            raise ManifestError("run_id mismatch between archive, sidecar and run status")
        if require_complete and status.get("state") != "completed":
            raise ManifestError("run is not marked completed")

    if require_complete and not sidecar_path.is_file():
        raise ManifestError("completed runs require sidecar config.json")

    legacy = "manifest_json" not in arrays
    if legacy:
        manifest = infer_legacy_manifest(arrays)
    else:
        manifest = parse_manifest_json(_npz_text(arrays["manifest_json"]))
        declared = set(manifest["fields"])
        present = set(arrays) - METADATA_KEYS
        missing = sorted(declared - present)
        if missing:
            raise ManifestError("manifest fields missing from archive: " + ", ".join(missing))
        undeclared = sorted(present - declared)
        if undeclared:
            raise ManifestError(
                "archive arrays missing from manifest fields: " + ", ".join(undeclared)
            )
        for capability in manifest["capabilities"]:
            absent = [
                name for name in required_capability_fields(capability) if name not in present
            ]
            if absent:
                raise ManifestError(
                    f"{capability} archive is missing fields: " + ", ".join(absent)
                )

    return LoadedArchive(
        path=archive_path,
        arrays=arrays,
        config=config,
        manifest=manifest,
        legacy=legacy,
        sidecar_config=sidecar,
        run_status=status,
    )


def write_archive(
    path: str | Path,
    arrays: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any] | None = None,
    capabilities: Iterable[str] | None = None,
    physical_scale: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write ``fields.npz`` with embedded ``config_json`` and ``manifest_json``."""
    archive_path = Path(path)
    payload = {name: arrays[name] for name in arrays if name not in METADATA_KEYS}
    resolved_manifest = (
        validate_manifest(manifest)
        if manifest is not None
        else build_manifest(
            payload, capabilities=capabilities, physical_scale=physical_scale
        )
    )
    config_json = json.dumps(dict(config), indent=2, allow_nan=False) + "\n"
    np.savez_compressed(
        archive_path,
        config_json=config_json,
        manifest_json=dumps_manifest(resolved_manifest),
        **payload,
    )
    return resolved_manifest
