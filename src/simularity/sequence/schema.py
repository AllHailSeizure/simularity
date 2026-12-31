"""Dependency-free validation of the pure-KS sequence document.

Runtime checks use the standard library and the packaged
``sequence.v1.schema.json`` catalog. ``jsonschema`` is not a runtime
dependency. JSON numbers must be finite; NaN and infinities are rejected
even though Python's ``json`` module can emit them.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Mapping

from simularity.schemas import load_sequence_schema

SEQUENCE_SCHEMA_VERSION = 1
FRAME_KEYS = ("T", "x", "y", "z", "u_ks", "e1_ks", "e2_ks", "e3_ks", "scene")
TETRAD_KEYS = ("u_ks", "e1_ks", "e2_ks", "e3_ks")
COORDINATE_KEYS = ("T", "x", "y", "z")
SCENE_KEYS = ("M", "spin", "charge", "disc", "sky", "grmhd")
DISC_KEYS = ("enabled", "r_out")
SKY_KEYS = ("catalog", "map", "catalog_sha256", "map_sha256",
            "map_star_subtracted", "max_refinement_depth",
            "refinement_distortion", "refinement_ray_budget")
GRMHD_CALIBRATION_KEYS = (
    "mass_msun", "distance_pc", "m_unit_g", "freq_hz",
    "r_high", "r_low", "sigma_cut",
)
GRMHD_HEATING_MODEL = "moscibrodzka_species_v1"
GRMHD_SPECIES_KEYS = ("gamma_proton", "gamma_electron")
GRMHD_HEATING_KEYS = ("heating_model", *GRMHD_SPECIES_KEYS)
GRMHD_KEYS = ("path", "time", *GRMHD_CALIBRATION_KEYS, *GRMHD_HEATING_KEYS)

_SCHEMA = load_sequence_schema()


class SequenceError(ValueError):
    """A sequence document or frame state is invalid."""


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and not isinstance(value, bool)


def _finite_number(value: Any, label: str) -> float:
    if not _is_number(value) or not math.isfinite(value):
        raise SequenceError(f"{label} must be a finite number")
    return float(value)


def _require_object(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise SequenceError(f"{label} must be a JSON object")
    return value


def _reject_unknown(payload: Mapping[str, Any], allowed: tuple[str, ...] | frozenset[str], label: str) -> None:
    extra = payload.keys() - set(allowed)
    if extra:
        raise SequenceError(f"unknown {label} fields: {', '.join(sorted(extra))}")


def _ks_vector(value: Any, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        raise SequenceError(f"{label} must be a 4-component Kerr-Schild vector")
    return [_finite_number(component, f"{label}[{index}]") for index, component in enumerate(value)]


def _validate_disc(disc: Any) -> dict[str, Any]:
    payload = _require_object(disc, "scene.disc")
    _reject_unknown(payload, DISC_KEYS, "scene.disc")
    validated: dict[str, Any] = {}
    if "enabled" in payload:
        if type(payload["enabled"]) is not bool:
            raise SequenceError("scene.disc.enabled must be a boolean")
        validated["enabled"] = payload["enabled"]
    if "r_out" in payload:
        r_out = _finite_number(payload["r_out"], "scene.disc.r_out")
        if r_out <= 0.0:
            raise SequenceError("scene.disc.r_out must be positive")
        validated["r_out"] = r_out
    return validated


def _validate_sky(sky: Any) -> dict[str, Any]:
    payload = _require_object(sky, "scene.sky")
    _reject_unknown(payload, SKY_KEYS, "scene.sky")
    validated: dict[str, Any] = {}
    for key in ("catalog", "map"):
        if key in payload:
            value = payload[key]
            if not isinstance(value, str) or not value:
                raise SequenceError(f"scene.sky.{key} must be a non-empty string")
            validated[key] = value
    for key in ("catalog_sha256", "map_sha256"):
        if key in payload:
            value = payload[key]
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-fA-F]{64}", value) is None:
                raise SequenceError(f"scene.sky.{key} must be a SHA-256 hex digest")
            validated[key] = value
    if "map_star_subtracted" in payload:
        if type(payload["map_star_subtracted"]) is not bool:
            raise SequenceError("scene.sky.map_star_subtracted must be a boolean")
        validated["map_star_subtracted"] = payload["map_star_subtracted"]
    for key, lower, upper in (("max_refinement_depth", 0, 12),
                              ("refinement_ray_budget", 1, None)):
        if key in payload:
            value = payload[key]
            if type(value) is not int or value < lower or (upper is not None and value > upper):
                raise SequenceError(f"scene.sky.{key} is outside its integer bounds")
            validated[key] = value
    if "refinement_distortion" in payload:
        value = _finite_number(payload["refinement_distortion"], "scene.sky.refinement_distortion")
        if not 0.0 < value < 1.0:
            raise SequenceError("scene.sky.refinement_distortion must be in (0, 1)")
        validated["refinement_distortion"] = value
    return validated


def validate_grmhd_heating(
    payload: Mapping[str, Any], *, required: bool = False,
) -> dict[str, Any]:
    """Validate the explicit heating identity, without inferring archive defaults."""
    if required and any(key not in payload for key in GRMHD_HEATING_KEYS):
        raise SequenceError("archive lacks explicit GRMHD species heating calibration")
    validated: dict[str, Any] = {}
    if "heating_model" in payload:
        if payload["heating_model"] != GRMHD_HEATING_MODEL:
            raise SequenceError("unsupported GRMHD heating_model")
        validated["heating_model"] = GRMHD_HEATING_MODEL
    for key in GRMHD_SPECIES_KEYS:
        if key in payload:
            value = _finite_number(payload[key], f"scene.grmhd.{key}")
            if value <= 1.0:
                raise SequenceError(f"scene.grmhd.{key} must exceed 1")
            validated[key] = value
    return validated


def _validate_grmhd(grmhd: Any) -> dict[str, Any]:
    payload = _require_object(grmhd, "scene.grmhd")
    _reject_unknown(payload, GRMHD_KEYS, "scene.grmhd")
    if "path" not in payload:
        raise SequenceError("scene.grmhd.path is required")
    path = payload["path"]
    if not isinstance(path, str) or not path:
        raise SequenceError("scene.grmhd.path must be a non-empty string")
    validated: dict[str, Any] = {"path": path}
    if "time" in payload:
        validated["time"] = _finite_number(payload["time"], "scene.grmhd.time")
    for key in GRMHD_CALIBRATION_KEYS:
        if key in payload:
            value = _finite_number(payload[key], f"scene.grmhd.{key}")
            if value <= 0.0:
                raise SequenceError(f"scene.grmhd.{key} must be positive")
            validated[key] = value
    validated.update(validate_grmhd_heating(payload))
    return validated


def validate_scene(scene: Any) -> dict[str, Any]:
    """Validate one per-frame scene override object."""
    payload = _require_object(scene, "scene")
    _reject_unknown(payload, SCENE_KEYS, "scene")
    validated: dict[str, Any] = {}
    for key in ("M", "spin", "charge"):
        if key in payload:
            validated[key] = _finite_number(payload[key], f"scene.{key}")
    if "M" in validated and validated["M"] < 0.0:
        raise SequenceError("scene.M must be non-negative")
    if "disc" in payload:
        validated["disc"] = _validate_disc(payload["disc"])
    if "sky" in payload:
        validated["sky"] = _validate_sky(payload["sky"])
    if "grmhd" in payload:
        validated["grmhd"] = _validate_grmhd(payload["grmhd"])
    return validated


def validate_frame(frame: Any, *, index: int | None = None) -> dict[str, Any]:
    """Validate one pure-KS frame state."""
    label = "frame" if index is None else f"frames[{index}]"
    payload = _require_object(frame, label)
    missing = [key for key in FRAME_KEYS if key not in payload]
    if missing:
        raise SequenceError(f"{label} is missing required keys: {', '.join(missing)}")
    _reject_unknown(payload, FRAME_KEYS, label)
    validated: dict[str, Any] = {
        key: _finite_number(payload[key], f"{label}.{key}") for key in COORDINATE_KEYS
    }
    for key in TETRAD_KEYS:
        validated[key] = _ks_vector(payload[key], f"{label}.{key}")
    validated["scene"] = validate_scene(payload["scene"])
    return validated


def validate_sequence(sequence: Any) -> dict[str, Any]:
    """Validate a sequence document against the version-1 contract."""
    payload = _require_object(sequence, "sequence")
    extra = payload.keys() - {"schema_version", "frames"}
    if extra:
        raise SequenceError(f"unknown sequence fields: {', '.join(sorted(extra))}")
    version = payload.get("schema_version")
    if type(version) is not int or version != SEQUENCE_SCHEMA_VERSION:
        raise SequenceError(f"sequence schema_version must be {SEQUENCE_SCHEMA_VERSION}")
    frames = payload.get("frames")
    if not isinstance(frames, list) or not frames:
        raise SequenceError("frames must be a non-empty list")
    return {
        "schema_version": SEQUENCE_SCHEMA_VERSION,
        "frames": [validate_frame(frame, index=index) for index, frame in enumerate(frames)],
    }


def dumps_sequence(sequence: Mapping[str, Any]) -> str:
    """Serialize a validated sequence as UTF-8 JSON text."""
    validated = validate_sequence(sequence)
    return json.dumps(validated, indent=2, allow_nan=False) + "\n"


def parse_sequence_json(text: str) -> dict[str, Any]:
    """Parse and validate a sequence JSON string."""
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise SequenceError("sequence must be valid JSON") from exc
    return validate_sequence(payload)


def sequence_schema() -> dict[str, Any]:
    """Return the packaged sequence schema object."""
    return dict(_SCHEMA)


def resolve_scene_paths(scene: Mapping[str, Any], *, base: Path) -> dict[str, Any]:
    """Normalize local assets without reading, fetching or changing the scene."""
    normalized = dict(scene)
    for kind, keys in (("grmhd", ("path",)), ("sky", ("catalog", "map"))):
        value = scene.get(kind)
        if isinstance(value, Mapping):
            normalized[kind] = dict(value)
            for key in keys:
                path = value.get(key)
                if isinstance(path, str):
                    normalized[kind][key] = str((base / path).resolve())
    return normalized
