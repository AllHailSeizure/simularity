"""Packaged JSON Schema documents for archive manifests and sequences."""

from __future__ import annotations

import json
from importlib.resources import files

MANIFEST_V1_SCHEMA_NAME = "manifest.v1.schema.json"
SEQUENCE_V1_SCHEMA_NAME = "sequence.v1.schema.json"


def _schema_bytes(name: str) -> bytes:
    return files(__package__).joinpath(name).read_bytes()


def _schema_text(name: str) -> str:
    return files(__package__).joinpath(name).read_text(encoding="utf-8")


def _load_schema(name: str, label: str) -> dict:
    payload = json.loads(_schema_text(name))
    if not isinstance(payload, dict):
        raise ValueError(f"{label} schema must be a JSON object")
    return payload


def manifest_schema_bytes() -> bytes:
    """Return the canonical ``manifest_json`` schema as UTF-8 bytes."""
    return _schema_bytes(MANIFEST_V1_SCHEMA_NAME)


def manifest_schema_text() -> str:
    """Return the canonical ``manifest_json`` schema as text."""
    return _schema_text(MANIFEST_V1_SCHEMA_NAME)


def load_manifest_schema() -> dict:
    """Load ``manifest.v1.schema.json`` through ``importlib.resources``."""
    return _load_schema(MANIFEST_V1_SCHEMA_NAME, "manifest")


def sequence_schema_bytes() -> bytes:
    """Return the canonical sequence schema as UTF-8 bytes."""
    return _schema_bytes(SEQUENCE_V1_SCHEMA_NAME)


def sequence_schema_text() -> str:
    """Return the canonical sequence schema as text."""
    return _schema_text(SEQUENCE_V1_SCHEMA_NAME)


def load_sequence_schema() -> dict:
    """Load ``sequence.v1.schema.json`` through ``importlib.resources``."""
    return _load_schema(SEQUENCE_V1_SCHEMA_NAME, "sequence")
