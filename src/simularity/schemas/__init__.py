"""Packaged JSON Schema documents for archive manifests."""

from __future__ import annotations

import json
from importlib.resources import files

MANIFEST_V1_SCHEMA_NAME = "manifest.v1.schema.json"


def manifest_schema_bytes() -> bytes:
    """Return the canonical ``manifest_json`` schema as UTF-8 bytes."""
    return files(__package__).joinpath(MANIFEST_V1_SCHEMA_NAME).read_bytes()


def manifest_schema_text() -> str:
    """Return the canonical ``manifest_json`` schema as text."""
    return manifest_schema_bytes().decode("utf-8")


def load_manifest_schema() -> dict:
    """Load ``manifest.v1.schema.json`` through ``importlib.resources``."""
    payload = json.loads(manifest_schema_text())
    if not isinstance(payload, dict):
        raise ValueError("manifest schema must be a JSON object")
    return payload
