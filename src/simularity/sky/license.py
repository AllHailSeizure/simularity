"""License checks for pinned sky maps.

Physical-sky backgrounds must be Public Domain or CC BY 4.0. Any
NonCommercial Creative Commons license, including ``CC BY-NC``, is
rejected.
"""

from __future__ import annotations

import re

_NC = re.compile(r"(?:^|[^A-Z])(?:CC[\s-]*)?BY[\s-]*NC|NON[\s-]*COMMERCIAL|\bNC\b", re.I)
_PUBLIC_DOMAIN = re.compile(
    r"PUBLIC[\s-]*DOMAIN|CC0|NASA MEDIA|NOT SUBJECT TO COPYRIGHT",
    re.I,
)
_CC_BY_40 = re.compile(r"CC[\s-]*BY[\s-]*4(?:\.0)?(?![\s-]*NC)", re.I)


def normalize_license(license_text: str) -> str:
    """Collapse license text for comparisons."""
    if not isinstance(license_text, str) or not license_text.strip():
        raise ValueError("license must be a non-empty string")
    return " ".join(license_text.split())


def is_noncommercial_license(license_text: str) -> bool:
    """True when the license is a Creative Commons NonCommercial variant."""
    text = normalize_license(license_text)
    return _NC.search(text) is not None


def is_allowed_sky_map_license(license_text: str) -> bool:
    """True for Public Domain or CC BY 4.0, and never for CC BY-NC."""
    text = normalize_license(license_text)
    if is_noncommercial_license(text):
        return False
    return _PUBLIC_DOMAIN.search(text) is not None or _CC_BY_40.search(text) is not None


def require_allowed_sky_map_license(license_text: str) -> str:
    """Return the normalized license or raise if it is not permitted."""
    text = normalize_license(license_text)
    if is_noncommercial_license(text):
        raise ValueError(f"sky map license {text!r} is NonCommercial and is not allowed")
    if not is_allowed_sky_map_license(text):
        raise ValueError(
            f"sky map license {text!r} must be Public Domain or CC BY 4.0"
        )
    return text
