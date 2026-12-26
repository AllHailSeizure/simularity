"""Verify package version declarations stay aligned with pyproject.toml."""

from __future__ import annotations

from pathlib import Path
import tomllib

import simularity
import simularity.bl.geodesic as geodesic


def test_package_version_matches_pyproject() -> None:
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    expected = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
    assert simularity.__version__ == expected
    assert geodesic.__version__ == expected
