"""Optional Qt extra must never be required by core imports."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

from simularity.viewer.qt.deps import UI_EXTRA_MESSAGE


def test_pyproject_ui_extra_declares_pyside6():
    pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["optional-dependencies"]
    assert "ui" in extras
    assert any(item.lower().startswith("pyside6") for item in extras["ui"])
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    assert all("pyside6" not in item.lower() for item in project["dependencies"])


def test_import_simularity_never_imports_pyside6():
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            "import simularity, simularity.cli, simularity.viewer, simularity.viewer.qt, sys; "
            "assert 'PySide6' not in sys.modules; "
            "assert 'PySide6.QtWidgets' not in sys.modules",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 0, probe.stderr + probe.stdout


def test_view_cli_reports_missing_ui_extra():
    script = r"""
import sys

class BlockPySide6:
    def find_spec(self, name, path, target=None):
        if name == "PySide6" or name.startswith("PySide6."):
            raise ModuleNotFoundError(name)
        return None

sys.meta_path.insert(0, BlockPySide6())
from simularity.cli import main
try:
    main(["view"])
except SystemExit as exc:
    raise SystemExit(exc.code)
"""
    probe = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
    )
    assert probe.returncode == 2
    err = probe.stderr + probe.stdout
    assert "PySide6" in err
    assert "simularity[ui]" in err
    assert UI_EXTRA_MESSAGE.split(":")[0] in err
