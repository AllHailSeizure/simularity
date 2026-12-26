"""Optional Qt desktop shell for Load and Setup.

Importing this package does not import PySide6. The desktop window is
created only by :func:`run_view`, which requires the ``simularity[ui]``
extra.
"""

from __future__ import annotations

from pathlib import Path

from simularity.viewer.qt.deps import UI_EXTRA_MESSAGE, pyside6_available, require_pyside6

__all__ = [
    "UI_EXTRA_MESSAGE",
    "pyside6_available",
    "require_pyside6",
    "run_view",
]


def run_view(path: str | Path | None = None) -> int:
    """Open the Qt desktop viewer, optionally loading ``path``."""
    require_pyside6()
    from simularity.viewer.qt.window import launch_app

    return launch_app(path)
