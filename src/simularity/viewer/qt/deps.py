"""Optional PySide6 dependency guard for the desktop viewer.

``import simularity`` and the headless ``simularity.viewer`` package never
import Qt. ``simularity view`` loads PySide6 only when the command runs.
"""

from __future__ import annotations

UI_EXTRA_MESSAGE = (
    "PySide6 is required for `simularity view`. "
    "Install the optional UI extra with: pip install 'simularity[ui]'"
)


def pyside6_available() -> bool:
    """True when the optional PySide6 extra can be imported."""
    try:
        import PySide6  # noqa: F401
    except ImportError:
        return False
    return True


def require_pyside6():
    """Import PySide6 or raise a clean optional-dependency error."""
    try:
        import PySide6
    except ImportError as exc:
        raise ImportError(UI_EXTRA_MESSAGE) from exc
    return PySide6
