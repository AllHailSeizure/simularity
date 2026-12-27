"""Backend selection for physical-sky sampling and star projection.

``backend="python"`` is the NumPy/SciPy reference. ``backend="cpp"`` uses the
C++20 helpers in ``simularity.ks._native``. The default is ``cpp`` when the
native extension exports the sky helpers, otherwise ``python``.
"""

from __future__ import annotations

from simularity.ks.backend import native_module

BACKEND_PYTHON = "python"
BACKEND_CPP = "cpp"
BACKENDS = (BACKEND_PYTHON, BACKEND_CPP)


def native_available() -> bool:
    try:
        native = native_module()
    except ImportError:
        return False
    return hasattr(native, "sample_sky_xyz") and hasattr(native, "project_stars_quads")


def default_backend() -> str:
    return BACKEND_CPP if native_available() else BACKEND_PYTHON


def require_backend(backend: str | None) -> str:
    if backend is None:
        backend = default_backend()
    if backend not in BACKENDS:
        raise ValueError("backend must be 'python' or 'cpp'")
    if backend == BACKEND_CPP and not native_available():
        raise ImportError(
            "backend='cpp' requires the compiled simularity.ks._native sky helpers"
        )
    return backend


def default_workers(requested: int | None = None) -> int:
    import os

    if requested is not None:
        if requested < 1:
            raise ValueError("workers must be at least 1")
        return int(requested)
    return os.cpu_count() or 1
