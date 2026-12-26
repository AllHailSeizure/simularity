"""Backend selection for volumetric radiative transfer.

``backend="python"`` is the NumPy/SciPy reference. ``backend="cpp"`` uses the
C++20 Kerr–Schild engine. The default is ``cpp`` when the native extension
is importable, otherwise ``python``. Requesting ``cpp`` without the extension
raises ``ImportError``.
"""

from __future__ import annotations

from simularity.ks.backend import native_module, native_observer

BACKEND_PYTHON = "python"
BACKEND_CPP = "cpp"
BACKENDS = (BACKEND_PYTHON, BACKEND_CPP)


def native_available() -> bool:
    try:
        native = native_module()
    except ImportError:
        return False
    return hasattr(native, "render_transfer_batch")


def default_backend() -> str:
    return BACKEND_CPP if native_available() else BACKEND_PYTHON


def require_backend(backend: str | None) -> str:
    if backend is None:
        backend = default_backend()
    if backend not in BACKENDS:
        raise ValueError("backend must be 'python' or 'cpp'")
    if backend == BACKEND_CPP and not native_available():
        raise ImportError(
            "backend='cpp' requires the compiled simularity.ks._native extension"
        )
    return backend


def native_gold_medium(medium):
    native = native_module()
    spec = medium.spec
    return native.GoldAnalyticMedium(
        int(spec.index),
        float(spec.absorption),
        float(spec.spectral_index),
        float(spec.scale_height),
        float(spec.ell0),
        float(spec.spin),
        float(medium.r_max),
        float(medium.cn0),
        float(medium.nu_pivot_hz),
    )


def _native_riaf_emission(medium) -> bool:
    from simularity.transfer.synchrotron import (
        KappaSynchrotronEmission,
        ThermalSynchrotronEmission,
    )

    emission = medium.emission
    if emission.geometry != medium.plasma.geometry:
        return False
    return type(emission) is ThermalSynchrotronEmission or type(emission) is KappaSynchrotronEmission


def native_riaf_medium(medium):
    from simularity.transfer.synchrotron import KappaSynchrotronEmission

    native = native_module()
    plasma = medium.plasma
    geometry = native.Geometry(plasma.geometry.M, plasma.geometry.a, plasma.geometry.charge)
    native_plasma = native.RiafPlasma(geometry)
    for name in (
        "n_e0",
        "n_index",
        "theta_e0",
        "theta_index",
        "scale_height",
        "r_ref",
        "r_max",
        "kappa_k",
        "kappa_ff",
        "b_geometry",
        "b_norm",
        "b0",
        "b_index",
        "plasma_beta",
        "ion_temperature_ratio",
        "helical_pitch",
        "horizon_gap",
    ):
        setattr(native_plasma, name, getattr(plasma, name))
    native_plasma.validate()
    emission = medium.emission
    if type(emission) is KappaSynchrotronEmission:
        return native.RiafMedium(native_plasma, emission.kappa, emission.kappa_width)
    return native.RiafMedium(native_plasma)


def native_medium(medium):
    from simularity.transfer.gold2020 import GoldAnalyticMedium
    from simularity.transfer.riaf import RiafMedium, RiafPlasma

    if type(medium) is GoldAnalyticMedium:
        return native_gold_medium(medium)
    if (
        type(medium) is RiafMedium
        and type(medium.plasma) is RiafPlasma
        and _native_riaf_emission(medium)
    ):
        return native_riaf_medium(medium)
    return native_module().PyTransferMedium(medium)


def native_camera(observer):
    return native_observer(observer)
