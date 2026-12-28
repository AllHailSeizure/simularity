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
BACKEND_NATIVE = "native"
BACKEND_AUTO = "auto"
BACKENDS = (BACKEND_PYTHON, BACKEND_CPP)
GRMHD_BACKENDS = (BACKEND_AUTO, BACKEND_NATIVE, BACKEND_PYTHON, BACKEND_CPP)


def native_available() -> bool:
    try:
        native = native_module()
    except ImportError:
        return False
    return hasattr(native, "render_transfer_batch")


def native_grmhd_available() -> bool:
    try:
        native = native_module()
    except ImportError:
        return False
    return hasattr(native, "GrmhdMedium") and hasattr(native, "render_transfer_batch")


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


def resolve_grmhd_backend(backend: str | None, medium=None) -> str:
    """Resolve GRMHD ``auto`` / ``native`` / ``python`` onto the transfer backends.

    A custom Python plasma or electron distribution stays on the Python path.
    ``native`` and ``cpp`` both select the C++20 volumetric integrator.
    """
    if backend is not None and backend not in GRMHD_BACKENDS:
        raise ValueError("backend must be 'auto', 'native' or 'python'")
    if medium is not None and grmhd_custom_emission(medium):
        return BACKEND_PYTHON
    if backend is None or backend == BACKEND_AUTO:
        return BACKEND_CPP if native_grmhd_available() else BACKEND_PYTHON
    if backend in (BACKEND_NATIVE, BACKEND_CPP):
        if not native_grmhd_available():
            raise ImportError(
                "backend='native' requires the compiled simularity.ks._native extension"
            )
        return BACKEND_CPP
    if backend == BACKEND_PYTHON:
        return BACKEND_PYTHON
    raise ValueError("backend must be 'auto', 'native' or 'python'")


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
    if (
        type(emission) is not ThermalSynchrotronEmission
        and type(emission) is not KappaSynchrotronEmission
    ):
        return False
    return emission.geometry == medium.plasma.geometry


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


def _native_grmhd_emission(medium) -> bool:
    from simularity.transfer.synchrotron import ThermalSynchrotronEmission

    emission = medium.emission
    return (
        type(emission) is ThermalSynchrotronEmission
        and emission.geometry == medium.plasma.geometry
    )


def _native_mad_medium(medium) -> bool:
    from simularity.transfer.grmhd.mad import MadJetSheathMedium, MadJetSheathPlasma
    from simularity.transfer.synchrotron import KappaSynchrotronEmission, ThermalSynchrotronEmission

    if type(medium) is not MadJetSheathMedium or type(medium.plasma) is not MadJetSheathPlasma:
        return False
    if (type(medium.emission) not in (ThermalSynchrotronEmission, KappaSynchrotronEmission)
            or medium.emission.geometry != medium.plasma.geometry):
        return False
    # Mutable model instances may replace hooks without changing class. The
    # native specialization only represents the unmodified built-in methods.
    for obj, hooks in (
        (medium.plasma, ("native_coordinates", "interpolated_primitives", "_sample_at_native",
                         "_preflight_emission", "_emission_allowed", "_vacuum", "fluid_state")),
        (medium, ("fluid_state", "coefficients")),
        (medium.emission, ("coefficients",)),
    ):
        if any(name in vars(obj) for name in hooks):
            return False
    # Older compiled extensions lack the actual sheath selection. Never use
    # their ordinary thermal GRMHD specialization for this model.
    return native_grmhd_available() and hasattr(native_module(), "GrmhdSheathCuts")


def grmhd_custom_emission(medium) -> bool:
    """Whether a Python GRMHD fluid or emission model needs reference transfer."""
    from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma

    if not isinstance(medium, GrmhdMedium):
        return False
    if _native_mad_medium(medium):
        return False
    return (type(medium) is not GrmhdMedium or type(medium.plasma) is not GrmhdPlasma
            or not _native_grmhd_emission(medium))


def native_grmhd_medium(medium):
    from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma

    from simularity.transfer.synchrotron import KappaSynchrotronEmission

    mad = _native_mad_medium(medium)
    if not mad:
        if type(medium) is not GrmhdMedium or type(medium.plasma) is not GrmhdPlasma:
            raise ValueError("custom GRMHD plasma or medium requires Python transfer")
        if not _native_grmhd_emission(medium):
            raise ValueError("custom GRMHD electron distribution requires Python transfer")
    native = native_module()
    plasma = medium.plasma
    dump = plasma.dump
    coords = dump.coords
    geometry = native.Geometry(plasma.geometry.M, plasma.geometry.a, plasma.geometry.charge)
    primitives = dump.primitives
    options = {"gamma_proton": float(plasma.gamma_proton)}
    if mad:
        options["sheath"] = native.GrmhdSheathCuts(
            plasma.sigma_min, plasma.sigma_max, plasma.polar_axis_min_rad,
            plasma.density_floor_factor, plasma.energy_floor_factor,
        )
        if type(medium.emission) is KappaSynchrotronEmission:
            options.update(kappa=medium.emission.kappa, kappa_width=medium.emission.kappa_width)
    return native.GrmhdMedium(
        primitives,
        coords.system,
        float(coords.a),
        float(coords.hslope),
        float(coords.r0),
        float(coords.startx1),
        float(coords.poly_xt),
        float(coords.poly_alpha),
        float(coords.mks_smooth),
        float(coords.mass),
        int(dump.n1),
        int(dump.n2),
        int(dump.n3),
        float(dump.startx[0]),
        float(dump.startx[1]),
        float(dump.startx[2]),
        float(dump.dx[0]),
        float(dump.dx[1]),
        float(dump.dx[2]),
        float(dump.r_in),
        float(dump.r_out),
        float(dump.gamma),
        geometry,
        float(plasma.mass_msun),
        float(plasma.m_unit_g),
        float(plasma.r_high),
        float(plasma.r_low),
        float(plasma.sigma_cut),
        float(plasma.gamma_electron),
        **options,
    )


def native_medium(medium):
    from simularity.transfer.gold2020 import GoldAnalyticMedium
    from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma
    from simularity.transfer.riaf import RiafMedium, RiafPlasma
    from simularity.transfer.jet import ParabolicJetMedium, ParabolicJetPlasma
    from simularity.transfer.synchrotron import KappaSynchrotronEmission

    # The exact native model represents only unmodified built-in fluid and
    # electron distribution hooks. Custom callbacks remain on PyTransferMedium.
    use_native_jet = (
        type(medium) is ParabolicJetMedium and type(medium.plasma) is ParabolicJetPlasma
        and type(medium._emission) is KappaSynchrotronEmission
        and medium._emission.geometry == medium.plasma.geometry
        and medium._emission.kappa == medium.kappa and medium._emission.kappa_width is None
        and not any(name in vars(medium.plasma) for name in (
            "fluid_state", "electron_density", "flux_label", "_vacuum", "psi_edge", "omega_f_m",
        ))
        and not any(name in vars(medium) for name in ("fluid_state", "coefficients"))
        and "coefficients" not in vars(medium._emission)
        and hasattr(native_module(), "ParabolicJetMedium")
    )
    if use_native_jet:
        native = native_module()
        plasma = medium.plasma
        geometry = native.Geometry(plasma.geometry.M, plasma.geometry.a, plasma.geometry.charge)
        native_plasma = native.ParabolicJetPlasma(geometry)
        for name in ("r_max", "z_min", "r_ref", "n_e0", "n_index", "theta_e0",
                     "theta_index", "b0", "field_rotation_fraction", "parallel_beta", "sheath_inner_flux"):
            setattr(native_plasma, name, getattr(plasma, name))
        return native.ParabolicJetMedium(native_plasma, medium.kappa)

    if type(medium) is GoldAnalyticMedium:
        return native_gold_medium(medium)
    if (
        type(medium) is RiafMedium
        and type(medium.plasma) is RiafPlasma
        and _native_riaf_emission(medium)
    ):
        return native_riaf_medium(medium)
    if _native_mad_medium(medium):
        return native_grmhd_medium(medium)
    if (
        type(medium) is GrmhdMedium
        and type(medium.plasma) is GrmhdPlasma
        and _native_grmhd_emission(medium)
        and native_grmhd_available()
    ):
        return native_grmhd_medium(medium)
    from simularity.transfer.fluid import FluidState
    return native_module().PyTransferMedium(medium, FluidState)


def native_camera(observer):
    return native_observer(observer)
