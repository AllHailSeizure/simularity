"""Headless finite-``r_o`` human-eye radiometric camera.

The camera consumes per-pixel thin-disc fields ``(g, T_eff)`` or live
``(M_solar, mdot_eddington)`` temperatures, and/or linear CIE 1931
``sky_radiance_xyz``. It reports physical XYZ radiance and luminance
in ``cd m^-2``. Neutral-density, exposure and ocular glare are
post-processing controls and are never written into ``config.json``
or ``manifest_json``.

Resolved surface luminance is distance-invariant: it depends on
``g`` and ``T_eff`` only. Distant-observer flux conversion is not used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from simularity.instruments.eye.cie import (
    observed_blackbody_bolometric_radiance,
    observed_blackbody_xyz_and_scotopic,
    observed_temperature,
)
from simularity.instruments.eye.nd import nd_transmission, resolve_nd
from simularity.instruments.eye.psf import apply_ocular_psf
from simularity.instruments.eye.vision import (
    appearance_rgb,
    mesopic_luminance,
    mesopic_xyz,
    retinal_saturation_luminance,
    retinal_saturation_mask,
)
from simularity.manifest import LoadedArchive, ManifestError, load_archive

_G_SI = 6.67430e-11
_C_SI = 2.99792458e8
_SIGMA_SB = 5.670374419e-8
_M_SUN = 1.98847e30
_EDDINGTON_W_PER_MSUN = 1.26e31
_DEFAULT_EFFICIENCY = 0.1


@dataclass(frozen=True)
class EyeObservation:
    """Radiometric and appearance products of one eye-camera observation."""

    xyz: np.ndarray
    luminance_photopic: np.ndarray
    luminance_scotopic: np.ndarray
    luminance_mesopic: np.ndarray
    bolometric_radiance: np.ndarray
    rgb: np.ndarray
    saturated: np.ndarray
    nd: float
    transmission: float
    exposure: float
    glare: bool
    metadata: dict[str, Any]


def _require_positive(name: str, value: float) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a positive finite number")
    return number


def _as_image(array, name: str) -> np.ndarray:
    values = np.asarray(array, dtype=float)
    if values.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional image")
    return values


def _eddington_mdot(M_solar: float, *, efficiency: float = _DEFAULT_EFFICIENCY) -> float:
    mass = _require_positive("M_solar", M_solar)
    eta = _require_positive("efficiency", efficiency)
    return (mass * _EDDINGTON_W_PER_MSUN) / (eta * _C_SI ** 2)


def effective_temperature_k(
    radius,
    *,
    spin: float,
    M_solar: float,
    mdot_eddington: float,
    geometric_mass: float = 1.0,
) -> np.ndarray:
    """Physical thin-disc ``T_eff`` from live ``(M_solar, mdot_eddington)``."""
    from simularity.disc.flux import radiative_flux

    mass = _require_positive("M_solar", M_solar)
    rate = _require_positive("mdot_eddington", mdot_eddington)
    geom = _require_positive("geometric_mass", geometric_mass)
    radii = np.asarray(radius, dtype=float)
    temperature = np.zeros(radii.shape, dtype=float)
    valid = np.isfinite(radii) & (radii > 0.0)
    if not np.any(valid):
        return temperature
    flux_geom = np.asarray(
        radiative_flux(geom, float(spin), radii[valid], mdot=1.0),
        dtype=float,
    )
    flux_unit = flux_geom * (geom ** 2)
    mdot_kg_s = rate * _eddington_mdot(mass)
    mass_kg = mass * _M_SUN
    flux_si = flux_unit * (_C_SI ** 6 / _G_SI ** 2) * mdot_kg_s / (mass_kg ** 2)
    temperature[valid] = np.power(np.maximum(flux_si, 0.0) / _SIGMA_SB, 0.25)
    return temperature


def _caller_fov_rad(fov) -> float | None:
    """Interpret a caller-supplied field of view as radians."""
    if fov is None:
        return None
    value = float(fov)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("fov must be a positive finite angle in radians")
    return value


def _config_fov_rad(config: Mapping[str, Any] | None) -> float | None:
    """Convert a stored configuration FOV from degrees to radians."""
    if config is None or "fov" not in config:
        return None
    value = float(config["fov"])
    if not math.isfinite(value) or value <= 0.0:
        return None
    return math.radians(value)


def _unavailable_bolometric(shape: tuple[int, int]) -> np.ndarray:
    return np.full(shape, np.nan, dtype=float)


def _empty_like_xyz(shape: tuple[int, int]) -> np.ndarray:
    return np.zeros(shape + (3,), dtype=float)


def _finalise(
    xyz: np.ndarray,
    photopic: np.ndarray,
    scotopic: np.ndarray,
    bolometric: np.ndarray,
    *,
    nd,
    exposure: float,
    glare: bool,
    fov_rad: float | None,
    metadata: dict[str, Any],
) -> EyeObservation:
    nd_value = resolve_nd(nd)
    transmission = nd_transmission(nd_value)
    if not math.isfinite(exposure) or exposure < 0.0:
        raise ValueError("exposure must be a non-negative finite number")
    xyz_nd = np.asarray(xyz, dtype=float) * transmission
    photopic_nd = np.asarray(photopic, dtype=float) * transmission
    scotopic_nd = np.asarray(scotopic, dtype=float) * transmission
    bolo_nd = np.asarray(bolometric, dtype=float) * transmission
    bolometric_available = bool(np.all(np.isfinite(bolo_nd)))
    if glare:
        if fov_rad is None:
            raise ValueError("ocular glare requires an angular field of view")
        xyz_nd = apply_ocular_psf(xyz_nd, fov_rad, enabled=True)
        photopic_nd = apply_ocular_psf(photopic_nd, fov_rad, enabled=True)
        scotopic_nd = apply_ocular_psf(scotopic_nd, fov_rad, enabled=True)
        if bolometric_available:
            bolo_nd = apply_ocular_psf(bolo_nd, fov_rad, enabled=True)
    mesopic = mesopic_luminance(photopic_nd, scotopic_nd)
    adapted = mesopic_xyz(xyz_nd, photopic_nd, scotopic_nd)
    saturation = retinal_saturation_luminance()
    saturated = retinal_saturation_mask(photopic_nd, saturation=saturation)
    rgb = appearance_rgb(adapted, photopic_nd, exposure=exposure, saturation=saturation)
    payload = dict(metadata)
    payload.update(
        {
            "nd": nd_value,
            "transmission": transmission,
            "exposure": float(exposure),
            "glare": bool(glare),
            "saturation_cd_m2": saturation,
            "bolometric_available": bolometric_available,
        }
    )
    return EyeObservation(
        xyz=xyz_nd,
        luminance_photopic=photopic_nd,
        luminance_scotopic=scotopic_nd,
        luminance_mesopic=mesopic,
        bolometric_radiance=bolo_nd,
        rgb=rgb,
        saturated=saturated,
        nd=nd_value,
        transmission=transmission,
        exposure=float(exposure),
        glare=bool(glare),
        metadata=payload,
    )


def observe_thin_disc(
    g,
    *,
    T_eff=None,
    radius=None,
    hit=None,
    spin: float | None = None,
    M_solar: float | None = None,
    mdot_eddington: float | None = None,
    geometric_mass: float = 1.0,
    surface_radiance_xyz=None,
    delta_omega=None,
    nd=0.0,
    exposure: float = 1.0,
    glare: bool = False,
    fov=None,
    camera_radius=None,
) -> EyeObservation:
    """Observe resolved thin-disc pixels at finite observer radius.

    ``camera_radius`` is accepted for provenance only. Resolved surface
    luminance does not depend on observer radius or luminosity distance.
    """
    redshift = _as_image(g, "g")
    shape = redshift.shape
    mask = np.isfinite(redshift) & (redshift > 0.0)
    if hit is not None:
        mask &= np.asarray(hit, dtype=bool)
    temperature = None
    if T_eff is not None:
        temperature = _as_image(T_eff, "T_eff")
        if temperature.shape != shape:
            raise ValueError("T_eff must match the g image shape")
    elif radius is not None and M_solar is not None and mdot_eddington is not None:
        if spin is None:
            raise ValueError("live T_eff requires spin together with M_solar and mdot_eddington")
        temperature = effective_temperature_k(
            radius,
            spin=float(spin),
            M_solar=M_solar,
            mdot_eddington=mdot_eddington,
            geometric_mass=geometric_mass,
        )
        if temperature.shape != shape:
            raise ValueError("radius must match the g image shape")
    elif surface_radiance_xyz is None:
        raise ValueError(
            "thin-disc observation requires T_eff, live (M_solar, mdot_eddington), "
            "or resolved surface radiance"
        )

    xyz = _empty_like_xyz(shape)
    photopic = np.zeros(shape, dtype=float)
    scotopic = np.zeros(shape, dtype=float)
    bolometric = np.zeros(shape, dtype=float)
    if surface_radiance_xyz is not None:
        radiance = np.asarray(surface_radiance_xyz, dtype=float)
        if radiance.shape != shape + (3,):
            raise ValueError("surface_radiance_xyz must have shape (height, width, 3)")
        xyz[mask] = radiance[mask]
        photopic[mask] = radiance[mask, 1]
        # Without a spectrum, scotopic luminance follows photopic Y.
        scotopic[mask] = radiance[mask, 1]
        bolometric = _unavailable_bolometric(shape)
    else:
        valid = mask & np.isfinite(temperature) & (temperature > 0.0)
        if np.any(valid):
            xyz_valid, scotopic_valid = observed_blackbody_xyz_and_scotopic(
                redshift[valid], temperature[valid]
            )
            xyz[valid] = xyz_valid
            photopic[valid] = xyz_valid[..., 1]
            scotopic[valid] = scotopic_valid
            bolometric[valid] = observed_blackbody_bolometric_radiance(
                redshift[valid], temperature[valid]
            )

    metadata = {
        "source": "thin_disc",
        "camera_radius": None if camera_radius is None else float(np.asarray(camera_radius).reshape(-1)[0]),
        "delta_omega_present": delta_omega is not None,
        "distance_invariant": True,
    }
    if temperature is not None:
        metadata["T_obs"] = observed_temperature(redshift, temperature)
    return _finalise(
        xyz,
        photopic,
        scotopic,
        bolometric,
        nd=nd,
        exposure=exposure,
        glare=glare,
        fov_rad=_caller_fov_rad(fov),
        metadata=metadata,
    )


def observe_sky(
    sky_radiance_xyz,
    *,
    nd=0.0,
    exposure: float = 1.0,
    glare: bool = False,
    fov=None,
) -> EyeObservation:
    """Observe linear CIE 1931 ``sky_radiance_xyz`` in ``cd m^-2``."""
    radiance = np.asarray(sky_radiance_xyz, dtype=float)
    if radiance.ndim != 3 or radiance.shape[-1] != 3:
        raise ValueError("sky_radiance_xyz must have shape (height, width, 3)")
    photopic = np.asarray(radiance[..., 1], dtype=float)
    scotopic = np.array(photopic, copy=True)
    bolometric = _unavailable_bolometric(photopic.shape)
    return _finalise(
        radiance,
        photopic,
        scotopic,
        bolometric,
        nd=nd,
        exposure=exposure,
        glare=glare,
        fov_rad=_caller_fov_rad(fov),
        metadata={"source": "physical_sky", "distance_invariant": True},
    )


def _archive_temperature(loaded: LoadedArchive, T_eff, M_solar, mdot_eddington):
    arrays = loaded.arrays
    if T_eff is not None:
        return np.asarray(T_eff, dtype=float)
    if "T_eff" in arrays:
        return np.asarray(arrays["T_eff"], dtype=float)
    if M_solar is None or mdot_eddington is None:
        return None
    if "r" not in arrays:
        raise ManifestError("live T_eff requires a saved radius field")
    scene = loaded.config.get("scene")
    if "frame_index" in loaded.config or isinstance(scene, Mapping) and "u_ks" in loaded.config:
        from simularity.sequence.state import scene_geometry

        geometry = scene_geometry(scene)
        geometric_mass = _require_positive("geometric_mass", geometry.M)
        # Sequence scene spin is the geometric Kerr length, whereas
        # effective_temperature_k expects signed dimensionless a/M.
        spin = geometry.a / geometric_mass
    else:
        spin = loaded.config.get("spin")
        if spin is None:
            raise ManifestError("live T_eff requires config spin")
        geometric_mass = 1.0
        if "geometric_mass" in arrays:
            geometric_mass = float(np.asarray(arrays["geometric_mass"]).reshape(-1)[0])
    return effective_temperature_k(
        arrays["r"],
        spin=float(spin),
        M_solar=M_solar,
        mdot_eddington=mdot_eddington,
        geometric_mass=geometric_mass,
    )


def observe_archive(
    archive: LoadedArchive | str | Path,
    *,
    T_eff=None,
    M_solar: float | None = None,
    mdot_eddington: float | None = None,
    nd=0.0,
    exposure: float = 1.0,
    glare: bool = False,
    fov=None,
) -> EyeObservation:
    """Observe a loaded thin-disc and/or physical-sky archive.

    ``manifest_json`` and ``config_json`` are read, never rewritten.
    ND, exposure and glare remain caller-side controls. In a combined
    archive, geometric thin-disc hits occult the background sky, even
    when the disc emits no resolved light.
    """
    loaded = archive if isinstance(archive, LoadedArchive) else load_archive(archive)
    capabilities = set(loaded.capabilities)
    has_disc = "thin_disc" in capabilities and {"g", "hit"} <= set(loaded.arrays)
    has_sky = "physical_sky" in capabilities and "sky_radiance_xyz" in loaded.arrays
    disc_hit = None
    if {"thin_disc", "physical_sky"} <= capabilities:
        if not has_disc or not has_sky:
            raise ManifestError("combined eye archive requires g, hit and sky_radiance_xyz fields")
        hit = np.asarray(loaded.arrays["hit"])
        if hit.shape != np.shape(loaded.arrays["g"]) or not np.all(np.isin(hit, (0, 1))):
            raise ManifestError("combined eye archive hit mask must match the g image and be binary")
        disc_hit = hit.astype(bool)
    if not has_disc and not has_sky:
        raise ManifestError("eye camera requires thin_disc and/or physical_sky fields")

    fov_rad = _caller_fov_rad(fov) if fov is not None else _config_fov_rad(loaded.config)
    disc_obs = None
    sky_obs = None
    if has_disc:
        temperature = _archive_temperature(loaded, T_eff, M_solar, mdot_eddington)
        surface = loaded.arrays.get("surface_radiance_xyz")
        if temperature is None and surface is None:
            raise ManifestError(
                "thin-disc eye observation requires T_eff or live M_solar and mdot_eddington"
            )
        camera_radius = loaded.arrays.get("camera_radius", loaded.config.get("r"))
        if camera_radius is None and "scene" in loaded.config and "u_ks" in loaded.config:
            from simularity.sequence.schema import FRAME_KEYS
            from simularity.sequence.state import frame_kerr_radius

            camera_radius = frame_kerr_radius({key: loaded.config[key] for key in FRAME_KEYS})
        disc_obs = observe_thin_disc(
            loaded.arrays["g"],
            T_eff=temperature,
            hit=loaded.arrays.get("hit"),
            surface_radiance_xyz=surface,
            delta_omega=loaded.arrays.get("delta_omega"),
            nd=0.0,
            exposure=1.0,
            glare=False,
            fov=fov_rad,
            camera_radius=camera_radius,
        )
    if has_sky:
        sky_obs = observe_sky(
            loaded.arrays["sky_radiance_xyz"],
            nd=0.0,
            exposure=1.0,
            glare=False,
            fov=fov_rad,
        )

    if disc_obs is not None and sky_obs is not None:
        if disc_obs.xyz.shape != sky_obs.xyz.shape:
            raise ManifestError("thin_disc and physical_sky images must share one shape")
        # A geometric hit blocks the sky independently of emitted radiance.
        # Occult before _finalise applies the ocular PSF and exposure.
        xyz = disc_obs.xyz + np.where(disc_hit[..., None], 0.0, sky_obs.xyz)
        photopic = disc_obs.luminance_photopic + np.where(
            disc_hit, 0.0, sky_obs.luminance_photopic
        )
        scotopic = disc_obs.luminance_scotopic + np.where(
            disc_hit, 0.0, sky_obs.luminance_scotopic
        )
        bolometric = _unavailable_bolometric(photopic.shape)
        source = "thin_disc+physical_sky"
    elif disc_obs is not None:
        xyz = disc_obs.xyz
        photopic = disc_obs.luminance_photopic
        scotopic = disc_obs.luminance_scotopic
        bolometric = disc_obs.bolometric_radiance
        source = "thin_disc"
    else:
        xyz = sky_obs.xyz
        photopic = sky_obs.luminance_photopic
        scotopic = sky_obs.luminance_scotopic
        bolometric = sky_obs.bolometric_radiance
        source = "physical_sky"

    return _finalise(
        xyz,
        photopic,
        scotopic,
        bolometric,
        nd=nd,
        exposure=exposure,
        glare=glare,
        fov_rad=fov_rad,
        metadata={
            "source": source,
            "archive": str(loaded.path),
            "distance_invariant": True,
        },
    )
