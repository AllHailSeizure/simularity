"""Headless instrument-projection registry bound to ``.npz`` manifests.

Each view declares the capabilities and fields it needs. Incompatible
archives are gated out with a structured reason. Rendering never writes
post-processing controls into ``config.json`` or ``manifest_json``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import numpy as np

from simularity.disc.observables import DiscHitMap, pinhole_grid
from simularity.instruments.eht.beam import (
    NOMINAL_BEAM_FWHM_UAS,
    convolve_circular_gaussian,
    uas_to_radians,
)
from simularity.instruments.eye.camera import observe_archive
from simularity.manifest import LoadedArchive, ManifestError
from simularity.transfer.units import (
    NU_230GHZ_HZ,
    PARSEC_CM,
    brightness_temperature_planck,
    brightness_temperature_rj,
    gravitational_radius_cm_from_msun,
    jansky_per_pixel,
    sky_solid_angle_scale,
)
from simularity.viewer.archive import (
    as_archive,
    camera_from_config,
    config_fov_rad,
    is_sequence_frame,
    image_shape,
    present_fields,
    reject_manifest_mutation,
    scalar_field,
)
from simularity.xmm.units import FE_KA_REST_KEV, PhysicalBridge

# EPIC-pn science band used by the XMM comparison workflow.
_XMM_BAND_MIN_KEV = 3.0
_XMM_BAND_MAX_KEV = 10.0


@dataclass(frozen=True)
class ViewInfo:
    """Compatibility of one registered view with a loaded archive."""

    view_id: str
    title: str
    kind: str
    compatible: bool
    reason: str | None = None


@dataclass(frozen=True)
class ProjectionResult:
    """Structured output of one instrument or diagnostic projection."""

    view_id: str
    compatible: bool
    image: np.ndarray | None
    units: str | None
    metadata: dict[str, Any] = field(default_factory=dict)
    reason: str | None = None
    rgb: np.ndarray | None = None


@dataclass(frozen=True)
class InstrumentView:
    """One registered projection and its archive requirements."""

    view_id: str
    title: str
    kind: str
    check: Callable[[LoadedArchive], str | None]
    render: Callable[..., ProjectionResult]


def _missing_reason(archive: LoadedArchive, capabilities: tuple[str, ...], fields: tuple[str, ...]) -> str | None:
    present_caps = set(archive.capabilities)
    missing_caps = [name for name in capabilities if name not in present_caps]
    names = present_fields(archive)
    missing_fields = [name for name in fields if name not in names]
    parts = []
    if missing_caps:
        parts.append("missing capabilities: " + ", ".join(missing_caps))
    if missing_fields:
        parts.append("missing fields: " + ", ".join(missing_fields))
    if not parts:
        return None
    return "; ".join(parts)


def _any_capability(archive: LoadedArchive, capabilities: tuple[str, ...]) -> bool:
    present = set(archive.capabilities)
    return any(name in present for name in capabilities)


def _check_human_eye(archive: LoadedArchive) -> str | None:
    names = present_fields(archive)
    caps = set(archive.capabilities)
    has_disc = "thin_disc" in caps and {"g", "hit"} <= names and (
        "T_eff" in names or "surface_radiance_xyz" in names or "r" in names
    )
    has_sky = "physical_sky" in caps and "sky_radiance_xyz" in names
    if has_disc or has_sky:
        return None
    if "thin_disc" not in caps and "physical_sky" not in caps:
        return "human-eye camera requires thin_disc and/or physical_sky"
    missing = []
    if "thin_disc" in caps:
        for name in ("g", "hit"):
            if name not in names:
                missing.append(name)
        if not ({"T_eff", "surface_radiance_xyz", "r"} & names):
            missing.append("r or T_eff or surface_radiance_xyz")
    if "physical_sky" in caps and "sky_radiance_xyz" not in names:
        missing.append("sky_radiance_xyz")
    return "human-eye camera is missing " + ", ".join(missing)


def _check_xmm(archive: LoadedArchive) -> str | None:
    return _missing_reason(
        archive,
        ("thin_disc",),
        ("hit", "r", "phi", "g", "mu_em", "order", "delta_omega", "g_inf"),
    )


def _check_eht(archive: LoadedArchive) -> str | None:
    return _missing_reason(
        archive,
        ("volumetric_synchrotron",),
        ("specific_intensity_cgs", "optical_depth"),
    )


def _check_field(archive: LoadedArchive, *names: str, capabilities: tuple[str, ...] = ()) -> str | None:
    if capabilities and not _any_capability(archive, capabilities) and not (
        set(names) <= present_fields(archive)
    ):
        return _missing_reason(archive, capabilities, names)
    missing = [name for name in names if name not in present_fields(archive)]
    if missing:
        return "missing fields: " + ", ".join(missing)
    return None


def _check_redshift(archive: LoadedArchive) -> str | None:
    names = present_fields(archive)
    if "g" in names or "g_sky" in names:
        return None
    return "missing fields: g or g_sky"


def _check_flux(archive: LoadedArchive) -> str | None:
    names = present_fields(archive)
    if "g4" in names:
        return None
    if {"hit", "g", "delta_omega"} <= names:
        return None
    if "specific_intensity_cgs" in names:
        return None
    if "sky_radiance_xyz" in names:
        return None
    return "missing fields: g4, thin-disc flux inputs, specific_intensity_cgs or sky_radiance_xyz"


def _check_intensity(archive: LoadedArchive) -> str | None:
    names = present_fields(archive)
    if "specific_intensity_cgs" in names or "sky_radiance_xyz" in names or "g4" in names:
        return None
    return "missing fields: specific_intensity_cgs, sky_radiance_xyz or g4"


def _check_order(archive: LoadedArchive) -> str | None:
    names = present_fields(archive)
    if "order" in names or "n_crossings" in names:
        return None
    return "missing fields: order or n_crossings"


def _incompatible(view_id: str, reason: str) -> ProjectionResult:
    return ProjectionResult(
        view_id=view_id,
        compatible=False,
        image=None,
        units=None,
        metadata={},
        reason=reason,
        rgb=None,
    )


def _ok(
    view_id: str,
    image: np.ndarray,
    units: str,
    metadata: Mapping[str, Any],
    rgb: np.ndarray | None = None,
) -> ProjectionResult:
    return ProjectionResult(
        view_id=view_id,
        compatible=True,
        image=np.asarray(image),
        units=units,
        metadata=dict(metadata),
        reason=None,
        rgb=None if rgb is None else np.asarray(rgb),
    )


def _render_human_eye(archive: LoadedArchive, **params) -> ProjectionResult:
    observation = observe_archive(
        archive,
        T_eff=params.get("T_eff"),
        M_solar=params.get("M_solar"),
        mdot_eddington=params.get("mdot_eddington"),
        nd=params.get("nd", 0.0),
        exposure=float(params.get("exposure", 1.0)),
        glare=bool(params.get("glare", False)),
        fov=params.get("fov"),
    )
    metadata = dict(observation.metadata)
    metadata.update(
        {
            "nd": observation.nd,
            "transmission": observation.transmission,
            "exposure": observation.exposure,
            "glare": observation.glare,
            "luminance_units": "cd m^-2",
        }
    )
    return _ok(
        "human_eye",
        observation.luminance_photopic,
        "cd m^-2",
        metadata,
        rgb=observation.rgb,
    )


def _hit_map_from_archive(archive: LoadedArchive) -> DiscHitMap:
    arrays = archive.arrays
    height, width = image_shape(archive)
    fov = config_fov_rad(archive.config)
    if {"x", "y", "delta_omega"} <= set(arrays):
        xs = np.asarray(arrays["x"], dtype=float)
        ys = np.asarray(arrays["y"], dtype=float)
        omega = np.asarray(arrays["delta_omega"], dtype=float)
    else:
        xs, ys, omega = pinhole_grid(width, height, fov)
    fov_value = scalar_field(archive, "fov")
    camera_radius = scalar_field(archive, "camera_radius")
    geometric_mass = scalar_field(archive, "geometric_mass")
    if is_sequence_frame(archive.config):
        camera = camera_from_config(archive.config)
        camera_radius = camera.r
        geometric_mass = camera.geometry.M
    elif camera_radius is None and "r" in archive.config:
        camera_radius = float(archive.config["r"])
    g_inf = None if "g_inf" not in arrays else np.asarray(arrays["g_inf"], dtype=float)
    status = None if "status" not in arrays else np.asarray(arrays["status"])
    return DiscHitMap(
        np.asarray(arrays["hit"], dtype=bool),
        np.asarray(arrays["r"], dtype=float),
        np.asarray(arrays["phi"], dtype=float),
        np.asarray(arrays["g"], dtype=float),
        np.asarray(arrays["mu_em"], dtype=float),
        np.asarray(arrays["order"], dtype=int),
        xs,
        ys,
        omega,
        float(fov if fov_value is None else fov_value),
        g_inf,
        camera_radius,
        status,
        geometric_mass,
    )


def _render_xmm(archive: LoadedArchive, **params) -> ProjectionResult:
    hit_map = _hit_map_from_archive(archive)
    g_inf = np.asarray(hit_map.g_inf, dtype=float)
    hit = np.asarray(hit_map.hit, dtype=bool) & np.isfinite(g_inf)
    energy = np.full(hit_map.shape, np.nan, dtype=float)
    photon_flux = np.zeros(hit_map.shape, dtype=float)
    mass = params.get("M_solar")
    distance = params.get("distance_l_mpc")
    redshift = float(params.get("redshift", 0.0))
    metadata: dict[str, Any] = {
        "instrument": "XMM-Newton EPIC-pn",
        "rest_energy_kev": FE_KA_REST_KEV,
        "band_kev": (_XMM_BAND_MIN_KEV, _XMM_BAND_MAX_KEV),
        "response_folded": False,
    }
    if mass is not None and distance is not None:
        bridge = PhysicalBridge(float(mass), float(distance), redshift)
        energy[hit] = bridge.observed_line_energy(g_inf[hit])
        centres, weights = bridge.line_photon_weights(
            hit_map,
            q=float(params.get("q", 3.0)),
            angular_law=str(params.get("angular_law", "isotropic")),
            emitted_norm=float(params.get("emitted_norm", 1.0)),
        )
        photon_flux[hit] = weights
        metadata.update(
            {
                "M_solar": float(mass),
                "distance_l_mpc": float(distance),
                "redshift": redshift,
                "observed_line_energy_kev": centres,
            }
        )
        units = "photons s^-1 cm^-2"
        image = photon_flux
    else:
        energy[hit] = g_inf[hit] * FE_KA_REST_KEV / (1.0 + redshift)
        image = energy
        units = "keV"
        metadata["redshift"] = redshift
        metadata["physical_bridge"] = False
    in_band = np.isfinite(energy) & (energy >= _XMM_BAND_MIN_KEV) & (energy <= _XMM_BAND_MAX_KEV)
    metadata["in_epic_pn_band"] = in_band
    metadata["line_energy_kev"] = energy
    metadata["photon_flux"] = photon_flux
    return _ok("xmm_epic_pn", image, units, metadata)


_UAS_PER_RADIAN = 206264806247.09636


def _eht_physical_scale(archive: LoadedArchive, params: Mapping[str, Any]) -> tuple[float, float]:
    """Return live or baked-in ``(M_solar, distance_pc)`` for an EHT map."""
    scale = archive.manifest.get("physical_scale") or {}
    mass = params.get("M_solar", scale.get("M_solar"))
    distance_pc = params.get("distance_pc", scale.get("distance_pc"))
    if mass is None or distance_pc is None:
        raise ValueError(
            "EHT angular beam requires calibrated M_solar and distance_pc"
        )
    mass = float(mass)
    distance_pc = float(distance_pc)
    if not math.isfinite(mass) or mass <= 0.0:
        raise ValueError("EHT M_solar must be a positive finite number")
    if not math.isfinite(distance_pc) or distance_pc <= 0.0:
        raise ValueError("EHT distance_pc must be a positive finite number")
    return mass, distance_pc


def _eht_camera_geometry(archive: LoadedArchive) -> tuple[float, float]:
    if is_sequence_frame(archive.config):
        camera = camera_from_config(archive.config)
        camera_radius = camera.r
        geometric_mass = camera.geometry.M
    else:
        camera_radius = float(archive.config.get("r", 0.0) or 0.0)
        geometric_mass = scalar_field(archive, "geometric_mass")
        if geometric_mass is None or geometric_mass <= 0.0:
            geometric_mass = 1.0
    if not math.isfinite(camera_radius) or camera_radius <= 0.0:
        raise ValueError("EHT angular scale requires a positive camera radius")
    if not math.isfinite(geometric_mass) or geometric_mass <= 0.0:
        raise ValueError("EHT angular scale requires a positive geometric mass")
    return camera_radius, geometric_mass


def _eht_pixel_scale(
    archive: LoadedArchive,
    *,
    mass_msun: float,
    distance_pc: float,
) -> tuple[float, float, float, int]:
    """Observer-at-Earth angular pixel scale, matching ``sky_coords_from_calibrated``.

    ``config.fov`` is a camera angle, so the pinhole spacing ``Δx`` is
    dimensionless. The impact-parameter step is ``(r_o / M) Δx``, and the
    sky angle is that length times ``r_g / D``.
    """
    _height, width = image_shape(archive)
    fov = config_fov_rad(archive.config)
    spacing = 2.0 * math.tan(0.5 * fov) / float(width)
    camera_radius, geometric_mass = _eht_camera_geometry(archive)
    pixel_m = (camera_radius / geometric_mass) * spacing
    r_g_cm = gravitational_radius_cm_from_msun(mass_msun)
    distance_cm = float(distance_pc) * PARSEC_CM
    pixel_rad = pixel_m * (r_g_cm / distance_cm)
    pixel_uas = pixel_rad * _UAS_PER_RADIAN
    return pixel_rad, pixel_uas, fov, width


def _render_eht(archive: LoadedArchive, **params) -> ProjectionResult:
    intensity = np.asarray(archive.arrays["specific_intensity_cgs"], dtype=float)
    tau = np.asarray(archive.arrays["optical_depth"], dtype=float)
    scale = archive.manifest.get("physical_scale") or {}
    freq = float(params.get("freq_hz", scale.get("freq_hz", NU_230GHZ_HZ)))
    temperature = np.asarray(brightness_temperature_rj(intensity, freq), dtype=float)
    temperature_planck = np.asarray(brightness_temperature_planck(intensity, freq), dtype=float)
    mass, distance_pc = _eht_physical_scale(archive, params)
    pixel_rad, pixel_uas, fov, _size = _eht_pixel_scale(
        archive, mass_msun=mass, distance_pc=distance_pc
    )
    beam_fwhm_uas = float(params.get("beam_fwhm_uas", NOMINAL_BEAM_FWHM_UAS))
    if not math.isfinite(beam_fwhm_uas) or beam_fwhm_uas <= 0.0:
        raise ValueError("EHT beam FWHM must be a positive finite angle in μas")
    beam_fwhm_rad = uas_to_radians(beam_fwhm_uas)
    convolved_intensity = convolve_circular_gaussian(
        intensity, fwhm_rad=beam_fwhm_rad, pixel_rad=pixel_rad
    )
    convolved_temperature = convolve_circular_gaussian(
        temperature, fwhm_rad=beam_fwhm_rad, pixel_rad=pixel_rad
    )
    camera_radius, geometric_mass = _eht_camera_geometry(archive)
    height, width = intensity.shape
    _, _, omega = pinhole_grid(width, height, fov)
    r_g_cm = gravitational_radius_cm_from_msun(mass)
    sky_scale = sky_solid_angle_scale(
        camera_radius, geometric_mass, r_g_cm, float(distance_pc) * PARSEC_CM
    )
    flux_jy = np.asarray(jansky_per_pixel(intensity, omega, sky_scale), dtype=float)
    metadata = {
        "instrument": "EHT 230 GHz",
        "freq_hz": freq,
        "M_solar": mass,
        "distance_pc": distance_pc,
        "beam_fwhm_uas": beam_fwhm_uas,
        "pixel_rad": pixel_rad,
        "pixel_uas": pixel_uas,
        "optical_depth": tau,
        "brightness_temperature_rj": temperature,
        "brightness_temperature_planck": temperature_planck,
        "beam_convolved_intensity_cgs": convolved_intensity,
        "beam_convolved_brightness_temperature_k": convolved_temperature,
        "flux_density_jy": flux_jy,
        "integrated_flux_jy": float(np.nansum(flux_jy)),
    }
    return _ok(
        "eht_230ghz",
        convolved_temperature,
        "K",
        metadata,
    )


def _render_redshift(archive: LoadedArchive, **params) -> ProjectionResult:
    del params
    if "g" in archive.arrays:
        image = np.asarray(archive.arrays["g"], dtype=float)
        source = "g"
    else:
        image = np.asarray(archive.arrays["g_sky"], dtype=float)
        source = "g_sky"
    return _ok("redshift_g", image, "dimensionless", {"field": source})


def _render_flux(archive: LoadedArchive, **params) -> ProjectionResult:
    del params
    names = present_fields(archive)
    if "g4" in names:
        return _ok("flux", np.asarray(archive.arrays["g4"], dtype=float), "dimensionless", {"field": "g4"})
    if {"hit", "g", "delta_omega"} <= names:
        hit = np.asarray(archive.arrays["hit"], dtype=bool)
        redshift = np.asarray(archive.arrays["g"], dtype=float)
        omega = np.asarray(archive.arrays["delta_omega"], dtype=float)
        image = np.zeros(hit.shape, dtype=float)
        valid = hit & np.isfinite(redshift)
        image[valid] = np.power(redshift[valid], 4) * omega[valid]
        return _ok(
            "flux",
            image,
            "sr",
            {"field": "g^4 delta_omega", "note": "dimensionless Liouville weight times pixel solid angle"},
        )
    if "specific_intensity_cgs" in names:
        return _ok(
            "flux",
            np.asarray(archive.arrays["specific_intensity_cgs"], dtype=float),
            "erg s^-1 cm^-2 Hz^-1 sr^-1",
            {"field": "specific_intensity_cgs"},
        )
    radiance = np.asarray(archive.arrays["sky_radiance_xyz"], dtype=float)
    return _ok("flux", radiance[..., 1], "cd m^-2", {"field": "sky_radiance_xyz.Y"})


def _render_intensity(archive: LoadedArchive, **params) -> ProjectionResult:
    del params
    names = present_fields(archive)
    if "specific_intensity_cgs" in names:
        return _ok(
            "specific_intensity",
            np.asarray(archive.arrays["specific_intensity_cgs"], dtype=float),
            "erg s^-1 cm^-2 Hz^-1 sr^-1",
            {"field": "specific_intensity_cgs"},
        )
    if "sky_radiance_xyz" in names:
        radiance = np.asarray(archive.arrays["sky_radiance_xyz"], dtype=float)
        return _ok(
            "specific_intensity",
            radiance,
            "cd m^-2",
            {"field": "sky_radiance_xyz", "color_space": "CIE_1931_XYZ"},
        )
    return _ok(
        "specific_intensity",
        np.asarray(archive.arrays["g4"], dtype=float),
        "dimensionless",
        {"field": "g4"},
    )


def _render_order(archive: LoadedArchive, **params) -> ProjectionResult:
    del params
    if "order" in archive.arrays:
        image = np.asarray(archive.arrays["order"])
        source = "order"
    else:
        image = np.asarray(archive.arrays["n_crossings"])
        source = "n_crossings"
    return _ok("crossing_order", image, "count", {"field": source})


def _render_tb(archive: LoadedArchive, **params) -> ProjectionResult:
    intensity = np.asarray(archive.arrays["specific_intensity_cgs"], dtype=float)
    scale = archive.manifest.get("physical_scale") or {}
    freq = float(params.get("freq_hz", scale.get("freq_hz", NU_230GHZ_HZ)))
    image = np.asarray(brightness_temperature_rj(intensity, freq), dtype=float)
    return _ok(
        "brightness_temperature",
        image,
        "K",
        {"field": "T_b", "freq_hz": freq, "law": "Rayleigh-Jeans"},
    )


def _render_tau(archive: LoadedArchive, **params) -> ProjectionResult:
    del params
    return _ok(
        "optical_depth",
        np.asarray(archive.arrays["optical_depth"], dtype=float),
        "dimensionless",
        {"field": "optical_depth"},
    )


def _render_ray_class(archive: LoadedArchive, **params) -> ProjectionResult:
    del params
    return _ok(
        "ray_class",
        np.asarray(archive.arrays["ray_class"]),
        "label",
        {"field": "ray_class"},
    )


def _render_escape(archive: LoadedArchive, **params) -> ProjectionResult:
    del params
    theta = np.asarray(archive.arrays["theta"], dtype=float)
    phi = np.asarray(archive.arrays["phi"], dtype=float)
    image = np.stack((theta, phi), axis=-1)
    return _ok(
        "escape_angles",
        image,
        "rad",
        {"fields": ("theta", "phi")},
    )


_VIEWS: tuple[InstrumentView, ...] = (
    InstrumentView("human_eye", "Human-eye radiometric camera", "instrument", _check_human_eye, _render_human_eye),
    InstrumentView("xmm_epic_pn", "XMM-Newton EPIC-pn", "instrument", _check_xmm, _render_xmm),
    InstrumentView("eht_230ghz", "EHT 230 GHz", "instrument", _check_eht, _render_eht),
    InstrumentView("redshift_g", "Redshift g", "diagnostic", _check_redshift, _render_redshift),
    InstrumentView("flux", "Flux", "diagnostic", _check_flux, _render_flux),
    InstrumentView("specific_intensity", "Specific intensity", "diagnostic", _check_intensity, _render_intensity),
    InstrumentView("crossing_order", "Disc crossing order", "diagnostic", _check_order, _render_order),
    InstrumentView(
        "brightness_temperature",
        "Brightness temperature",
        "diagnostic",
        lambda archive: _check_field(archive, "specific_intensity_cgs", capabilities=("volumetric_synchrotron",)),
        _render_tb,
    ),
    InstrumentView(
        "optical_depth",
        "Optical depth",
        "diagnostic",
        lambda archive: _check_field(archive, "optical_depth", capabilities=("volumetric_synchrotron",)),
        _render_tau,
    ),
    InstrumentView(
        "ray_class",
        "Geodesic ray class",
        "diagnostic",
        lambda archive: _check_field(archive, "ray_class"),
        _render_ray_class,
    ),
    InstrumentView(
        "escape_angles",
        "Escape angles",
        "diagnostic",
        lambda archive: _check_field(archive, "theta", "phi"),
        _render_escape,
    ),
)

VIEW_IDS = tuple(view.view_id for view in _VIEWS)
_VIEW_MAP = {view.view_id: view for view in _VIEWS}


class InstrumentRegistry:
    """Registry of headless instrument and diagnostic projections."""

    def __init__(self, views: tuple[InstrumentView, ...] = _VIEWS):
        self._views = {view.view_id: view for view in views}

    @property
    def view_ids(self) -> tuple[str, ...]:
        return tuple(self._views)

    def get(self, view_id: str) -> InstrumentView:
        try:
            return self._views[view_id]
        except KeyError as exc:
            raise ValueError(f"unknown view: {view_id}") from exc

    def list_views(self, archive: LoadedArchive | str | Path) -> tuple[ViewInfo, ...]:
        loaded = as_archive(archive)
        infos = []
        for view in self._views.values():
            reason = view.check(loaded)
            infos.append(
                ViewInfo(
                    view_id=view.view_id,
                    title=view.title,
                    kind=view.kind,
                    compatible=reason is None,
                    reason=reason,
                )
            )
        return tuple(infos)

    def is_compatible(self, view_id: str, archive: LoadedArchive | str | Path) -> bool:
        loaded = as_archive(archive)
        return self.get(view_id).check(loaded) is None

    def compatibility_reason(self, view_id: str, archive: LoadedArchive | str | Path) -> str | None:
        loaded = as_archive(archive)
        return self.get(view_id).check(loaded)

    def render_view(
        self,
        view_id: str,
        archive: LoadedArchive | str | Path,
        **params,
    ) -> ProjectionResult:
        reject_manifest_mutation(params)
        loaded = as_archive(archive)
        view = self.get(view_id)
        reason = view.check(loaded)
        if reason is not None:
            return _incompatible(view_id, reason)
        try:
            return view.render(loaded, **params)
        except ManifestError as exc:
            return _incompatible(view_id, str(exc))


_DEFAULT = InstrumentRegistry()


def list_views(archive: LoadedArchive | str | Path) -> tuple[ViewInfo, ...]:
    """Return every registered view and whether ``archive`` can feed it."""
    return _DEFAULT.list_views(archive)


def is_compatible(view_id: str, archive: LoadedArchive | str | Path) -> bool:
    """True when ``archive`` has the capabilities and fields ``view_id`` needs."""
    return _DEFAULT.is_compatible(view_id, archive)


def render_view(view_id: str, archive: LoadedArchive | str | Path, **params) -> ProjectionResult:
    """Project ``archive`` through ``view_id``.

    Incompatible archives return a structured result with ``compatible``
    false and a clear ``reason``. Post-processing controls are accepted
    as keyword arguments and are never written into archive metadata.
    """
    return _DEFAULT.render_view(view_id, archive, **params)
