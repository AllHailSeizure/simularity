"""Far-field image formation for volumetric transfer.

Gold et al. (2020) place a stationary camera at ``r_o = 1000 M`` with a
``30 M × 30 M`` field of view. Pixel centres are laid out in that
impact-parameter window and mapped onto Simularity's pinhole camera.
A more distant camera, ``r_o ~ 10^4 M``, is available so finite-distance
error can be checked independently of the published 1000 M setup.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from simularity.bl.observer.observer import Event
from simularity.disc.observables import pixel_solid_angle
from simularity.ks.camera import CartesianObserver, pinhole_view
from simularity.ks.geometry import Geometry
from simularity.ks.backend import default_workers, native_module
from simularity.transfer.backend import (
    BACKEND_CPP,
    grmhd_custom_emission,
    native_camera,
    native_medium,
    require_backend,
    resolve_grmhd_backend,
)
from simularity.transfer.fluid import require_transfer_geometry
from simularity.transfer.gold2020 import (
    GOLD_CAMERA_RADIUS_M,
    GOLD_FAR_CAMERA_RADIUS_M,
    GOLD_FOV_M,
    GOLD_HORIZON_GAP_M,
    GOLD_PRODUCTION_SIZE,
    GOLD_SPIN_INCLINATION_DEG,
    gold_medium,
    gold_test,
)
from simularity.transfer.integrator import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    DEFAULT_TAU_CUT,
    integrate_ray,
    launch_state,
)
from simularity.transfer.units import (
    GOLD_DISTANCE_CM,
    GOLD_MASS_CM,
    GOLD_NU_OBS_HZ,
    M87_DISTANCE_CM,
    M87_INCLINATION_DEG,
    M87_MASS_MSUN,
    NU_230GHZ_HZ,
    brightness_temperature_planck,
    brightness_temperature_rj,
    gravitational_radius_cm_from_msun,
    jansky_from_cgs,
    jansky_per_pixel,
    sky_solid_angle_scale,
)


@dataclass(frozen=True)
class TransferImage:
    """Stokes I image, optical depth and integrated flux."""

    intensity_nu: np.ndarray
    optical_depth: np.ndarray
    solid_angle: np.ndarray
    flux_cgs: float
    flux_jy: float
    camera_radius: float
    fov_m: float
    nu_obs_hz: float


def far_field_observer(
    geometry: Geometry,
    camera_radius: float,
    inclination_deg: float,
    *,
    phi: float = 0.0,
    model: str = "static",
) -> CartesianObserver:
    """Stationary camera at finite radius, including the far-field regime."""
    if camera_radius < 100.0 * geometry.M:
        raise ValueError("far-field camera radius must be at least 100 geometric mass units")
    theta = math.radians(inclination_deg)
    event = Event(geometry.M, geometry.a, camera_radius, theta, phi, geometry.charge)
    return CartesianObserver.from_bl(event, model)


def impact_parameter_grid(
    size: int, fov_m: float, camera_radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Pinhole ``(x, y)`` whose asymptotic window spans ``fov_m × fov_m``.

    At large camera radius the local pinhole coordinate satisfies
    ``b ≈ r_o x``. The returned solid angles are the true pinhole measures.
    """
    if size < 1:
        raise ValueError("image size must be positive")
    if fov_m <= 0.0 or camera_radius <= 0.0:
        raise ValueError("field of view and camera radius must be positive")
    half = 0.5 * fov_m
    edges = np.linspace(-half, half, size + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    alpha, beta = np.meshgrid(centres, centres[::-1])
    x = alpha / camera_radius
    y = beta / camera_radius
    dx = (fov_m / size) / camera_radius
    dy = dx
    omega = pixel_solid_angle(x, y, dx, dy)
    return x, y, omega, dx, dy


def _trace_pixel(payload):
    """Worker entry: one camera pixel. Kept top-level so processes can pickle it."""
    observer, medium, x, y, r_g_cm, nu_obs_hz, tau_cut, rtol, atol, n_sub = payload
    geometry = observer.geometry
    camera_radius = observer.r
    r_stop = 0.0 if geometry.flat else geometry.outer_horizon() + GOLD_HORIZON_GAP_M * geometry.M
    direction = pinhole_view(float(x), float(y))
    state0 = launch_state(observer, direction)
    r_emit = getattr(medium, "r_max", None)
    mass_geom = geometry.M if geometry.M > 0.0 else 1.0
    if r_emit is not None:
        r_emit = float(r_emit) * mass_geom
    # A far-field round trip is about 2 r_o; keep a margin for lensed paths.
    lam_max = max(2.0e4, 4.0 * camera_radius)
    ray = integrate_ray(
        geometry,
        state0,
        observer.u,
        medium,
        r_g_cm=r_g_cm,
        nu_obs_hz=nu_obs_hz,
        r_obs=camera_radius,
        r_stop=r_stop,
        r_escape=camera_radius,
        tau_cut=tau_cut,
        rtol=rtol,
        atol=atol,
        lam_max=lam_max,
        n_sub=n_sub,
        r_emit=r_emit,
        backend="python",
    )
    if ray.stop in {"affine_limit", "solver_failure"}:
        raise RuntimeError(
            f"camera ray at ({x}, {y}) stopped with {ray.stop} before capture or escape"
        )
    return ray.intensity_nu, ray.optical_depth


# Each process owns a single read-only observer/medium/configuration. With spawn
# the medium is serialized once at process startup; with fork the immutable
# dump can stay copy-on-write. Pixel tasks contain just two scalar coordinates.
_WORKER_TRANSFER_CONTEXT: tuple | None = None


def _init_transfer_worker(context: tuple) -> None:
    global _WORKER_TRANSFER_CONTEXT
    _WORKER_TRANSFER_CONTEXT = context


def _trace_worker_pixel(xy: tuple[float, float]):
    """Reconstruct the serial ray arguments from this worker's run context."""
    context = _WORKER_TRANSFER_CONTEXT
    if context is None:
        raise RuntimeError("transfer worker has no initialized render context")
    return _trace_pixel((*context[:2], *xy, *context[2:]))


def _trace_python_pixels(jobs, workers: int):
    if workers == 1 or len(jobs) == 1:
        return [_trace_pixel(job) for job in jobs]
    # Every job shares the same observer, medium, and transfer options.
    # Keep only the per-pixel coordinates in the process queue.
    context = (*jobs[0][:2], *jobs[0][4:])
    pixels = (job[2:4] for job in jobs)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_transfer_worker, initargs=(context,),
    ) as pool:
        return list(pool.map(_trace_worker_pixel, pixels, chunksize=1))


def render_medium_image(
    observer: CartesianObserver,
    medium,
    *,
    size: int,
    fov_m: float,
    r_g_cm: float,
    distance_cm: float,
    nu_obs_hz: float,
    tau_cut: float = DEFAULT_TAU_CUT,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    workers: int | None = None,
    backend: str | None = None,
    n_sub: int = 1,
) -> TransferImage:
    """Render Stokes I and integrate ``F_ν = Σ I_ν ΔΩ``."""
    require_transfer_geometry(observer.geometry, medium, observer)
    if distance_cm <= 0.0:
        raise ValueError("distance must be positive")
    if type(n_sub) is not int or n_sub < 1:
        raise ValueError("transfer substep count must be a positive integer")
    from simularity.transfer.grmhd.medium import GrmhdMedium

    if isinstance(medium, GrmhdMedium):
        backend = resolve_grmhd_backend(backend, medium)
    else:
        backend = require_backend(backend)
    if grmhd_custom_emission(medium):
        backend = require_backend("python")
    geometry = observer.geometry
    camera_radius = observer.r
    if not geometry.flat and camera_radius <= geometry.outer_horizon():
        raise ValueError("volumetric transfer requires an exterior camera; interior transfer is not yet supported")
    xs, ys, omega_local, _dx, _dy = impact_parameter_grid(size, fov_m, camera_radius)
    intensity = np.zeros((size, size), dtype=float)
    tau = np.zeros((size, size), dtype=float)
    if backend == BACKEND_CPP:
        workers = default_workers(workers)
        r_stop = 0.0 if geometry.flat else geometry.outer_horizon() + GOLD_HORIZON_GAP_M * geometry.M
        r_emit = getattr(medium, "r_max", None)
        mass_geom = geometry.M if geometry.M > 0.0 else 1.0
        if r_emit is not None:
            r_emit = float(r_emit) * mass_geom
        native = native_module()
        payload = native.render_transfer_batch(
            native_camera(observer),
            np.ascontiguousarray(xs.reshape(-1), dtype=float),
            np.ascontiguousarray(ys.reshape(-1), dtype=float),
            native_medium(medium),
            r_g_cm=r_g_cm,
            nu_obs_hz=nu_obs_hz,
            tau_cut=tau_cut,
            rtol=rtol,
            atol=atol,
            workers=workers,
            r_stop=r_stop,
            r_emit=r_emit,
            n_sub=n_sub,
        )
        intensity = np.asarray(payload["intensity_nu"], dtype=float).reshape(size, size)
        tau = np.asarray(payload["optical_depth"], dtype=float).reshape(size, size)
    else:
        jobs = [
            (observer, medium, float(xs[j, i]), float(ys[j, i]), r_g_cm, nu_obs_hz, tau_cut, rtol, atol, n_sub)
            for j in range(size)
            for i in range(size)
        ]
        if workers is None:
            workers = max(1, os.cpu_count() or 1)
        if workers < 1:
            raise ValueError("workers must be positive")
        results = _trace_python_pixels(jobs, workers)
        for index, (intensity_nu, optical_depth) in enumerate(results):
            j, i = divmod(index, size)
            intensity[j, i] = intensity_nu
            tau[j, i] = optical_depth
    # The finite camera records local solid angles ΔΩ. The sky solid angle
    # of the same pixel at distance D is ΔΩ × ((r_o / M) r_g / D)².
    # Flat space uses the same unit geometric mass as the affine conversion.
    mass_geom = geometry.M if geometry.M > 0.0 else 1.0
    sky_scale = ((camera_radius / mass_geom) * r_g_cm / distance_cm) ** 2
    flux_cgs = float(np.sum(intensity * omega_local) * sky_scale)
    return TransferImage(
        intensity_nu=intensity,
        optical_depth=tau,
        solid_angle=omega_local,
        flux_cgs=flux_cgs,
        flux_jy=jansky_from_cgs(flux_cgs),
        camera_radius=camera_radius,
        fov_m=fov_m,
        nu_obs_hz=nu_obs_hz,
    )


def render_gold_test(
    index: int,
    *,
    size: int = GOLD_PRODUCTION_SIZE,
    camera_radius: float = GOLD_CAMERA_RADIUS_M,
    fov_m: float = GOLD_FOV_M,
    tau_cut: float = DEFAULT_TAU_CUT,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    workers: int | None = None,
    backend: str | None = None,
) -> TransferImage:
    """Render one Gold analytic test at the published mass, distance and frequency.

    The default grid is the published 128² production resolution. Callers
    that need a cheaper image, including the offline CI tests, pass ``size``
    explicitly.
    """
    spec = gold_test(index)
    observer = far_field_observer(
        spec.geometry(), camera_radius, GOLD_SPIN_INCLINATION_DEG, model="static"
    )
    return render_medium_image(
        observer,
        gold_medium(index),
        size=size,
        fov_m=fov_m,
        r_g_cm=GOLD_MASS_CM,
        distance_cm=GOLD_DISTANCE_CM,
        nu_obs_hz=GOLD_NU_OBS_HZ,
        tau_cut=tau_cut,
        rtol=rtol,
        atol=atol,
        workers=workers,
        backend=backend,
    )


def gold_far_camera_radius() -> float:
    return GOLD_FAR_CAMERA_RADIUS_M


RIAF_CAMERA_RADIUS_M = 1000.0
RIAF_FAR_CAMERA_RADIUS_M = 1.0e4
RIAF_FOV_M = 24.0
RIAF_SPIN = 0.94


@dataclass(frozen=True)
class CalibratedTransferImage:
    """Stokes I together with Jy/pixel and brightness-temperature maps."""

    image: TransferImage
    jy_per_pixel: np.ndarray
    brightness_temperature_rj: np.ndarray
    brightness_temperature_planck: np.ndarray
    mass_msun: float
    distance_cm: float
    r_g_cm: float
    geometric_mass: float = 1.0


def calibrate_transfer_image(
    image: TransferImage,
    *,
    r_g_cm: float,
    distance_cm: float,
    geometric_mass: float,
    mass_msun: float,
) -> CalibratedTransferImage:
    """Map a far-field Stokes I image onto Jy/pixel and brightness temperature."""
    sky_scale = sky_solid_angle_scale(
        image.camera_radius, geometric_mass, r_g_cm, distance_cm
    )
    jy = jansky_per_pixel(image.intensity_nu, image.solid_angle, sky_scale)
    return CalibratedTransferImage(
        image=image,
        jy_per_pixel=np.asarray(jy, dtype=float),
        brightness_temperature_rj=np.asarray(
            brightness_temperature_rj(image.intensity_nu, image.nu_obs_hz), dtype=float
        ),
        brightness_temperature_planck=np.asarray(
            brightness_temperature_planck(image.intensity_nu, image.nu_obs_hz),
            dtype=float,
        ),
        mass_msun=mass_msun,
        distance_cm=distance_cm,
        r_g_cm=r_g_cm,
        geometric_mass=geometric_mass,
    )


def render_riaf_230ghz(
    *,
    size: int,
    camera_radius: float = RIAF_CAMERA_RADIUS_M,
    fov_m: float = RIAF_FOV_M,
    spin: float = RIAF_SPIN,
    inclination_deg: float = M87_INCLINATION_DEG,
    mass_msun: float = M87_MASS_MSUN,
    distance_cm: float = M87_DISTANCE_CM,
    nu_obs_hz: float = NU_230GHZ_HZ,
    tau_cut: float = DEFAULT_TAU_CUT,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    workers: int | None = None,
    plasma_kwargs: dict | None = None,
    backend: str | None = None,
) -> CalibratedTransferImage:
    """Calibrated 230 GHz RIAF map at the M87* mass, distance and frequency.

    ``size`` is required. This renderer has no established production grid,
    so an omitted resolution fails rather than silently becoming a thumbnail.
    Offline CI tests pass an explicit small grid. The camera sits at
    ``r_o ~ 10³–10⁴ M``.
    """
    from simularity.transfer.riaf import RiafPlasma, RiafMedium

    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise ValueError("image size must be a positive integer")
    if camera_radius < 100.0:
        raise ValueError("far-field camera radius must be at least 100 geometric mass units")
    geometry = Geometry(1.0, spin, 0.0)
    observer = far_field_observer(geometry, camera_radius, inclination_deg, model="static")
    plasma = RiafPlasma(geometry, **(plasma_kwargs or {}))
    medium = RiafMedium(plasma)
    r_g_cm = gravitational_radius_cm_from_msun(mass_msun)
    image = render_medium_image(
        observer,
        medium,
        size=size,
        fov_m=fov_m,
        r_g_cm=r_g_cm,
        distance_cm=distance_cm,
        nu_obs_hz=nu_obs_hz,
        tau_cut=tau_cut,
        rtol=rtol,
        atol=atol,
        workers=workers,
        backend=backend,
    )
    return calibrate_transfer_image(
        image,
        r_g_cm=r_g_cm,
        distance_cm=distance_cm,
        geometric_mass=geometry.M,
        mass_msun=mass_msun,
    )
