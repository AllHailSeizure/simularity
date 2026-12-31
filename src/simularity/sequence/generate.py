"""Convenience generators that emit pure ingoing Kerr-Schild sequences.

Boyer-Lindquist kinematic sweeps convert each exterior camera into
``(T, x, y, z, u_ks, e1_ks, e2_ks, e3_ks, scene)``. Fast-light movies
keep that KS camera fixed and attach a time-ordered GRMHD dump path to
each frame scene.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from simularity.bl.observer.observer import Event
from simularity.ks.camera import MODELS, CartesianObserver
from simularity.sequence.schema import SEQUENCE_SCHEMA_VERSION, SequenceError, validate_sequence
from simularity.sequence.state import check_tetrad_orthonormal


def _finite(value: float, label: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise SequenceError(f"{label} must be a finite number")
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise SequenceError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise SequenceError(f"{label} must be a finite number")
    return number


def _positive_count(count: int, label: str = "count") -> int:
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)):
        raise SequenceError(f"{label} must be a positive integer")
    resolved = int(count)
    if resolved < 1:
        raise SequenceError(f"{label} must be a positive integer")
    return resolved


def _require_nonempty(samples: Sequence, label: str) -> Sequence:
    try:
        length = len(samples)
    except TypeError as exc:
        raise SequenceError(f"{label} must be a sequence") from exc
    if length < 1:
        raise SequenceError(f"{label} requires at least one sample")
    return samples


def _linspace(start: float, stop: float, count: int) -> list[float]:
    start = _finite(start, "start")
    stop = _finite(stop, "stop")
    count = _positive_count(count)
    if count == 1:
        return [start]
    step = (stop - start) / (count - 1)
    return [start + index * step for index in range(count)]


def _scene(
    *,
    M: float,
    spin: float,
    charge: float,
    disc: Mapping[str, Any] | None = None,
    sky: Mapping[str, Any] | None = None,
    grmhd: Mapping[str, Any] | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    scene: dict[str, Any] = {
        "M": _finite(M, "M"),
        "spin": _finite(spin, "spin"),
        "charge": _finite(charge, "charge"),
    }
    if disc is not None:
        scene["disc"] = dict(disc)
    if sky is not None:
        scene["sky"] = dict(sky)
    if grmhd is not None:
        scene["grmhd"] = dict(grmhd)
    if extra:
        overlap = scene.keys() & extra.keys()
        if overlap:
            raise SequenceError(f"duplicate scene keys: {', '.join(sorted(overlap))}")
        scene.update(extra)
    return scene


def frame_from_observer(observer: CartesianObserver, scene: Mapping[str, Any]) -> dict[str, Any]:
    """Lock a Cartesian camera into the canonical KS frame state."""
    frame = {
        "T": float(observer.event.T),
        "x": float(observer.event.x),
        "y": float(observer.event.y),
        "z": float(observer.event.z),
        "u_ks": [float(component) for component in observer.frame[0]],
        "e1_ks": [float(component) for component in observer.frame[1]],
        "e2_ks": [float(component) for component in observer.frame[2]],
        "e3_ks": [float(component) for component in observer.frame[3]],
        "scene": dict(scene),
    }
    check_tetrad_orthonormal(frame)
    return frame


def frame_from_bl(
    *,
    M: float = 1.0,
    spin: float = 0.0,
    charge: float = 0.0,
    r: float = 10.0,
    theta: float = math.pi / 2,
    phi: float = 0.0,
    t: float = 0.0,
    observer: str = "zamo",
    beta: Sequence[float] | None = None,
    roll: float = 0.0,
    disc: Mapping[str, Any] | None = None,
    sky: Mapping[str, Any] | None = None,
    grmhd: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert one exterior Boyer-Lindquist camera into a pure KS frame."""
    if observer not in MODELS:
        raise SequenceError(f"observer must be one of {', '.join(MODELS)}")
    event = Event(
        _finite(M, "M"),
        _finite(spin, "spin"),
        _finite(r, "r"),
        _finite(theta, "theta"),
        _finite(phi, "phi"),
        _finite(charge, "charge"),
    )
    camera = CartesianObserver.from_bl(
        event,
        observer,
        None if beta is None else tuple(beta),
        t=_finite(t, "t"),
        roll=_finite(roll, "roll"),
    )
    scene = _scene(M=M, spin=spin, charge=charge, disc=disc, sky=sky, grmhd=grmhd)
    return frame_from_observer(camera, scene)


def _sequence(frames: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    return validate_sequence(
        {"schema_version": SEQUENCE_SCHEMA_VERSION, "frames": [dict(frame) for frame in frames]}
    )


def worldline_to_sequence(
    worldline,
    geometry,
    *,
    disc: Mapping[str, Any] | None = None,
    sky: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Serialize successful worldline samples into the canonical KS sequence.

    Pass a WorldlineResult or an explicitly selected, proper-time ordered
    sequence of WorldlineSample objects. No BL conversion or tetrad reset
    occurs. Samples outside the supported camera domain are rejected rather
    than silently discarded.
    """
    if hasattr(worldline, "samples"):
        if not worldline.success:
            raise SequenceError("cannot serialize a failed worldline")
        samples = worldline.samples
    else:
        samples = worldline
    samples = _require_nonempty(samples, "worldline")
    scene = _scene(M=geometry.M, spin=geometry.a, charge=geometry.charge, disc=disc, sky=sky)
    previous_tau = -math.inf
    frames = []
    for index, sample in enumerate(samples):
        tau = _finite(sample.tau, "proper time")
        if tau <= previous_tau:
            raise SequenceError("worldline proper times must be strictly increasing")
        previous_tau = tau
        try:
            camera = CartesianObserver.from_ks(
                geometry, *sample.position[1:],
                np.vstack([sample.four_velocity, sample.spatial_tetrad]),
                T=sample.position[0],
            )
        except ValueError as exc:
            raise SequenceError(f"worldline sample {index} is outside the camera domain: {exc}") from exc
        frames.append(frame_from_observer(camera, scene))
    return _sequence(frames)


def _camera_kwargs(
    *,
    M: float,
    charge: float,
    r: float,
    theta: float,
    phi: float,
    t: float,
    observer: str,
    beta: Sequence[float] | None,
    roll: float,
    disc: Mapping[str, Any] | None,
    sky: Mapping[str, Any] | None,
) -> dict[str, Any]:
    return {
        "M": M,
        "charge": charge,
        "r": r,
        "theta": theta,
        "phi": phi,
        "t": t,
        "observer": observer,
        "beta": beta,
        "roll": roll,
        "disc": disc,
        "sky": sky,
    }


def spin_sweep(
    spins: Sequence[float],
    *,
    M: float = 1.0,
    charge: float = 0.0,
    r: float = 10.0,
    theta: float = math.pi / 2,
    phi: float = 0.0,
    t: float = 0.0,
    observer: str = "zamo",
    beta: Sequence[float] | None = None,
    roll: float = 0.0,
    disc: Mapping[str, Any] | None = None,
    sky: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sweep signed spin, converting each exterior camera into KS."""
    spins = _require_nonempty(spins, "spin sweep")
    kwargs = _camera_kwargs(
        M=M, charge=charge, r=r, theta=theta, phi=phi, t=t,
        observer=observer, beta=beta, roll=roll, disc=disc, sky=sky,
    )
    frames = [frame_from_bl(spin=_finite(spin, "spin"), **kwargs) for spin in spins]
    return _sequence(frames)


def inclination_sweep(
    thetas: Sequence[float],
    *,
    M: float = 1.0,
    spin: float = 0.0,
    charge: float = 0.0,
    r: float = 10.0,
    phi: float = 0.0,
    t: float = 0.0,
    observer: str = "zamo",
    beta: Sequence[float] | None = None,
    roll: float = 0.0,
    disc: Mapping[str, Any] | None = None,
    sky: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sweep Boyer-Lindquist inclination ``theta`` in radians."""
    thetas = _require_nonempty(thetas, "inclination sweep")
    frames = [
        frame_from_bl(
            M=M, spin=spin, charge=charge, r=r, theta=_finite(theta, "theta"),
            phi=phi, t=t, observer=observer, beta=beta, roll=roll, disc=disc, sky=sky,
        )
        for theta in thetas
    ]
    return _sequence(frames)


def azimuth_sweep(
    phis: Sequence[float],
    *,
    M: float = 1.0,
    spin: float = 0.0,
    charge: float = 0.0,
    r: float = 10.0,
    theta: float = math.pi / 2,
    t: float = 0.0,
    observer: str = "zamo",
    beta: Sequence[float] | None = None,
    roll: float = 0.0,
    disc: Mapping[str, Any] | None = None,
    sky: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Sweep Boyer-Lindquist azimuth ``phi`` in radians."""
    phis = _require_nonempty(phis, "azimuth sweep")
    frames = [
        frame_from_bl(
            M=M, spin=spin, charge=charge, r=r, theta=theta,
            phi=_finite(phi, "phi"), t=t, observer=observer, beta=beta,
            roll=roll, disc=disc, sky=sky,
        )
        for phi in phis
    ]
    return _sequence(frames)


def orbit_pan(
    count: int,
    *,
    phi_start: float = 0.0,
    phi_stop: float = math.tau,
    M: float = 1.0,
    spin: float = 0.0,
    charge: float = 0.0,
    r: float = 10.0,
    theta: float = math.pi / 2,
    t: float = 0.0,
    observer: str = "prograde",
    roll: float = 0.0,
    disc: Mapping[str, Any] | None = None,
    sky: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Pan a circular-orbit camera around the hole and emit KS frames.

    ``phi_stop`` defaults to one full turn. The last sample equals
    ``phi_stop`` so a closed pan can repeat the starting azimuth.
    """
    if observer not in ("prograde", "retrograde"):
        raise SequenceError("orbit pan requires a prograde or retrograde observer")
    phis = _linspace(phi_start, phi_stop, count)
    return azimuth_sweep(
        phis,
        M=M,
        spin=spin,
        charge=charge,
        r=r,
        theta=theta,
        t=t,
        observer=observer,
        roll=roll,
        disc=disc,
        sky=sky,
    )


def _ordered_dumps(
    paths: Sequence[str],
    times: Sequence[float] | None,
) -> list[tuple[str, float | None]]:
    paths = _require_nonempty(paths, "fast-light sequence")
    cleaned: list[str] = []
    for index, path in enumerate(paths):
        if not isinstance(path, str) or not path:
            raise SequenceError(f"dump path {index} must be a non-empty string")
        cleaned.append(path)
    if times is None:
        return [(path, None) for path in cleaned]
    if len(times) != len(cleaned):
        raise SequenceError("dump times must match the number of dump paths")
    ordered = []
    previous = None
    for index, (path, time) in enumerate(zip(cleaned, times, strict=True)):
        stamp = _finite(time, f"dump time {index}")
        if previous is not None and stamp < previous:
            raise SequenceError("GRMHD dump times must be time-ordered")
        ordered.append((path, stamp))
        previous = stamp
    return ordered


def grmhd_fast_light_sequence(
    paths: Sequence[str],
    *,
    times: Sequence[float] | None = None,
    calibration: Mapping[str, float | str] | None = None,
    M: float = 1.0,
    spin: float = 0.0,
    charge: float = 0.0,
    r: float = 10.0,
    theta: float = math.pi / 2,
    phi: float = 0.0,
    t: float = 0.0,
    observer: str = "zamo",
    beta: Sequence[float] | None = None,
    roll: float = 0.0,
    disc: Mapping[str, Any] | None = None,
    sky: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a fast-light movie: fixed KS camera, time-ordered dump scenes.

    To render rather than only store the states, supply an explicit common
    calibration (mass_msun, distance_pc, m_unit_g, freq_hz, r_high, r_low,
    sigma_cut). Optional gamma_proton and gamma_electron override the
    species indices; the renderer records the resolved values and heating
    model for each new frame. The executor supports exterior far-field transfer.
    """
    calibration = dict(calibration or {})
    if {"path", "time"} & calibration.keys():
        raise SequenceError("GRMHD calibration cannot override dump path or time")
    dumps = _ordered_dumps(paths, times)
    camera = frame_from_bl(
        M=M, spin=spin, charge=charge, r=r, theta=theta, phi=phi, t=t,
        observer=observer, beta=beta, roll=roll, disc=disc, sky=sky,
    )
    frames = []
    for path, stamp in dumps:
        frame = {
            "T": camera["T"],
            "x": camera["x"],
            "y": camera["y"],
            "z": camera["z"],
            "u_ks": list(camera["u_ks"]),
            "e1_ks": list(camera["e1_ks"]),
            "e2_ks": list(camera["e2_ks"]),
            "e3_ks": list(camera["e3_ks"]),
            "scene": dict(camera["scene"]),
        }
        grmhd: dict[str, Any] = {"path": path, **calibration}
        if stamp is not None:
            grmhd["time"] = stamp
        frame["scene"]["grmhd"] = grmhd
        frames.append(frame)
    return _sequence(frames)


def inclination_samples(start: float, stop: float, count: int) -> list[float]:
    """Evenly spaced inclination samples in radians."""
    return _linspace(start, stop, count)


def azimuth_samples(start: float, stop: float, count: int) -> list[float]:
    """Evenly spaced azimuth samples in radians."""
    return _linspace(start, stop, count)


def as_arrays(frame: Mapping[str, Any]) -> dict[str, np.ndarray | float]:
    """Return a frame with tetrad entries as NumPy arrays."""
    return {
        "T": float(frame["T"]),
        "x": float(frame["x"]),
        "y": float(frame["y"]),
        "z": float(frame["z"]),
        "u_ks": np.asarray(frame["u_ks"], dtype=float),
        "e1_ks": np.asarray(frame["e1_ks"], dtype=float),
        "e2_ks": np.asarray(frame["e2_ks"], dtype=float),
        "e3_ks": np.asarray(frame["e3_ks"], dtype=float),
        "scene": dict(frame["scene"]),
    }
