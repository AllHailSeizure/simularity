"""Shared archive, camera and pixel helpers for the headless viewer."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from simularity.bl.geodesic.camera import pinhole_xy
from simularity.bl.observer.observer import Event
from simularity.ks.camera import CartesianObserver, pinhole_view
from simularity.manifest import LoadedArchive, ManifestError, load_archive
from simularity.sequence.runner import camera_from_frame
from simularity.sequence.schema import FRAME_KEYS, GRMHD_HEATING_KEYS

def as_archive(archive: LoadedArchive | str | Path) -> LoadedArchive:
    """Return a loaded archive, reading a path when needed."""
    if isinstance(archive, LoadedArchive):
        return archive
    return load_archive(archive)


def present_fields(archive: LoadedArchive) -> set[str]:
    """Physical array names present in the archive."""
    return set(archive.arrays) - {"config_json", "manifest_json"}


def image_shape(archive: LoadedArchive) -> tuple[int, int]:
    """Return ``(height, width)`` from the first two-dimensional field."""
    for name, array in archive.arrays.items():
        if name in {"config_json", "manifest_json"}:
            continue
        values = np.asarray(array)
        if values.ndim >= 2:
            return int(values.shape[0]), int(values.shape[1])
    size = archive.config.get("size")
    if type(size) is int and size >= 1:
        return size, size
    raise ManifestError("archive has no two-dimensional image field")


def config_fov_rad(config: Mapping[str, Any]) -> float:
    """Convert a stored configuration FOV from degrees to radians."""
    if "fov" not in config:
        raise ManifestError("embedded config_json is missing fov")
    fov = float(config["fov"])
    if not math.isfinite(fov) or not 0.0 < fov < 180.0:
        raise ManifestError("config fov must be strictly between 0 and 180 degrees")
    return math.radians(fov)


def is_sequence_frame(config: Mapping[str, Any]) -> bool:
    """Identify the pure-KS per-frame sequence config format."""
    return "frame_index" in config or ("scene" in config and "u_ks" in config)


def camera_from_config(config: Mapping[str, Any]) -> CartesianObserver:
    """Rebuild the Cartesian camera stored in ``config_json``."""
    if is_sequence_frame(config):
        try:
            frame = {key: config[key] for key in FRAME_KEYS}
            # Heating metadata is irrelevant to a geometrical camera. Strip
            # only these fields on a private copy so a missing/unsupported
            # archived heating model cannot hide the geometry-only history.
            scene = frame["scene"]
            if isinstance(scene, Mapping) and isinstance(scene.get("grmhd"), Mapping):
                frame["scene"] = {**scene, "grmhd": {
                    key: value for key, value in scene["grmhd"].items()
                    if key not in GRMHD_HEATING_KEYS
                }}
            return camera_from_frame(frame)
        except (KeyError, ValueError, RuntimeError) as exc:
            raise ManifestError(f"invalid stored KS sequence camera: {exc}") from exc
    required = ("spin", "r", "theta", "phi")
    missing = [key for key in required if key not in config]
    if missing:
        raise ManifestError("embedded config_json is missing " + ", ".join(missing))
    event = Event(
        1.0,
        float(config["spin"]),
        float(config["r"]),
        math.radians(float(config["theta"])),
        math.radians(float(config["phi"])),
        float(config.get("charge", 0.0)),
    )
    model = str(config.get("observer", "zamo"))
    beta = config.get("beta")
    return CartesianObserver.from_bl(event, model, beta)


def resolve_pixel(
    archive: LoadedArchive,
    pixel: tuple[int, int] | None = None,
    *,
    col: int | None = None,
    row: int | None = None,
    x: int | None = None,
    y: int | None = None,
) -> tuple[int, int]:
    """Return integer ``(column, row)`` for a pixel on the loaded image.

    Pixel coordinates use the image convention ``(x, y)``: ``x`` is the
    column and ``y`` is the row from the top. Arrays are indexed
    ``[row, column]``, matching ``pinhole_xy(i, j, ...)`` with
    ``i = column`` and ``j = row``.
    """
    height, width = image_shape(archive)
    if pixel is not None:
        if col is not None or row is not None or x is not None or y is not None:
            raise ValueError("pass either pixel or column/row coordinates, not both")
        if len(pixel) != 2:
            raise ValueError("pixel must be a (column, row) pair")
        column, row_index = pixel
    else:
        column = col if col is not None else x
        row_index = row if row is not None else y
        if column is None or row_index is None:
            raise ValueError("pixel column and row are required")
    if type(column) is not int or type(row_index) is not int:
        raise ValueError("pixel coordinates must be integers")
    if not (0 <= column < width and 0 <= row_index < height):
        raise ValueError(
            f"pixel ({column}, {row_index}) is outside the {width}x{height} image"
        )
    return column, row_index


def pixel_direction(archive: LoadedArchive, column: int, row: int) -> np.ndarray:
    """Unit source direction for pixel ``(column, row)``."""
    height, width = image_shape(archive)
    fov = config_fov_rad(archive.config)
    yaw = math.radians(float(archive.config.get("yaw", 0.0)))
    px, py = pinhole_xy(column, row, width, height, fov)
    return pinhole_view(px, py, yaw=yaw)


def pixel_pinhole(archive: LoadedArchive, column: int, row: int) -> tuple[float, float]:
    """Pinhole ``(x, y)`` of pixel ``(column, row)``."""
    height, width = image_shape(archive)
    return pinhole_xy(column, row, width, height, config_fov_rad(archive.config))


def reject_manifest_mutation(params: Mapping[str, Any]) -> None:
    """Refuse attempts to write post-processing controls into archive metadata."""
    blocked = [key for key in ("config_json", "manifest_json", "config", "manifest") if key in params]
    if blocked:
        raise ValueError(
            "post-processing controls stay outside config.json and manifest_json: "
            + ", ".join(blocked)
        )


def scalar_field(archive: LoadedArchive, name: str) -> float | None:
    """Return a scalar stored as a 0-d or uniform array, if present."""
    if name not in archive.arrays:
        return None
    values = np.asarray(archive.arrays[name], dtype=float).reshape(-1)
    if values.size == 0:
        return None
    return float(values[0])
