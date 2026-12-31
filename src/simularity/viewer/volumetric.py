"""One-pixel GRMHD replay from a fully identified sequence archive.

A geometrical ray history and a transfer integration are different products:
the latter may terminate at an optical-depth cutoff. Only certify the stored
intensity and optical depth when the original dump and calibration are available.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from simularity.ks.backend import native_module
from simularity.ks.camera import CartesianObserver
from simularity.sequence.runner import _dump_sha256, renderer_provenance
from simularity.sequence.schema import GRMHD_SPECIES_KEYS, validate_grmhd_heating
from simularity.transfer.backend import native_camera, native_medium
from simularity.transfer.gold2020 import GOLD_HORIZON_GAP_M
from simularity.transfer.grmhd.medium import GrmhdMedium, GrmhdPlasma
from simularity.transfer.integrator import DEFAULT_TAU_CUT


def retrace_volume_pixel(
    config: dict[str, Any], camera: CartesianObserver, column: int, row: int
) -> dict[str, Any]:
    """Replay precisely the sequence renderer's one-pixel transfer operation.

    Historic archives without a pinned source, and missing or replaced dumps,
    remain explicitly unverified. Hash before and after reading the dump.
    """
    grmhd = config.get("scene", {}).get("grmhd")
    digest = config.get("grmhd_sha256")
    if not isinstance(grmhd, dict) or not isinstance(digest, str) or len(digest) != 64:
        return {"status": "unverified", "reason": "archive lacks a pinned GRMHD sequence source"}
    try:
        # Archive replay must never resolve a missing species index to today's
        # defaults: the old bulk-gamma model is not the corrected species EOS.
        heating = validate_grmhd_heating(grmhd, required=True)
        if config.get("backend") != "cpp":
            return {"status": "unverified", "reason": "archive uses retired reference transfer backend"}
        # Installed wheels may have commit=None but still identify the exact
        # source and native binary by digest. Matching those complete records
        # permits pixel comparison; the inspector independently reports an
        # overall unverified result when checkout provenance is unavailable.
        if config.get("provenance") != renderer_provenance("cpp"):
            return {"status": "unverified", "reason": "archive GRMHD renderer provenance is missing or incompatible"}
        path = Path(grmhd["path"])
        if not path.is_absolute() or not path.is_file():
            return {"status": "unverified", "reason": "original GRMHD dump is unavailable"}
        if _dump_sha256(path) != digest:
            return {"status": "unverified", "reason": "GRMHD dump SHA-256 differs from archive"}
        geometry = camera.geometry
        plasma = GrmhdPlasma.from_file(
            path,
            geometry=geometry,
            **{key: grmhd[key] for key in ("mass_msun", "m_unit_g", "r_high", "r_low", "sigma_cut")},
            **{key: heating[key] for key in GRMHD_SPECIES_KEYS},
        )
        if camera.r <= plasma.dump.r_out * geometry.M:
            return {"status": "unverified", "reason": "camera lies within the source dump"}
        if "time" in grmhd and (
            plasma.dump.time is None
            or not math.isclose(plasma.dump.time, grmhd["time"], rel_tol=1e-12, abs_tol=1e-12)
        ):
            return {"status": "unverified", "reason": "GRMHD header time differs from archive"}
        if _dump_sha256(path) != digest:
            return {"status": "unverified", "reason": "GRMHD dump changed while loading"}

        # Reproduce the exact angular-to-impact-parameter conversion and yaw
        # rotation used by sequence.runner._render_grmhd. A single-pixel
        # batch uses its original pixel centre, NOT the centre of a 1x1 image.
        yaw = math.radians(float(config["yaw"]))
        if yaw:
            angle = math.remainder(yaw, math.tau)
            c, s = (-1.0, 0.0) if abs(angle) == math.pi else (math.cos(angle), math.sin(angle))
            tetrad = camera.frame.copy()
            tetrad[1] = c * camera.frame[1] - s * camera.frame[3]
            tetrad[3] = s * camera.frame[1] + c * camera.frame[3]
            camera = CartesianObserver.from_ks(
                geometry, camera.event.x, camera.event.y, camera.event.z,
                tetrad, T=camera.event.T,
            )
        fov = math.radians(float(config["fov"]))
        fov_m = 2.0 * camera.r * math.tan(fov / 2.0)
        size = int(config["size"])
        if not (0 <= column < size and 0 <= row < size):
            return {"status": "unverified", "reason": "pixel is outside archived transfer grid"}
        edges = np.linspace(-0.5 * fov_m, 0.5 * fov_m, size + 1)
        centres = 0.5 * (edges[:-1] + edges[1:])
        x, y = float(centres[column] / camera.r), float(centres[size - 1 - row] / camera.r)
        medium = GrmhdMedium(plasma)
        common = {
            "r_g_cm": plasma.units.r_g_cm, "nu_obs_hz": grmhd["freq_hz"],
            "tau_cut": DEFAULT_TAU_CUT, "rtol": float(config["rtol"]),
            "atol": float(config["atol"]),
        }
        r_stop = geometry.outer_horizon() + GOLD_HORIZON_GAP_M * geometry.M
        payload = native_module().render_transfer_batch(
            native_camera(camera), np.array([x]), np.array([y]), native_medium(medium),
            **common, workers=1, r_stop=r_stop, r_emit=medium.r_max * geometry.M, n_sub=1,
        )
        intensity, tau = payload["intensity_nu"][0], payload["optical_depth"][0]
        if not all(math.isfinite(float(v)) and float(v) >= 0 for v in (intensity, tau)):
            return {"status": "unverified", "reason": "transfer replay produced invalid values"}
        return {
            "status": "replayed", "specific_intensity_cgs": float(intensity),
            "optical_depth": float(tau), "dump_sha256": digest,
            "history_scope": "geodesic_only; transfer may terminate at optical depth cutoff",
        }
    except (OSError, KeyError, IndexError, ValueError, RuntimeError, ImportError) as exc:
        return {"status": "unverified", "reason": f"GRMHD transfer replay unavailable: {exc}"}
