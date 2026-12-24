"""Moving-observer production cameras.

Seventeen views, 100° horizontal field of view. The names and numeric
parameters match the table reconstructed in ``simularity.ks.benchmark`` from the issue
body plus Perturabo's audit additions: three flat controls, D2–D11, the
three outward companions, and one off-equatorial view.

Camera convention:

- inward optical axis ``-e_(r)``
- image ``+x`` along ``+e_(φ)``
- image ``+y`` along ``-e_(θ)``
- outward companions apply an exact 180° yaw, so the optical axis is
  ``+e_(r)`` and image ``+x`` lies along ``-e_(φ)``

Local boost components are ``(β_r, β_θ, β_φ)`` in the ZAMO tetrad.
"""

from __future__ import annotations

import math
from typing import Any

from simularity.bl.geodesic.settings import LADDER, VALIDATION_ATOL, VALIDATION_RTOL

OBSERVER_FOV = math.radians(100.0)
OBSERVER_FOV_DEG = 100.0
CHARGE = 0.0
PHI_O = 0.0

# Cartesian cheap rung chosen by the M4 native calibration, versus the
# validation tight pair. ``mid`` is the production cheap setting.
CHEAP = next(rung for rung in LADDER if rung["name"] == "mid")
TIGHT = {"name": "tight", "rtol": VALIDATION_RTOL, "atol": VALIDATION_ATOL}

# Inward M1 pointing. Outward companions yaw 180° about the image y-axis.
INWARD_OPTICAL_AXIS = "-e_(r)"
INWARD_IMAGE_AXES = "+x = +e_(φ), +y = -e_(θ)"
OUTWARD_OPTICAL_AXIS = "+e_(r)"
OUTWARD_IMAGE_AXES = "+x = -e_(φ), +y = -e_(θ)"

# Issue #19 plus the audit additions that make 17 frames. ``beta`` is the
# explicit local boost for ``model='boost'``; named models fill β from the
# observer construction. ``fov_clipping`` records Perturabo's audit finding
# that a 100° frame is accepted even when the shadow is clipped or absent.
_VIEW_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "D0",
        "M": 0.0,
        "a": 0.0,
        "r": 10.0,
        "theta": math.pi / 2,
        "model": "static",
        "beta": None,
        "outward": False,
        "note": "flat static control",
        "observer": "static (coincides with ZAMO in Minkowski space)",
        "boost_relative_to_camera": "none; β = 0",
        "stability": "n/a (flat control)",
        "fov_clipping": "not expected; empty sky, no shadow",
    },
    {
        "name": "D1",
        "M": 0.0,
        "a": 0.0,
        "r": 10.0,
        "theta": math.pi / 2,
        "model": "boost",
        "beta": (0.8, 0.0, 0.0),
        "outward": False,
        "note": "flat transverse boost β=0.8",
        "observer": "local Lorentz boost β = 0.8",
        "boost_relative_to_camera": (
            "β = (0.8, 0, 0) along +e_(r), opposite the inward optical axis "
            "-e_(r); the camera looks against the boost"
        ),
        "stability": "n/a (flat control)",
        "fov_clipping": "not expected; empty sky, no shadow",
    },
    {
        "name": "D_flat_longitudinal",
        "M": 0.0,
        "a": 0.0,
        "r": 10.0,
        "theta": math.pi / 2,
        "model": "boost",
        "beta": (0.0, 0.0, 0.8),
        "outward": False,
        "note": "third flat control; longitudinal boost, inferred from the 17-view count",
        "observer": "local Lorentz boost β = 0.8",
        "boost_relative_to_camera": (
            "β = (0, 0, 0.8) along +e_(φ), which is image +x for the inward camera"
        ),
        "stability": "n/a (flat control)",
        "fov_clipping": "not expected; empty sky, no shadow",
    },
    {
        "name": "D2",
        "M": 1.0,
        "a": 0.0,
        "r": 10.0,
        "theta": math.pi / 2,
        "model": "static",
        "beta": None,
        "outward": False,
        "note": "Schwarzschild static",
        "observer": "static",
        "boost_relative_to_camera": "none; static observer, β_φ cancels frame dragging (zero here)",
        "stability": "static worldline outside the photon sphere",
        "fov_clipping": "not expected at r = 10M with a 100° field",
    },
    {
        "name": "D3",
        "M": 1.0,
        "a": 0.0,
        "r": 10.0,
        "theta": math.pi / 2,
        "model": "infall",
        "beta": None,
        "outward": False,
        "note": "Schwarzschild radial infall",
        "observer": "radial infall from rest at infinity (E = 1, L = 0)",
        "boost_relative_to_camera": "β along -e_(r), toward the hole and along the inward optical axis",
        "stability": "n/a (infalling geodesic)",
        "fov_clipping": "not expected at r = 10M with a 100° field",
    },
    {
        "name": "D4",
        "M": 1.0,
        "a": 0.0,
        "r": 6.0,
        "theta": math.pi / 2,
        "model": "prograde",
        "beta": None,
        "outward": False,
        "note": "Schwarzschild circular at ISCO",
        "observer": "prograde circular geodesic",
        "boost_relative_to_camera": "β along +e_(φ), image +x for the inward camera",
        "stability": "marginally stable Schwarzschild ISCO at r = 6M",
        "fov_clipping": "accepted; Perturabo's audit found the shadow clipped on a 100° inward frame",
    },
    {
        "name": "D5",
        "M": 1.0,
        "a": 0.0,
        "r": 2.5,
        "theta": math.pi / 2,
        "model": "infall",
        "beta": None,
        "outward": False,
        "note": "radial infall inside photon sphere",
        "observer": "radial infall from rest at infinity (E = 1, L = 0)",
        "boost_relative_to_camera": "β along -e_(r), toward the hole and along the inward optical axis",
        "stability": "n/a (infalling geodesic)",
        "fov_clipping": "not expected; inward aberration keeps the shadow inside the 100° frame",
    },
    {
        "name": "D5_outward",
        "M": 1.0,
        "a": 0.0,
        "r": 2.5,
        "theta": math.pi / 2,
        "model": "infall",
        "beta": None,
        "outward": True,
        "note": "D5 outward companion",
        "observer": "radial infall from rest at infinity (E = 1, L = 0)",
        "boost_relative_to_camera": "β along -e_(r), opposite the outward optical axis +e_(r)",
        "stability": "n/a (infalling geodesic)",
        "fov_clipping": "accepted; companion is retained as a radial-g check of the escaping sky",
    },
    {
        "name": "D6",
        "M": 1.0,
        "a": 0.9,
        "r": 10.0,
        "theta": math.pi / 2,
        "model": "static",
        "beta": None,
        "outward": False,
        "note": "Kerr static",
        "observer": "static",
        "boost_relative_to_camera": "static boost against ZAMO frame dragging, along -e_(φ)",
        "stability": "static worldline outside the ergosphere",
        "fov_clipping": "not expected at r = 10M with a 100° field",
    },
    {
        "name": "D7",
        "M": 1.0,
        "a": 0.9,
        "r": 10.0,
        "theta": math.pi / 2,
        "model": "zamo",
        "beta": None,
        "outward": False,
        "note": "Kerr ZAMO",
        "observer": "ZAMO / LNRF",
        "boost_relative_to_camera": "none; β = 0 by definition",
        "stability": "n/a (ZAMO congruence)",
        "fov_clipping": "not expected at r = 10M with a 100° field",
    },
    {
        "name": "D8",
        "M": 1.0,
        "a": 0.9,
        "r": 3.0,
        "theta": math.pi / 2,
        "model": "prograde",
        "beta": None,
        "outward": False,
        "note": "Kerr prograde circular",
        "observer": "prograde circular geodesic",
        "boost_relative_to_camera": "β along +e_(φ), image +x for the inward camera",
        "stability": "stable; r = 3M lies outside the prograde ISCO ≈ 2.321M",
        "fov_clipping": "accepted; Perturabo's audit found the shadow clipped on a 100° inward frame",
    },
    {
        "name": "D9",
        "M": 1.0,
        "a": 0.9,
        "r": 10.0,
        "theta": math.pi / 2,
        "model": "retrograde",
        "beta": None,
        "outward": False,
        "note": "Kerr retrograde circular",
        "observer": "retrograde circular geodesic",
        "boost_relative_to_camera": "β along -e_(φ), image -x for the inward camera",
        "stability": "stable; r = 10M lies outside the retrograde ISCO ≈ 8.717M",
        "fov_clipping": "not expected at r = 10M with a 100° field",
    },
    {
        "name": "D10",
        "M": 1.0,
        "a": 0.9,
        "r": 1.8,
        "theta": math.pi / 2,
        "model": "zamo",
        "beta": None,
        "outward": False,
        "note": "ZAMO inside ergosphere",
        "observer": "ZAMO / LNRF",
        "boost_relative_to_camera": "none; β = 0 by definition",
        "stability": "n/a (ZAMO congruence)",
        "fov_clipping": "accepted; inward 100° frame is capture-dominated inside the ergosphere",
    },
    {
        "name": "D10_outward",
        "M": 1.0,
        "a": 0.9,
        "r": 1.8,
        "theta": math.pi / 2,
        "model": "zamo",
        "beta": None,
        "outward": True,
        "note": "D10 outward companion",
        "observer": "ZAMO / LNRF",
        "boost_relative_to_camera": "none; β = 0 by definition",
        "stability": "n/a (ZAMO congruence)",
        "fov_clipping": "accepted; outward shadow edge is clipped on the 100° frame",
    },
    {
        "name": "D11",
        "M": 1.0,
        "a": 0.9,
        "r": 1.8,
        "theta": math.pi / 2,
        "model": "infall",
        "beta": None,
        "outward": False,
        "note": "radial infall inside ergosphere",
        "observer": "radial infall from rest at infinity (E = 1, L = 0)",
        "boost_relative_to_camera": "β along -e_(r), toward the hole and along the inward optical axis",
        "stability": "n/a (infalling geodesic)",
        "fov_clipping": "accepted; inward shadow is clipped on the right of the 100° frame",
    },
    {
        "name": "D11_outward",
        "M": 1.0,
        "a": 0.9,
        "r": 1.8,
        "theta": math.pi / 2,
        "model": "infall",
        "beta": None,
        "outward": True,
        "note": "D11 outward companion",
        "observer": "radial infall from rest at infinity (E = 1, L = 0)",
        "boost_relative_to_camera": "β along -e_(r), opposite the outward optical axis +e_(r)",
        "stability": "n/a (infalling geodesic)",
        "fov_clipping": "accepted; companion is retained as a radial-g check of the escaping sky",
    },
    {
        "name": "D_off_equatorial",
        "M": 1.0,
        "a": 0.9,
        "r": 10.0,
        "theta": math.radians(60.0),
        "model": "zamo",
        "beta": None,
        "outward": False,
        "note": "off-equatorial Kerr ZAMO from the #19 audit",
        "observer": "ZAMO / LNRF",
        "boost_relative_to_camera": "none; β = 0 by definition",
        "stability": "n/a (ZAMO congruence)",
        "fov_clipping": "not expected at r = 10M with a 100° field",
    },
)

VIEW_ORDER = tuple(spec["name"] for spec in _VIEW_SPECS)


def _benchmark_view(spec: dict[str, Any]) -> dict[str, Any]:
    """Subset used by the Cartesian timing tables."""
    return {
        "name": spec["name"],
        "M": spec["M"],
        "a": spec["a"],
        "r": spec["r"],
        "theta": spec["theta"],
        "model": spec["model"],
        "beta": spec["beta"],
        "outward": spec["outward"],
        "note": spec["note"],
    }


OBSERVER_VIEWS = tuple(_benchmark_view(spec) for spec in _VIEW_SPECS)
OBSERVER_SAMPLE_NAMES = (
    "D0",
    "D5",
    "D5_outward",
    "D8",
    "D10",
    "D10_outward",
    "D11",
    "D11_outward",
    "D_off_equatorial",
)


def view_by_name(name: str) -> dict[str, Any]:
    for spec in _VIEW_SPECS:
        if spec["name"] == name:
            return dict(spec)
    raise KeyError(name)


def camera_axes(outward: bool) -> dict[str, str]:
    if outward:
        return {
            "optical_axis": OUTWARD_OPTICAL_AXIS,
            "image_axes": OUTWARD_IMAGE_AXES,
            "yaw": "180° about the image y-axis relative to the inward camera",
        }
    return {
        "optical_axis": INWARD_OPTICAL_AXIS,
        "image_axes": INWARD_IMAGE_AXES,
        "yaw": "none; standard inward convention",
    }


def configuration_record() -> dict[str, Any]:
    """Machine-readable frozen table written next to the production report."""
    views = []
    for spec in _VIEW_SPECS:
        axes = camera_axes(bool(spec["outward"]))
        views.append(
            {
                "name": spec["name"],
                "M": spec["M"],
                "a_over_M": None if spec["M"] == 0.0 else spec["a"] / spec["M"],
                "r_over_M": None if spec["M"] == 0.0 else spec["r"] / spec["M"],
                "r": spec["r"],
                "theta_o": spec["theta"],
                "theta_o_deg": math.degrees(spec["theta"]),
                "phi_o": PHI_O,
                "charge": CHARGE,
                "model": spec["model"],
                "beta": None if spec["beta"] is None else list(spec["beta"]),
                "outward": spec["outward"],
                "fov_deg": OBSERVER_FOV_DEG,
                "fov": OBSERVER_FOV,
                "observer": spec["observer"],
                "optical_axis": axes["optical_axis"],
                "image_axes": axes["image_axes"],
                "yaw": axes["yaw"],
                "boost_relative_to_camera": spec["boost_relative_to_camera"],
                "stability": spec["stability"],
                "fov_clipping": spec["fov_clipping"],
                "note": spec["note"],
            }
        )
    return {
        "issue": 19,
        "n_views": len(views),
        "fov_deg": OBSERVER_FOV_DEG,
        "fov_kind": "horizontal",
        "charge": CHARGE,
        "cheap": dict(CHEAP),
        "tight": dict(TIGHT),
        "camera_convention": {
            "inward_optical_axis": INWARD_OPTICAL_AXIS,
            "inward_image_axes": INWARD_IMAGE_AXES,
            "outward_optical_axis": OUTWARD_OPTICAL_AXIS,
            "outward_image_axes": OUTWARD_IMAGE_AXES,
        },
        "views": views,
    }
