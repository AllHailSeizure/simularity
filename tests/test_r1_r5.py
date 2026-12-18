"""R1–R5 for the reference solver.

Run from the repository root::

    python3 -m tests.test_r1_r5

Prints pass/fail for each check and writes ``reports/r1_r5.md``.
Thresholds are the milestone plan's. This module does not import a renderer.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import mpmath as mp

from reference.kerr import sky, sky_pinhole
from reference.kerr_ode import sky_pinhole_ode
from reference.photon_shell import (
    equatorial_radius,
    outer_horizon,
    radial_residuals,
    shell_constants,
    solve_equatorial_orbit,
)
from reference.schwarzschild import (
    azimuth_sweep,
    exact_deflection_from_infinity,
    sky_direction,
    strong_deflection,
)

# Printed Schwarzschild azimuth table: alpha in degrees, b/M, Delta phi.
R1_TABLE = (
    (6, "5.334195804", "6.32074458745"),
    (10, "8.861446459", "3.68021705449"),
    (30, "25.51551815", "2.78484784377"),
    (90, "51.03103631", "1.61242431224"),
    (120, "44.19417382", "1.07108756139"),
    (170, "8.861446459", "0.178141371174"),
)

# Printed Kerr sky fixtures. Strings, so the comparison is against the
# published digits rather than a recomputation.
R5_FIXTURES = (
    {"config": "C3", "x": "0.2", "y": "0", "theta": "1.570796326794897", "phi": "3.653524646492817"},
    {"config": "C5", "x": "-0.2", "y": "0", "theta": "1.570796326794897", "phi": "-3.653524646492817"},
    {"config": "C4", "x": "0.8", "y": "0", "theta": "1.570796326794897", "phi": "4.306769405211392"},
    {"config": "C6", "x": "0.2", "y": "0.1", "theta": "2.224071138588914", "phi": "3.518663482525494"},
    {"config": "C7", "x": "0.2", "y": "0.1", "theta": "2.882922289998577", "phi": "4.831790922257473"},
    {"config": "C9", "x": "0.2", "y": "0.1", "theta": "2.212654221801165", "phi": "3.485980194653607"},
)

# Half a unit in the last printed digit, and the ODE-versus-quadrature bound.
R5_PRINTED_ANGLE = mp.mpf("1e-15")
R5_ODE_ANGLE = mp.mpf("1e-12")

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "r1_r5.md"


def _gc_mp(th1, ph1, th2, ph2) -> mp.mpf:
    dth = th2 - th1
    dph = ph2 - ph1
    h = mp.sin(dth / 2) ** 2 + mp.sin(th1) * mp.sin(th2) * mp.sin(dph / 2) ** 2
    h = max(mp.mpf(0), min(mp.mpf(1), h))
    return 2 * mp.asin(mp.sqrt(h))


def _record(check: str, config: str, passed: bool, detail: str) -> dict:
    return {"check": check, "config": config, "passed": passed, "detail": detail}


def run_r1() -> dict:
    worst = mp.mpf(0)
    worst_row = None
    for alpha_deg, _b, delta in R1_TABLE:
        got = azimuth_sweep(math.radians(alpha_deg), r_o=50, M=1, dps=40)
        err = abs(got - mp.mpf(delta))
        if err > worst:
            worst = err
            worst_row = alpha_deg
    passed = worst <= mp.mpf("1e-11")
    return _record("R1", "Schw", bool(passed), f"max |Δφ−table|={worst} at α={worst_row}° (limit 1e-11)")


def run_outward_subcritical() -> dict:
    """Outward ray with b < b_c. The cubic has two complex roots; the leg does not turn."""
    low = azimuth_sweep(math.radians(175), r_o=50, M=1, dps=30)
    high = azimuth_sweep(math.radians(175), r_o=50, M=1, dps=40)
    conv = abs(low - high)
    # Flat space would sweep π − α. The GR correction at r = 50 is small.
    flat = mp.pi - mp.radians(175)
    captured_ok = False
    try:
        azimuth_sweep(math.radians(5), r_o=50, M=1, dps=30)
    except ValueError as exc:
        captured_ok = "captured" in str(exc) or "no exterior" in str(exc)
    # The flat angle is only a sanity window. At r = 50 the GR correction is
    # a few thousandths of a radian; a wrong branch is order 1.
    passed = conv <= mp.mpf("1e-20") and abs(high - flat) < mp.mpf("5e-3") and captured_ok
    return _record(
        "R1", "outward", bool(passed),
        f"α=175° sweep={high} |30−40|={conv} |sweep−(π−α)|={abs(high - flat)}; "
        f"α=5° captured={captured_ok}",
    )


def run_narrow_horizontal() -> dict:
    """Simple polar root whose band is only ~2e-9 wide. It must not freeze."""
    theta = mp.pi / 2 - mp.mpf("1e-9")
    alpha = mp.atan(mp.mpf("0.2"))
    kerr = sky_pinhole(1, "0", 50, theta, 0, "0.2", "0", dps=25)
    schw = sky_direction(alpha, 0, r_o=50, theta_o=theta, M=1, dps=25)
    err = _gc_mp(kerr["theta"], kerr["phi"], schw[0], schw[1])
    frozen = abs(kerr["theta"] - theta)
    passed = kerr["class"] == "escaped" and err <= mp.mpf("1e-12") and frozen > mp.mpf("1e-12")
    return _record(
        "R4", "narrow", bool(passed),
        f"ang={err} |θ∞−θ_o|={frozen} (a frozen latitude would miss by ~1e-9)",
    )


def run_r2() -> dict:
    mp.mp.dps = 40
    limits = ((mp.mpf("1e-6"), mp.mpf("1e-5")), (mp.mpf("1e-9"), mp.mpf("1e-8")))
    parts = []
    passed = True
    for eps, limit in limits:
        b_c = 3 * mp.sqrt(3)
        b = b_c * (1 + eps)
        exact = exact_deflection_from_infinity(b, M=1, dps=40)
        approx = strong_deflection(b, M=1, dps=40)
        err = abs(exact - approx)
        ok = err <= limit
        passed = passed and bool(ok)
        parts.append(f"ε={eps}: |exact−SDL|={err} (limit {limit})")
    return _record("R2", "Schw", passed, "; ".join(parts))


def run_r3() -> dict:
    mp.mp.dps = 40
    parts = []
    passed = True
    for prograde in (True, False):
        closed = equatorial_radius("1", "0.9", prograde, 40)
        solved, solved_xi = solve_equatorial_orbit("1", "0.9", prograde, 40)
        rel = abs(solved - closed) / closed
        value, derivative, xi, eta = radial_residuals("1", "0.9", closed, 40)
        scale = max(1, abs(closed)) ** 4
        ok = (
            rel <= mp.mpf("1e-20")
            and abs(value) / scale <= mp.mpf("1e-20")
            and abs(derivative) / scale <= mp.mpf("1e-20")
            and abs(eta) <= mp.mpf("1e-20")
        )
        passed = passed and bool(ok)
        parts.append(
            f"{'pro' if prograde else 'retro'} rel(r)={rel} |R|/scale={abs(value)/scale} "
            f"|η|={abs(eta)} |ξ−solved|={abs(xi - solved_xi)}"
        )
    for radius in ("2.2", "2.8", "3.1"):
        value, derivative, _xi, _eta = radial_residuals("1", "0.9", radius, 40)
        scale = max(1, abs(mp.mpf(radius))) ** 4
        ok = abs(value) / scale <= mp.mpf("1e-20") and abs(derivative) / scale <= mp.mpf("1e-20")
        passed = passed and bool(ok)
        parts.append(f"r={radius} |R|/scale={abs(value)/scale}")
    mass = mp.mpf(1)
    spin = mp.mpf("0.9")

    def xi_only(r):
        xi, _eta = shell_constants(mass, spin, r, 40)
        return xi

    r_polar = mp.findroot(xi_only, mp.mpf("2.5"))
    xi_polar, _eta = shell_constants(mass, spin, r_polar, 40)
    value, _derivative, _xi, _eta = radial_residuals(mass, spin, r_polar, 40)
    scale = max(1, abs(r_polar)) ** 4
    ok = abs(xi_polar) <= mp.mpf("1e-20") and abs(value) / scale <= mp.mpf("1e-20")
    passed = passed and bool(ok)
    parts.append(f"polar |ξ|={abs(xi_polar)} |R|/scale={abs(value)/scale}")
    parts.append(f"r+={outer_horizon('1', '0.9', 40)}")
    return _record("R3", "a=0.9", passed, "; ".join(parts))


def run_r4() -> dict:
    mp.mp.dps = 40
    specs = [
        ("right10", math.radians(10), 0.0, math.tan(math.radians(10)), 0.0),
        ("tangential", math.pi / 2, 0.0, None, None),
        ("up10", math.radians(10), math.pi / 2, 0.0, math.tan(math.radians(10))),
        ("down10", math.radians(10), -math.pi / 2, 0.0, -math.tan(math.radians(10))),
    ]
    passed = True
    parts = []
    for name, alpha, _beta, x, y in specs:
        schw = sky_direction(alpha, _beta, r_o=50, M=1, dps=40)
        if name == "tangential":
            kerr = sky(1, "0", 50, mp.pi / 2, 0, 0, 0, -1, dps=40, tangential=True)
        else:
            kerr = sky_pinhole(1, "0", 50, mp.pi / 2, 0, x, y, dps=40)
        err = _gc_mp(kerr["theta"], kerr["phi"], schw[0], schw[1])
        ok = err <= mp.mpf("1e-15")
        passed = passed and bool(ok)
        parts.append(f"{name} ang={err}")
    up = sky_pinhole(1, "0", 50, mp.pi / 2, 0, 0, math.tan(math.radians(10)), dps=40)
    target_th = mp.mpf("2.109420727694219")
    err_up = _gc_mp(up["theta"], up["phi"], target_th, mp.pi)
    ok = err_up <= mp.mpf("1e-15") and up["n_poles"] >= 1
    passed = passed and bool(ok)
    parts.append(f"printed up ang={err_up} poles={up['n_poles']}")
    down = sky_pinhole(1, "0", 50, mp.pi / 2, 0, 0, -math.tan(math.radians(10)), dps=40)
    err_down = _gc_mp(down["theta"], down["phi"], mp.pi - target_th, mp.pi)
    ok = err_down <= mp.mpf("1e-15") and down["n_poles"] >= 1
    passed = passed and bool(ok)
    parts.append(f"printed down ang={err_down} poles={down['n_poles']}")
    return _record("R4", "a=0", passed, "; ".join(parts))


def run_r5() -> list[dict]:
    rows = []
    configs = {
        "C3": (1, "0.9", 50, math.pi / 2),
        "C4": (1, "0.9", 10, math.pi / 2),
        "C5": (1, "-0.9", 50, math.pi / 2),
        "C6": (1, "0.9", 50, math.radians(60)),
        "C7": (1, "0.9", 50, math.radians(5)),
        "C9": (1, "0.5", 50, math.radians(60)),
    }
    for fix in R5_FIXTURES:
        name = fix["config"]
        mass, spin, r_o, theta = configs[name]
        quad = sky_pinhole(mass, spin, r_o, theta, 0, fix["x"], fix["y"], dps=30)
        high = sky_pinhole(mass, spin, r_o, theta, 0, fix["x"], fix["y"], dps=40)
        conv = _gc_mp(quad["theta"], quad["phi"], high["theta"], high["phi"])
        printed = _gc_mp(high["theta"], high["phi"], mp.mpf(fix["theta"]), mp.mpf(fix["phi"]))
        ode = sky_pinhole_ode(mass, spin, r_o, theta, 0, fix["x"], fix["y"], dps=20)
        ode_err = _gc_mp(ode["theta"], ode["phi"], high["theta"], high["phi"])
        passed = (
            quad["class"] == "escaped"
            and conv <= mp.mpf("1e-20")
            and printed <= R5_PRINTED_ANGLE
            and ode_err <= R5_ODE_ANGLE
        )
        rows.append(_record(
            "R5", name, bool(passed),
            f"class={quad['class']} conv(30↔40)={conv} vs printed={printed} "
            f"ODE−quad={ode_err} (limits 1e-15, 1e-12)",
        ))
    rows.append(_degenerate_polar())
    return rows


def _degenerate_polar() -> dict:
    """Constant-latitude principal null, and a non-equatorial η = 0 separatrix."""
    mp.mp.dps = 25
    mass = mp.mpf(1)
    spin = mp.mpf("0.9")
    r_o = mp.mpf(50)
    theta = mp.radians(5)

    def equilibrium(n_phi):
        # Constant latitude is the repeated polar root: L = a E sin²θ.
        # A loose root of K = 0 is not that equilibrium.
        n_r = -mp.sqrt(1 - n_phi ** 2)
        from reference.kerr import _launch
        launch = _launch(mass, spin, r_o, theta, n_r, mp.mpf(0), n_phi, False)
        return launch["L"] - spin * launch["E"] * mp.sin(theta) ** 2

    n_phi = mp.findroot(equilibrium, mp.mpf("0.002"))
    n_r = -mp.sqrt(1 - n_phi ** 2)
    outward = sky(mass, spin, r_o, theta, 0, n_r, 0, n_phi, dps=25)
    inward = sky(mass, spin, r_o, theta, 0, -n_r, 0, n_phi, dps=25)
    dth = abs(outward["theta"] - theta)
    null_ok = (
        outward["class"] == "escaped"
        and inward["class"] == "captured"
        and dth <= mp.mpf("1e-12")
        and outward["n_poles"] == 0
    )
    theta_s = mp.pi / 3
    from reference.kerr import _launch

    def residual(n_phi_s, n_theta):
        n_r_s = -mp.sqrt(1 - n_phi_s ** 2 - n_theta ** 2)
        launch = _launch(mass, spin, r_o, theta_s, n_r_s, n_theta, n_phi_s, False)
        return [launch["L"], launch["Q"]]

    solved = mp.findroot(residual, (mp.mpf("0.001"), mp.mpf("0.01")))
    n_phi_s, n_theta = solved[0], solved[1]
    n_r_s = -mp.sqrt(1 - n_phi_s ** 2 - n_theta ** 2)
    sep = sky(mass, spin, r_o, theta_s, 0, n_r_s, n_theta, n_phi_s, dps=25)
    sep_ok = (
        sep["class"] == "escaped"
        and sep["n_poles"] == 0
        and math.isfinite(float(sep["theta"]))
        and math.isfinite(float(sep["phi"]))
    )
    passed = bool(null_ok and sep_ok)
    return _record(
        "R5", "degenerate", passed,
        f"principal-null dθ={dth} inward={inward['class']}; "
        f"separatrix class={sep['class']} θ={sep['theta']} poles={sep['n_poles']}",
    )


def run_reference() -> list[dict]:
    rows = [run_r1(), run_outward_subcritical(), run_r2(), run_r3(), run_r4(), run_narrow_horizontal()]
    rows.extend(run_r5())
    return rows


def _write(rows: list[dict]) -> None:
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    failures = [row for row in rows if not row["passed"]]
    lines = [
        "# Reference checks R1–R5",
        "",
        "Generated by `python3 -m tests.test_r1_r5`.",
        "",
        f"Failures: {len(failures)}",
        "",
        "| Check | Case | Result | Measured |",
        "|---|---|---|---|",
    ]
    for row in rows:
        flag = "pass" if row["passed"] else "fail"
        detail = row["detail"].replace("|", "/")
        lines.append(f"| {row['check']} | {row['config']} | {flag} | {detail} |")
    if failures:
        lines.extend(["", "## Failures", ""])
        for row in failures:
            lines.append(f"- **{row['check']} {row['config']}**: {row['detail']}")
    lines.append("")
    REPORT.write_text("\n".join(lines))


def main() -> int:
    print("Reference checks R1–R5", flush=True)
    rows = run_reference()
    failed = 0
    for row in rows:
        flag = "PASS" if row["passed"] else "FAIL"
        if not row["passed"]:
            failed += 1
        print(f"{flag}  {row['check']:4}  {row['config']:12}  {row['detail']}", flush=True)
    _write(rows)
    print(f"Wrote {REPORT}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
