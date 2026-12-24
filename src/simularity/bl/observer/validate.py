"""Run fast quantitative checks with python -m simularity.bl.observer.validate."""

import argparse
import json
from math import cos, pi, sin, sqrt
from pathlib import Path

import numpy as np

from simularity.bl.geodesic.angles import cartesian_from_angles, great_circle
from simularity.bl.geodesic.metric import delta_at
from simularity.bl.geodesic.potentials import RayClass, classify_radial

from .critical import aberrate, clear, shell
from .observer import Event, Observer
from .render import render, trace


def validate():
    rows = {}

    def check(label, error, limit=1e-12):
        error = float(error)
        rows[label] = (
            max(rows.get(label, (0,))[0], error if np.isfinite(error) else np.inf),
            limit,
        )

    def frame(o, label="frame", limit=1e-12):
        residual = o.frame @ o.metric @ o.frame.T - np.diag([-1, 1, 1, 1])
        check(label + " orthonormality", abs(residual).max(), limit)
        check(label + " velocity norm", abs(residual[0, 0]), limit)

    # In this equatorial basis local r, theta, phi map to x, -z, y.
    flat = Observer(Event(0, 0, 10), "boost", [0.2, 0, 0.8])
    frame(flat)
    b = flat.beta
    gamma = 1 / sqrt(1 - b @ b)
    for n in np.vstack((np.eye(3), -np.eye(3))):
        ray, g = trace(flat, n)
        check("SR Doppler", abs(g * gamma * (1 - b @ n) - 1))
        parallel = b * (b @ n) / (b @ b)
        expected = (parallel - b + (n - parallel) / gamma) / (1 - b @ n)
        sky = np.array(cartesian_from_angles(ray.theta, ray.phi))
        chord = np.linalg.norm(sky - expected[[0, 2, 1]] * [1, 1, -1])
        check("SR aberration (rad)", 2 * np.arcsin(chord / 2))

    data = render(Observer(Event(1, 0, 10), "static"), 5, np.deg2rad(100))
    mask = data["ray_class"] == "escaped"
    check("unresolved static pixels", np.sum(data["ray_class"] == "unresolved"), 0)
    for field, power in (("g", 1), ("g4", 4), ("temperature_ratio", 1)):
        check(
            "Schwarzschild static " + field,
            abs(data[field][mask] * sqrt(0.8) ** power - 1).max()
            if mask.any()
            else np.inf,
        )
    for r in (10, 2.5, 2.01, 2.0001):
        o = Observer(Event(1, 0, r), "infall")
        _, g = trace(o, [1, 0, 0])
        check("Schwarzschild infall", abs(g * (1 + sqrt(2 / r)) - 1))

    # Radial light arriving from infinity in Reissner–Nordström.
    rn = Event(1, 0, 2.5, charge=0.8)
    speed2 = 2 * rn.M / rn.r - (rn.charge / rn.r)**2
    for model, factor in (("static", sqrt(1 - speed2)), ("infall", 1 + sqrt(speed2))):
        _, g = trace(Observer(rn, model), [1, 0, 0])
        check("Reissner–Nordström " + model, abs(g * factor - 1))

    for a in (0.9, -0.9):
        for model, r in (("prograde", 2.0), ("prograde", 3.0), ("retrograde", 10.0)):
            o = Observer(Event(1, a, r), model)
            frame(o)
            # Equatorial circular geodesic condition from radial metric derivatives.
            omega = o.u[3] / o.u[0]
            check("circular geodesic", abs(r**3 * omega**2 - (1 - a * omega) ** 2))
            check("orbit stability mismatch", o.stable != (r != 2.0), 0)
    frame(Observer(Event(1, 0.9, 6, 1e-7)))
    frame(Observer(Event(1, 0.9, 1.4359)), "near horizon", 1e-9)
    frame(Observer(Event(1, 0, 10), "boost", [0, 0.99999, 0]), "high boost", 1e-9)
    inner = Observer(Event(1, 0.9, 1.8))
    frame(inner)
    check(
        "ZAMO dragging",
        abs(inner.u[3] / inner.u[0] + inner.metric[0, 3] / inner.metric[3, 3]),
    )
    for E in (0.0, -1.0):
        check(
            "nonpositive energy failures",
            classify_radial(1, 0.9, 1.8, -1, E, -3, 0)[0] != RayClass.CAPTURED,
            0,
        )
    check(
        "trapped ray failures",
        classify_radial(1, 0, 2.5, -1, 1, 5.4, 0)[0] != RayClass.CAPTURED,
        0,
    )
    check(
        "critical ray failures",
        classify_radial(1, 0, 3, 0, 1, 3, 18)[0] != RayClass.CRITICAL,
        0,
    )
    for outward in (True, False):
        classes = render(inner, 4, pi / 2, outward=outward)["ray_class"]
        check("unresolved ergosphere pixels", np.sum(classes == "unresolved"), 0)

    pairs = [
        (Event(1, 0.9, 10), "static"),
        (Event(1, 0.9, 3), "prograde"),
        (Event(1, 0.9, 10), "retrograde"),
        (Event(1, 0.9, 1.8), "infall"),
        (Event(1, 0.8, 1.8, charge=0.5), "infall"),
        (Event(1, -0.6, 4, charge=0.7), "prograde"),
        (Event(1, -0.7, 8, 1.1, 0.4), "boost"),
    ]
    for e, model in pairs:
        z = Observer(e)
        o = Observer(e, model, [0.2, 0.3, -0.4] if model == "boost" else None)
        frame(o)
        curve = shell(z)
        moving, _ = aberrate(curve, o.beta)
        compared = 0
        for v in ([1, 0.2, 0.1], [1, -0.3, -0.3], [-0.2, 0.4, -1], [-1, 0.3, 0.7]):
            n = v / np.linalg.norm(v)
            other, factor = aberrate(n, o.beta)
            if not (clear(n, curve) and clear(other, moving)):
                continue
            first, g = trace(z, n)
            second, h = trace(o, other)
            check("class mismatches", first.ray_class != second.ray_class, 0)
            check(
                "unresolved paired rays",
                "unresolved" in (first.ray_class, second.ray_class),
                0,
            )
            if first.ray_class == second.ray_class == "escaped":
                compared += 1
                check(
                    model + " sky (rad)",
                    great_circle(first.theta, first.phi, second.theta, second.phi),
                    1e-8,
                )
                check(model + " Doppler", abs(h / (factor * g) - 1), 1e-10)
        check(model + " missing escaped pairs", compared == 0, 0)
    return rows


def validate_archive(path):
    """Score a manually rendered archive, independently of its JSON sidecar."""
    with np.load(path, allow_pickle=False) as data:
        identity = json.loads(data["identity"].item())
        shape = (identity["size"],) * 2
        classes = data["ray_class"]
        if classes.shape != shape:
            raise ValueError("ray class shape does not match the camera")
        counts = {kind.value: int(np.sum(classes == kind.value)) for kind in RayClass}
        escaped = classes == "escaped"
        masked = ~escaped
        rows = {
            "unknown classes": (classes.size - sum(counts.values()), 0),
            "unresolved": (counts["unresolved"], 0),
        }
        for key in ("theta", "phi", "g", "g4", "temperature_ratio"):
            field = data[key]
            if field.shape != shape or field.dtype != np.float64:
                raise ValueError(f"{key} must be a float64 camera field")
            bad = np.sum(~np.isfinite(field[escaped])) + np.sum(
                ~np.isnan(field[masked])
            )
            rows[key + " invalid values"] = (bad, 0)
        g = data["g"][escaped]
        rows["nonpositive g"] = (np.sum(g <= 0), 0)
        for key, power in (("g4", 4), ("temperature_ratio", 1)):
            error = abs(data[key][escaped] / g**power - 1)
            rows[key + " relative error"] = (error.max(initial=0), 1e-12)
        event = identity["event"]
        if identity["model"] == "static" or (identity["model"] == "zamo" and event["a"] == 0):
            # Static observers measure g = 1/sqrt(-g_tt) for every sky direction.
            r = event["r"]
            sigma = r**2 + (event["a"] * cos(event["theta"]))**2
            delta = delta_at(event["M"], event["a"], r, event.get("charge", 0))
            expected = sqrt(sigma / (delta - (event["a"] * sin(event["theta"]))**2))
            rows["static frequency"] = (abs(g / expected - 1).max(initial=0), 1e-12)
        return rows, counts


def report(path, archives=()):
    rows = validate()
    lines = [
        "# Moving-observer validation",
        "",
        "Fast fixtures and any explicitly supplied field archives.",
        "",
        "| Check | Worst error or count | Limit | Result |",
        "|---|---:|---:|---|",
    ]
    for archive in archives:
        checks, counts = validate_archive(archive)
        rows.update({f"{archive} {key}": value for key, value in checks.items()})
        lines.insert(
            2,
            f"{archive} has {counts['escaped']} escaped, {counts['captured']} captured, {counts['critical']} critical and {counts['unresolved']} unresolved rays.",
        )
    for name, (value, limit) in rows.items():
        status = "PASS" if value <= limit else "FAIL"
        lines.append(f"| {name} | {value:.6g} | {limit:g} | {status} |")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return all(value <= limit for value, limit in rows.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="*")
    parser.add_argument("--output", type=Path, default=Path("reports/observer_validation.md"))
    args = parser.parse_args()
    raise SystemExit(0 if report(args.output, args.archives) else 1)
