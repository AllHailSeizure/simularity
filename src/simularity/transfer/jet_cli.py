"""Render a paraboloidal radio jet to a portable volumetric NPZ.

Example (choose a different output path for each observing frequency)::

    python -m simularity.transfer.jet_cli --size 128 --freq-ghz 43 \
        --fov-m 200 --r-max 300 --output jet-43/fields.npz
"""

from __future__ import annotations

import argparse
from pathlib import Path

from simularity.ks.geometry import Geometry
from simularity.transfer.backend import BACKENDS
from simularity.transfer.integrator import DEFAULT_ATOL, DEFAULT_RTOL, DEFAULT_TAU_CUT
from simularity.transfer.jet import JetRenderConfig, ParabolicJetPlasma, save_jet_archive
from simularity.transfer.units import M87_DISTANCE_CM, M87_INCLINATION_DEG, M87_MASS_MSUN, PARSEC_CM


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, required=True, help="square render resolution")
    parser.add_argument("--freq-ghz", type=float, required=True, help="observing frequency, e.g. 43, 86, or 230")
    parser.add_argument("--output", type=Path, required=True, help="new archive path")
    parser.add_argument("--fov-m", type=float, default=200.0, help="impact-parameter window in gravitational radii")
    parser.add_argument("--camera-radius", type=float, default=2000.0, help="observer radius in gravitational radii")
    parser.add_argument("--spin", type=float, default=0.94, help="signed a/M; zero is the non-rotating control")
    parser.add_argument("--inclination-deg", type=float, default=M87_INCLINATION_DEG)
    parser.add_argument("--mass-msun", type=float, default=M87_MASS_MSUN)
    parser.add_argument("--distance-pc", type=float, default=M87_DISTANCE_CM / PARSEC_CM)
    parser.add_argument("--r-max", type=float, default=300.0)
    parser.add_argument("--z-min", type=float, default=6.0)
    parser.add_argument("--r-ref", type=float, default=10.0)
    parser.add_argument("--n-e0", type=float, default=1.0e3)
    parser.add_argument("--n-index", type=float, default=1.5)
    parser.add_argument("--theta-e0", type=float, default=20.0)
    parser.add_argument("--theta-index", type=float, default=0.5)
    parser.add_argument("--b0", type=float, default=30.0)
    parser.add_argument("--field-rotation-fraction", type=float, default=0.5)
    parser.add_argument("--parallel-beta", type=float, default=0.4)
    parser.add_argument("--sheath-inner-flux", type=float, default=0.45)
    parser.add_argument("--kappa", type=float, default=3.5)
    parser.add_argument("--tau-cut", type=float, default=DEFAULT_TAU_CUT)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--n-sub", type=int, default=4, help="transfer quadrature subdivisions per accepted geodesic step")
    parser.add_argument("--backend", choices=BACKENDS)
    args = vars(parser.parse_args(argv))
    output = args.pop("output")
    freq_hz = args.pop("freq_ghz") * 1.0e9
    spin = args.pop("spin")
    names = (
        "r_max", "z_min", "r_ref", "n_e0", "n_index", "theta_e0", "theta_index",
        "b0", "field_rotation_fraction", "parallel_beta", "sheath_inner_flux",
    )
    try:
        plasma = ParabolicJetPlasma(Geometry(1.0, spin), **{key: args.pop(key) for key in names})
        config = JetRenderConfig(freq_hz=freq_hz, plasma=plasma, **args)
        result = save_jet_archive(config, output)
    except (ValueError, OSError, ImportError, RuntimeError, ArithmeticError) as exc:
        parser.error(str(exc))
    print(f"{config.freq_hz / 1e9:g} GHz: flux {result.image.flux_jy:.6g} Jy; wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
