"""Generate the tiny synthetic OGIP fixture committed under ``tests/fixtures/m6``.

The fixture exercises the M6.2 decoder and forward-folding layer fully
offline: a 60-row / 80-channel RMF with variable-length ``MATRIX`` rows
and **1-based** ``TLMIN4``, a smooth ARF, and source/background PHA files
with header ``BACKSCAL`` (plus a per-channel-column variant). Source
counts are a Poisson draw (fixed seed) of an absorbed power law plus a
narrow Fe Kα core folded through the fixture response, so the M6.3 fit
tests can run injection-recovery against ``fixture_truth.json``.

Regenerate with::

    python3 scripts/make_xmm_fixture.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from astropy.io import fits

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "m6"

N_ROWS = 60
N_CHANNELS = 80
E_MIN_KEV = 0.2
E_MAX_KEV = 12.0
EXPOSURE_S = 5000.0
BACKSCAL_SRC = 100.0
BACKSCAL_BKG = 400.0
SEED = 20261223

TRUTH = {
    "gamma": 1.9,
    "k_cont": 1.5e-3,
    "n_h": 4.0e22,
    "line_energy_kev": 6.3508,
    "line_sigma_kev": 0.01,
    "k_narrow": 2.0e-4,
    "bkg_gamma": 2.4,
    "bkg_k_cont": 3.0e-4,
    "exposure_s": EXPOSURE_S,
    "backscal_src": BACKSCAL_SRC,
    "backscal_bkg": BACKSCAL_BKG,
    "seed": SEED,
    "n_rows": N_ROWS,
    "n_channels": N_CHANNELS,
}


def _log_grid(n: int, lo: float, hi: float) -> np.ndarray:
    return np.exp(np.linspace(np.log(lo), np.log(hi), n + 1))


def _photoelectric_sigma_cm2(energy_kev: np.ndarray) -> np.ndarray:
    """Same MM83 table as ``simularity.xmm.source`` (kept independent here)."""
    from simularity.xmm.source import photoelectric_sigma_cm2

    return photoelectric_sigma_cm2(energy_kev)


def make_rmf(path: Path) -> None:
    row_edges = _log_grid(N_ROWS, E_MIN_KEV, E_MAX_KEV)
    chan_edges = _log_grid(N_CHANNELS, E_MIN_KEV, E_MAX_KEV)
    chan_centres = 0.5 * (chan_edges[:-1] + chan_edges[1:])
    chan_widths = np.diff(chan_edges)

    e_min, e_max = row_edges[:-1], row_edges[1:]
    centres = 0.5 * (e_min + e_max)
    sigma = 0.06 + 0.01 * centres  # mild energy-dependent resolution
    n_grp = np.ones(N_ROWS, dtype=np.int16)
    f_chan = np.empty(N_ROWS, dtype=object)
    n_chan = np.empty(N_ROWS, dtype=object)
    matrix = np.empty(N_ROWS, dtype=object)
    for j in range(N_ROWS):
        response = np.exp(-0.5 * ((chan_centres - centres[j]) / sigma[j]) ** 2)
        response *= chan_widths
        response /= response.sum()  # unit row sum: conservation
        keep = np.flatnonzero(response > 1.0e-6)
        lo, hi = int(keep[0]), int(keep[-1])
        f_chan[j] = np.array([lo + 1], dtype=np.int32)  # 1-based (TLMIN4=1)
        n_chan[j] = np.array([hi - lo + 1], dtype=np.int32)
        matrix[j] = response[lo : hi + 1].astype(np.float32)

    matrix_cols = fits.ColDefs(
        [
            fits.Column(name="ENERG_LO", format="E", array=e_min.astype(np.float32), unit="keV"),
            fits.Column(name="ENERG_HI", format="E", array=e_max.astype(np.float32), unit="keV"),
            fits.Column(name="N_GRP", format="I", array=n_grp),
            fits.Column(name="F_CHAN", format="PJ()", array=f_chan),
            fits.Column(name="N_CHAN", format="PJ()", array=n_chan),
            fits.Column(name="MATRIX", format="PE()", array=matrix, unit="cm**2"),
        ]
    )
    matrix_hdu = fits.BinTableHDU.from_columns(matrix_cols, name="MATRIX")
    matrix_hdu.header["TLMIN4"] = (1, "First channel number (1-based)")
    matrix_hdu.header["DETCHANS"] = N_CHANNELS
    matrix_hdu.header["HDUCLASS"] = "OGIP"
    matrix_hdu.header["HDUCLAS1"] = "RESPONSE"
    matrix_hdu.header["HDUCLAS2"] = "RSP_MATRIX"

    ebounds_cols = fits.ColDefs(
        [
            fits.Column(
                name="CHANNEL",
                format="I",
                array=np.arange(1, N_CHANNELS + 1, dtype=np.int16),
            ),
            fits.Column(name="E_MIN", format="E", array=chan_edges[:-1].astype(np.float32), unit="keV"),
            fits.Column(name="E_MAX", format="E", array=chan_edges[1:].astype(np.float32), unit="keV"),
        ]
    )
    ebounds_hdu = fits.BinTableHDU.from_columns(ebounds_cols, name="EBOUNDS")
    fits.HDUList([fits.PrimaryHDU(), matrix_hdu, ebounds_hdu]).writeto(path, overwrite=True)


def make_arf(path: Path) -> None:
    row_edges = _log_grid(N_ROWS, E_MIN_KEV, E_MAX_KEV)
    centres = 0.5 * (row_edges[:-1] + row_edges[1:])
    specresp = 420.0 * (centres / 2.0) ** 0.3 / (1.0 + (centres / 8.0) ** 4)
    cols = fits.ColDefs(
        [
            fits.Column(name="ENERG_LO", format="E", array=row_edges[:-1].astype(np.float32), unit="keV"),
            fits.Column(name="ENERG_HI", format="E", array=row_edges[1:].astype(np.float32), unit="keV"),
            fits.Column(name="SPECRESP", format="E", array=specresp.astype(np.float32), unit="cm**2"),
        ]
    )
    hdu = fits.BinTableHDU.from_columns(cols, name="SPECRESP")
    hdu.header["HDUCLASS"] = "OGIP"
    hdu.header["HDUCLAS1"] = "RESPONSE"
    hdu.header["HDUCLAS2"] = "SPECRESP"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def _folded_counts(
    row_edges: np.ndarray,
    chan_edges: np.ndarray,
    dense_rmf: np.ndarray,
    specresp: np.ndarray,
    photon_flux: np.ndarray,
    exposure: float,
) -> np.ndarray:
    """Independent fixture-side fold: ``T × Σ_j R_ij A_j N_j``."""
    return exposure * dense_rmf @ (specresp * photon_flux)


def _dense_rmf() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row_edges = _log_grid(N_ROWS, E_MIN_KEV, E_MAX_KEV)
    chan_edges = _log_grid(N_CHANNELS, E_MIN_KEV, E_MAX_KEV)
    chan_centres = 0.5 * (chan_edges[:-1] + chan_edges[1:])
    chan_widths = np.diff(chan_edges)
    centres = 0.5 * (row_edges[:-1] + row_edges[1:])
    sigma = 0.06 + 0.01 * centres
    dense = np.empty((N_CHANNELS, N_ROWS))
    for j in range(N_ROWS):
        response = np.exp(-0.5 * ((chan_centres - centres[j]) / sigma[j]) ** 2)
        response *= chan_widths
        dense[:, j] = response / response.sum()
    return row_edges, chan_edges, dense


def make_pha(path: Path, *, with_column_scales: bool = False) -> None:
    from simularity.xmm.source import gaussian_line_binned, power_law_binned

    row_edges, chan_edges, dense = _dense_rmf()
    rng = np.random.default_rng(SEED)

    arf_edges = row_edges
    centres = 0.5 * (arf_edges[:-1] + arf_edges[1:])
    specresp = 420.0 * (centres / 2.0) ** 0.3 / (1.0 + (centres / 8.0) ** 4)

    sigma_pe = _photoelectric_sigma_cm2(centres)
    transmission = np.exp(-TRUTH["n_h"] * sigma_pe)
    continuum = power_law_binned(arf_edges, TRUTH["gamma"], TRUTH["k_cont"]) * transmission
    line = gaussian_line_binned(
        arf_edges, TRUTH["line_energy_kev"], TRUTH["line_sigma_kev"], TRUTH["k_narrow"]
    ) * transmission
    src_model = _folded_counts(
        row_edges, chan_edges, dense, specresp, continuum + line, EXPOSURE_S
    )
    bkg_model = _folded_counts(
        row_edges,
        chan_edges,
        dense,
        specresp,
        power_law_binned(arf_edges, TRUTH["bkg_gamma"], TRUTH["bkg_k_cont"]),
        EXPOSURE_S,
    )

    src_counts = rng.poisson(src_model).astype(np.int32)
    bkg_counts = rng.poisson(bkg_model * (BACKSCAL_BKG / BACKSCAL_SRC)).astype(np.int32)

    quality = np.zeros(N_CHANNELS, dtype=np.int16)
    quality[[2, 76]] = 1  # two bad channels exercise the QUALITY path
    grouping = np.zeros(N_CHANNELS, dtype=np.int16)
    channel = np.arange(1, N_CHANNELS + 1, dtype=np.int16)

    def write(name: Path, counts: np.ndarray, backscal, areascal) -> None:
        columns = [
            fits.Column(name="CHANNEL", format="I", array=channel),
            fits.Column(name="COUNTS", format="J", array=counts, unit="count"),
            fits.Column(name="QUALITY", format="I", array=quality),
            fits.Column(name="GROUPING", format="I", array=grouping),
        ]
        if with_column_scales:
            columns.append(
                fits.Column(
                    name="BACKSCAL",
                    format="E",
                    array=np.full(N_CHANNELS, backscal, dtype=np.float32),
                )
            )
            columns.append(
                fits.Column(
                    name="AREASCAL",
                    format="E",
                    array=np.full(N_CHANNELS, areascal, dtype=np.float32),
                )
            )
        hdu = fits.BinTableHDU.from_columns(fits.ColDefs(columns), name="SPECTRUM")
        hdu.header["HDUCLASS"] = "OGIP"
        hdu.header["HDUCLAS1"] = "SPECTRUM"
        hdu.header["POISSERR"] = True
        hdu.header["DETCHANS"] = N_CHANNELS
        hdu.header["TLMIN1"] = 1
        hdu.header["EXPOSURE"] = EXPOSURE_S
        if not with_column_scales:
            hdu.header["BACKSCAL"] = backscal
            hdu.header["AREASCAL"] = areascal
        fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(name, overwrite=True)

    write(path, src_counts, BACKSCAL_SRC, 1.0)
    bkg_path = path.with_name(path.name.replace("src", "bkg"))
    write(bkg_path, bkg_counts, BACKSCAL_BKG, 1.0)


def main() -> int:
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    make_rmf(FIXTURE_DIR / "fixture_rmf.fits")
    make_arf(FIXTURE_DIR / "fixture_arf.fits")
    make_pha(FIXTURE_DIR / "fixture_src.pha")
    make_pha(FIXTURE_DIR / "fixture_src_colscal.pha", with_column_scales=True)
    (FIXTURE_DIR / "fixture_truth.json").write_text(json.dumps(TRUTH, indent=2) + "\n")
    print(f"Fixture written to {FIXTURE_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
