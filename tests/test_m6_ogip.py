"""M6.2 OGIP decoder tests on the committed synthetic fixture."""

import json
from pathlib import Path

import numpy as np
import pytest

from simularity.xmm.ogip import read_arf, read_pha, read_rmf

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "m6"


@pytest.fixture(scope="module")
def fixture_rmf():
    return read_rmf(FIXTURE_DIR / "fixture_rmf.fits")


@pytest.fixture(scope="module")
def fixture_arf():
    return read_arf(FIXTURE_DIR / "fixture_arf.fits")


def test_truth_file_consistent_with_generator():
    truth = json.loads((FIXTURE_DIR / "fixture_truth.json").read_text())
    assert truth["n_rows"] == 60
    assert truth["n_channels"] == 80
    assert 0.0 < truth["k_cont"] and 1.0 < truth["gamma"] < 3.0


def test_read_pha_header_scales():
    pha = read_pha(FIXTURE_DIR / "fixture_src.pha")
    assert pha.counts.shape == (80,)
    assert pha.counts.sum() > 0
    assert np.all(pha.backscal == 100.0)
    assert np.all(pha.areascal == 1.0)
    assert pha.exposure == pytest.approx(5000.0)
    assert pha.poisson is True
    assert np.flatnonzero(pha.quality != 0).tolist() == [2, 76]
    assert np.count_nonzero(pha.good) == 78


def test_read_pha_column_scales_match_header_variant():
    header = read_pha(FIXTURE_DIR / "fixture_src.pha")
    column = read_pha(FIXTURE_DIR / "fixture_src_colscal.pha")
    assert np.array_equal(header.counts, column.counts)
    assert np.allclose(header.backscal, column.backscal)
    assert np.allclose(header.areascal, column.areascal)


def test_read_pha_defaults_when_optional_columns_missing(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    channel = np.arange(1, 5, dtype=np.int16)
    counts = np.array([3, 1, 4, 1], dtype=np.int32)
    columns = fits.ColDefs(
        [
            fits.Column(name="CHANNEL", format="I", array=channel),
            fits.Column(name="COUNTS", format="J", array=counts),
        ]
    )
    hdu = fits.BinTableHDU.from_columns(columns, name="SPECTRUM")
    hdu.header["EXPOSURE"] = 100.0
    path = tmp_path / "minimal.pha"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    pha = read_pha(path)
    assert np.array_equal(pha.quality, np.zeros(4))
    assert np.array_equal(pha.grouping, np.zeros(4))
    assert np.all(pha.backscal == 1.0)
    assert np.all(pha.areascal == 1.0)


def test_read_pha_rejects_rate(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    columns = fits.ColDefs(
        [
            fits.Column(name="CHANNEL", format="I", array=np.arange(1, 3, dtype=np.int16)),
            fits.Column(name="RATE", format="E", array=np.array([0.1, 0.2], dtype=np.float32)),
        ]
    )
    hdu = fits.BinTableHDU.from_columns(columns, name="SPECTRUM")
    hdu.header["EXPOSURE"] = 100.0
    path = tmp_path / "rate.pha"
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    with pytest.raises(ValueError, match="RATE"):
        read_pha(path)


def test_read_arf(fixture_arf):
    assert fixture_arf.specresp.shape == (60,)
    assert np.all(fixture_arf.specresp > 0.0)
    assert fixture_arf.energy_edges.shape == (61,)
    assert np.all(np.diff(fixture_arf.energy_edges) > 0.0)
    assert np.max(fixture_arf.specresp) == pytest.approx(487.58, rel=1e-3)


def test_read_rmf_one_based_tlmin4(fixture_rmf):
    assert fixture_rmf.f_chan_offset == 1
    assert fixture_rmf.energ_lo.shape == (60,)
    assert fixture_rmf.n_channels == 80
    dense = fixture_rmf.to_dense()
    assert dense.shape == (80, 60)
    # Generator normalized every row to unit sum.
    assert np.allclose(dense.sum(axis=0), 1.0, atol=1e-5)


def test_rmf_row_slices_cover_variable_lengths(fixture_rmf):
    widths = []
    for row in range(fixture_rmf.energ_lo.size):
        slices = fixture_rmf.row_slices(row)
        assert len(slices) == 1
        first, width, values = slices[0]
        assert 0 <= first < 80
        assert 1 <= width <= 80
        assert first + width <= 80
        assert values.shape == (width,)
        widths.append(width)
    # Variable-length rows: not all rows span the same channels.
    assert len(set(widths)) > 3


def test_rmf_zero_based_tlmin4_equivalent(fixture_rmf, tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    source = FIXTURE_DIR / "fixture_rmf.fits"
    target = tmp_path / "fixture_rmf_0based.fits"
    with fits.open(source) as hdul:
        matrix = hdul["MATRIX"]
        matrix.header["TLMIN4"] = 0
        f_chan = matrix.data["F_CHAN"]
        for row in range(f_chan.shape[0]):
            f_chan[row] = np.asarray(f_chan[row]) - 1
        hdul.writeto(target)
    zero_based = read_rmf(target)
    assert zero_based.f_chan_offset == 0
    assert np.allclose(zero_based.to_dense(), fixture_rmf.to_dense(), rtol=0.0, atol=1e-12)


def test_read_rmf_requires_extensions(tmp_path):
    fits = pytest.importorskip("astropy.io.fits")
    path = tmp_path / "empty.fits"
    fits.HDUList([fits.PrimaryHDU()]).writeto(path)
    with pytest.raises(ValueError, match="MATRIX and EBOUNDS"):
        read_rmf(path)
