"""Frozen UVFITS catalog and independent manufactured random-group controls."""
from dataclasses import replace
from datetime import date
import hashlib

import numpy as np
import pytest
from astropy.io import fits

from simularity.instruments.eht import polar_catalog as cat
from simularity.instruments.eht.polar_uvfits import inspect_metadata, load_product


def test_products_frozen_and_partitioned():
    assert len(cat.PRODUCTS) == 24
    assert len({p.sha256 for p in cat.PRODUCTS}) == 24
    assert sum(p.bytes for p in cat.PRODUCTS) == 12_571_200
    assert sum(p.group_count for p in cat.PRODUCTS) == 140_984
    assert {r: {p.session for p in cat.products(role=r)} for r in ("train", "validation", "heldout")} == {
        "train": {"095", "101"}, "validation": {"096"}, "heldout": {"100"}}
    for p in cat.PRODUCTS:
        assert p.role in ("train", "validation", "heldout")
        assert p.self_calibrated_to_i == (p.stage == "hops_selfcal")
        assert p.intrinsic_v_assumed_zero == (p.stage == "casa")
        assert len(p.sha256) == 64 and cat.REVISION in p.url
        assert p.frequency_hz == {
            ("casa", "lo"): 226191789062.5, ("casa", "hi"): 228191789062.5,
            ("hops", "lo"): 227070703125.0, ("hops", "hi"): 229070703125.0,
        }[("casa" if p.stage == "casa" else "hops", p.band)]
    assert len(cat.products(role="train", stage="hops_almarot", band="lo")) == 2
    with pytest.raises(ValueError, match="role"):
        cat.products(role="all")
    with pytest.raises(ValueError, match="stage"):
        cat.products(role="train", stage="pooled")
    with pytest.raises(ValueError, match="band"):
        cat.products(role="train", band="all")


def fixture(tmp_path, *, stage="hops_almarot", mutate=None):
    source = next(p for p in cat.products(role="train", stage=stage, band="lo") if p.session == "095")
    f = source.frequency_hz
    t0 = (date.fromisoformat(source.date_obs) - date(1858, 11, 17)).days + 2400000.5
    # Distinct complex hands, one flagged by zero and one by negative weight.
    hands = np.array([[[1, 2, 3], [4, 5, 0], [6, 7, 8], [9, 10, -1]],
                      [[11, 12, 13], [14, 15, 16], [17, 18, 19], [20, 21, 22]]], dtype=np.float32)
    raw_parameters = np.array([[1.5e9, -2.5e9, 3e8, 258, t0, .12345, 10, .1, .2],
                               [-1.5e8, 4.5e9, -2e8, 515, t0, 1.12345, 0, .3, .4]], dtype=np.float32)
    group = fits.GroupData(hands.reshape(2, 1, 1, 1, 1, 4, 3), bitpix=-32,
                           parnames=["UU---SIN", "VV---SIN", "WW---SIN", "BASELINE", "DATE", "DATE", "INTTIM", "TAU1", "TAU2"],
                           pardata=raw_parameters.T)
    prim = fits.GroupsHDU(group)
    prim.header.update({"OBJECT": "M87", "DATE-OBS": source.date_obs, "BUNIT": "JY",
                        "CTYPE2": "COMPLEX", "CRVAL2": 1., "CRPIX2": 1., "CDELT2": 1.,
                        "CTYPE3": "STOKES", "CRVAL3": -1., "CRPIX3": 1., "CDELT3": -1.,
                        "CTYPE4": "FREQ", "CRVAL4": f, "CRPIX4": 1., "CDELT4": 1_856_000_000.,
                        "CTYPE6": "RA", "CTYPE7": "DEC", "PSCAL1": 1/f, "PSCAL2": 1/f, "PSCAL3": 1/f})
    names = {"hops_almarot": ["AA", "AP", "AZ", "JC", "LM", "PV", "SM"],
             "hops_selfcal": ["AA", "AP", "AZ", "LM", "PV", "SM"],
             "casa": ["AA", "AP", "AZ", "JC", "LM", "PV", "SM", "SP", "SR"]}[stage]
    an = fits.BinTableHDU.from_columns([fits.Column(name="ANNAME", format="8A", array=names),
                                       fits.Column(name="NOSTA", format="1J", array=np.arange(1, len(names)+1))], name="AIPS AN")
    an.header["FREQ"] = f
    an.header["FREQID"] = 1
    fq = fits.BinTableHDU.from_columns([fits.Column(name=name, format=fmt, array=[v]) for name, fmt, v in [
        ("FRQSEL", "1J", 1), ("IF FREQ", "1D", 0.), ("CH WIDTH", "1E", 1_856_000_000.),
        ("TOTAL BANDWIDTH", "1E", 1_856_000_000.), ("SIDEBAND", "1J", 1)]], name="AIPS FQ")
    if mutate:
        mutate(prim, an, fq, raw_parameters, hands)
    path = tmp_path / "fixture.uvfits"
    fits.HDUList([prim, an, fq]).writeto(path)
    # Write the actual FITS data bytes explicitly to avoid the writer/reader
    # sharing a scaling convention. Astropy builds only the schema here.
    with fits.open(path) as hdus:
        offset = hdus[0].fileinfo()["datLoc"]
    raw = path.read_bytes()
    groups = np.column_stack((raw_parameters, hands.reshape(2, 12))).astype(">f4").tobytes()
    raw = raw[:offset] + groups + raw[offset+len(groups):]
    path.write_bytes(raw)
    product = replace(source, path=path.name, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(), group_count=2)
    return product, raw_parameters, hands


@pytest.mark.parametrize("stage", ["hops_almarot", "hops_selfcal", "casa"])
def test_strict_native_groups(tmp_path, stage):
    p, params, hands = fixture(tmp_path, stage=stage)
    meta = inspect_metadata(p, tmp_path)
    assert meta.correlation_order == ("RR", "LL", "RL", "LR")
    t = load_product(p, tmp_path, expected_role="train")
    assert len(t) == 2
    np.testing.assert_allclose(t.uvw_lambda, params[:, :3], rtol=1e-12, atol=1e-6)
    np.testing.assert_array_equal(t.correlations_jy, hands[..., 0] + 1j*hands[..., 1])
    np.testing.assert_array_equal(t.weights, hands[..., 2])
    np.testing.assert_array_equal(t.usable, hands[..., 2] > 0)
    assert t.station_1.tolist() == ["AA", "AP"] and t.station_2.tolist() == ["AP", "AZ"]
    np.testing.assert_array_equal(t.integration_s, [10, 0])
    np.testing.assert_allclose(t.mjd, params[:, 4].astype(float)-2400000.5+params[:, 5], rtol=0, atol=1e-10)
    assert t.mjd[1] > t.mjd[0]+.99
    # Refuse split misuse before file access.
    with pytest.raises(ValueError, match="role"):
        load_product(p, tmp_path / "absent", expected_role="heldout")
    path = tmp_path / p.path
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError, match="checksum/size"):
        inspect_metadata(p, tmp_path)


@pytest.mark.parametrize("mutate,pattern", [
    (lambda h,a,f,p,c: h.header.__setitem__("CRVAL3", -3), "CRVAL3"),
    (lambda h,a,f,p,c: h.header.__setitem__("CRVAL4", 230e9), "CRVAL4"),
    (lambda h,a,f,p,c: h.header.__setitem__("PSCAL1", 1.0), "parameter scaling"),
    (lambda h,a,f,p,c: a.data["NOSTA"].__setitem__(0, 2), "antenna map"),
    (lambda h,a,f,p,c: f.data["IF FREQ"].__setitem__(0, 1.0), "frequency table"),
    (lambda h,a,f,p,c: p.__setitem__((0,3), 257), "autocorrelation"),
    (lambda h,a,f,p,c: p.__setitem__((0,3), 270), "unknown"),
    (lambda h,a,f,p,c: c.__setitem__((0,1,0), np.nan), "nonfinite"),
])
def test_reject_bad_uvfits_even_with_matching_hash(tmp_path, mutate, pattern):
    p, _, _ = fixture(tmp_path, mutate=mutate)
    with pytest.raises(ValueError, match=pattern):
        load_product(p, tmp_path, expected_role="train")
