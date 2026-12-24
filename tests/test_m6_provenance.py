"""M6.2 provenance metadata tests (offline; no archive access)."""

import hashlib

import pytest

from simularity.xmm import provenance


def test_pinned_products_complete():
    for product in ("SRSPEC", "BGSPEC", "SRCARF", "SP4RMF"):
        filename = provenance.product_filename(product)
        assert filename.startswith(f"P{provenance.OBS_ID}PN{provenance.EXPOSURE_ID}")
        assert provenance.SRCNUM in filename
        checksum = provenance.product_sha256(product)
        assert len(checksum) == 64
        int(checksum, 16)  # valid hex


def test_product_urls_target_pps_epn():
    for product in provenance.PRODUCTS:
        url = provenance.product_url(product)
        assert url.startswith("https://nxsa.esac.esa.int/")
        assert f"obsno={provenance.OBS_ID}" in url
        assert "level=PPS" in url
        assert "instname=PN" in url
        assert f"name={product}" in url


def test_unknown_product_rejected():
    with pytest.raises(ValueError, match="unknown product"):
        provenance.product_url("FOO")
    with pytest.raises(ValueError, match="unknown product"):
        provenance.product_filename("FOO")
    with pytest.raises(ValueError, match="unknown product"):
        provenance.product_sha256("FOO")


def test_sha256_file_and_verify(tmp_path):
    payload = b"simularity m6 provenance test vector"
    path = tmp_path / "vector.bin"
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    assert provenance.sha256_file(path) == digest
    original = provenance.PRODUCTS["SRSPEC"]
    try:
        provenance.PRODUCTS["SRSPEC"] = (original[0], digest)
        assert provenance.verify_product("SRSPEC", path) is True
        provenance.PRODUCTS["SRSPEC"] = (original[0], "0" * 64)
        assert provenance.verify_product("SRSPEC", path) is False
    finally:
        provenance.PRODUCTS["SRSPEC"] = original


def test_metadata_record():
    record = provenance.metadata()
    assert record["obs_id"] == "0029740101"
    assert record["redshift"] == pytest.approx(0.00775)
    assert record["mode"] == "PrimeSmallWindow"
    assert record["exposure_s"] > 0.0
    assert set(record["products"]) == {"SRSPEC", "BGSPEC", "SRCARF", "SP4RMF"}
    for product in record["products"].values():
        assert {"filename", "sha256", "url"} <= set(product)
