"""Pinned observations and release-specific station/time controls."""
from dataclasses import replace
from datetime import datetime, timezone
import hashlib

import pytest

from simularity.instruments.eht import catalog
from simularity.instruments.eht.closure import baseline_lookup
from simularity.instruments.eht.data import read_visibility_csv
from simularity.instruments.eht.diagnostics import is_intra_site
from simularity.instruments.eht.provenance import product_sha256


HEADER = "#SRC:M87,DATE(MJD):58232,FREQ:227.071GHz\n"
COLUMNS = "#time(UTC),T1,T2,U(lambda),V(lambda),Iamp(Jy),Iphase(d),Isigma(Jy)\n"
ROWS = ("30.59027767,AA,AX,1,2,0.5,10,0.01\n"
        "30.59027767,MM,SW,3,4,0.2,-20,0.02\n"
        "30.59027767,MG,GL,5,6,0.1,30,0.03\n")


def fixture(tmp_path, rows=ROWS):
    path = tmp_path / "data.csv"
    path.write_text(HEADER + COLUMNS + rows, encoding="ascii")
    return path


def test_2018_rollover_raw_codes_and_sites(tmp_path):
    path = fixture(tmp_path)
    with pytest.raises(ValueError, match="unknown station"):
        read_visibility_csv(path)
    table = read_visibility_csv(path, release="2024-D01-01", session="115")
    a, b, c = table.records
    assert table.session == "115"
    assert table.mjd == 58232
    assert table.frequency_ghz == 227.071
    assert (a.raw_station_1, a.raw_station_2) == ("AA", "AX")
    assert (a.station_1, a.station_2) == ("AA", "AP")
    assert (b.station_1, b.station_2) == ("JC", "SM")
    assert (c.station_1, c.station_2) == ("AZ", "GL")
    assert is_intra_site(a) and is_intra_site(b) and not is_intra_site(c)
    assert abs((a.utc_datetime - datetime(2018, 4, 25, 6, 35, 25,
                                           tzinfo=timezone.utc)).total_seconds()) < 0.001
    reverse = baseline_lookup(table.records)[("AP", "AA")]
    assert reverse.raw_station_1 == "AX"
    assert reverse.utc_datetime == a.utc_datetime
    assert reverse.visibility == a.visibility.conjugate()


@pytest.mark.parametrize("row,pattern", [
    ("NaN,AA,AX,1,2,0.5,10,0.01\n", "elapsed hour"),
    ("30,AA,AX,1,2,0.5,10,0\n", "invalid amplitude"),
    ("30,AA,AX,1,2,-1,10,0.01\n", "invalid amplitude"),
    ("30,AA,AA,1,2,1,10,0.01\n", "autocorrelation"),
    (ROWS + "30.590277670,AX,AA,-1,-2,0.5,-10,0.01\n", "duplicate"),
])
def test_corrupt_rows_rejected(tmp_path, row, pattern):
    with pytest.raises(ValueError, match=pattern):
        read_visibility_csv(fixture(tmp_path, row), release="2024-D01-01")


def test_frozen_partitions_never_share_sessions():
    assert len(catalog.PRODUCTS) == 14
    sessions = [{(p.year, p.session) for p in catalog.products(role=role, primary_only=False)}
                for role in ("train", "validation", "heldout", "external")]
    assert sessions == [{(2017, "095"), (2017, "101")}, {(2017, "096")},
                        {(2017, "100")}, {(2018, "111"), (2018, "112"), (2018, "115")}]
    assert sum(len(s) for s in sessions) == len(set.union(*sessions))
    assert len(catalog.products(role="external")) == 3
    for p in catalog.PRODUCTS:
        assert len(p.sha256) == 64 and p.revision in p.url
        assert p.filename in p.url
        if p.session == "101":
            assert p.sha256 == product_sha256(p.band)
        if p.year == 2018:
            assert p.role == "external"
            assert p.primary == (p.pipeline == "hops")
            assert p.frequency_ghz == (227.071 if p.primary else 227.1)
    with pytest.raises(ValueError, match="unknown observation role"):
        catalog.products(role="all")


def test_frozen_loader_hash_and_header_gate(tmp_path):
    path = fixture(tmp_path)
    source = next(p for p in catalog.PRODUCTS if p.session == "115" and p.primary)
    frozen = replace(source, filename=path.name,
                     sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     bytes=path.stat().st_size, row_count=3)
    assert len(frozen.load(tmp_path)) == 3
    with pytest.raises(ValueError, match="header/count"):
        replace(frozen, mjd_anchor=58233).load(tmp_path)
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="checksum/size"):
        frozen.load(tmp_path)
