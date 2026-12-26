"""Offline star-catalog schema, lookup, bright-star, and merge tests."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from simularity.sky.gaia import bright_subset_adql, parse_gaia_csv
from simularity.sky.hipparcos import parse_hipparcos_file
from simularity.sky.merge import count_duplicate_positions, merge_hipparcos_gaia
from simularity.sky.photometry import (
    ballesteros_teff,
    flux_from_magnitude,
    gaia_bp_rp_to_b_v,
    gaia_g_to_johnson_v,
)
from simularity.sky.provenance import (
    GAIA_CITATION,
    GAIA_CREDIT,
    HIPPARCOS_CITATION,
    HIPPARCOS_CREDIT,
    HIPPARCOS_SHA256,
    gaia_metadata,
    hipparcos_metadata,
    merged_metadata,
    sha256_file,
    verify_hipparcos_raw,
)
from simularity.sky.schema import (
    SOURCE_GAIA,
    SOURCE_HIPPARCOS,
    StarCatalog,
    empty_stars,
)

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures" / "sky"
HIP_FIXTURE = FIXTURE_DIR / "hip_main_bright.dat"
GAIA_FIXTURE = FIXTURE_DIR / "gaia_dr3_bright.csv"
BRIGHT_META = FIXTURE_DIR / "bright_stars.json"

# Solar B-V = 0.65 in Ballesteros (2012) recovers ~5772 K.
SOLAR_BV = 0.65
SOLAR_TEFF_K = 5772.0


def _bright_fixture_catalog() -> StarCatalog:
    return parse_hipparcos_file(HIP_FIXTURE)


def test_schema_binary_round_trip(tmp_path):
    stars = empty_stars(3)
    stars["ra_deg"] = [10.0, 20.0, 30.0]
    stars["dec_deg"] = [-5.0, 0.0, 45.0]
    stars["mag"] = [1.0, 2.5, 8.0]
    stars["flux"] = flux_from_magnitude(stars["mag"])
    stars["b_v"] = [0.0, 0.65, 1.5]
    stars["t_eff_k"] = ballesteros_teff(stars["b_v"])
    stars["source_id"] = [1, 2, 3]
    stars["hip_id"] = [1, 2, 3]
    stars["source"] = SOURCE_HIPPARCOS
    catalog = StarCatalog(stars, {"catalog": "synthetic"})
    path = tmp_path / "roundtrip.skybin"
    catalog.save(path)
    loaded = StarCatalog.load(path)
    assert len(loaded) == 3
    for name in ("ra_deg", "dec_deg", "flux", "t_eff_k", "b_v", "mag", "g_mag", "source_id", "hip_id", "source"):
        np.testing.assert_array_equal(loaded.stars[name], catalog.stars[name])
    assert path.read_bytes()[:8] == b"SIMSKY01"
    assert path.suffix != ".npz"


def test_spatial_index_cone_box_and_nearest():
    stars = empty_stars(4)
    stars["ra_deg"] = [0.0, 0.1, 10.0, 359.95]
    stars["dec_deg"] = [0.0, 0.0, 20.0, 0.0]
    stars["mag"] = [5.0, 6.0, 7.0, 8.0]
    stars["flux"] = flux_from_magnitude(stars["mag"])
    catalog = StarCatalog(stars)
    cone = catalog.cone_search(0.0, 0.0, 0.2)
    assert set(cone.tolist()) == {0, 1, 3}
    box = catalog.box_search(359.9, 0.15, -1.0, 1.0)
    assert set(box.tolist()) == {0, 1, 3}
    high_ra = catalog.box_search(350.0, 360.0, -1.0, 1.0)
    assert set(high_ra.tolist()) == {3}
    full_sky = catalog.box_search(0.0, 360.0, -90.0, 90.0)
    assert set(full_sky.tolist()) == {0, 1, 2, 3}
    unnormalized_wrap = catalog.box_search(-10.0, 10.0, -1.0, 1.0)
    assert set(unnormalized_wrap.tolist()) == {0, 1, 3}
    shifted_wrap = catalog.box_search(350.0, 370.0, -1.0, 1.0)
    assert set(shifted_wrap.tolist()) == {0, 1, 3}
    index, separation = catalog.nearest(10.0, 20.0)
    assert index == 2
    assert separation == pytest.approx(0.0, abs=1e-12)
    index, separation = catalog.nearest(0.05, 0.0)
    assert index in {0, 1}
    assert separation < 0.06


def test_bright_star_fixture_coordinates_magnitudes_and_teff():
    catalog = _bright_fixture_catalog()
    expected = json.loads(BRIGHT_META.read_text(encoding="utf-8"))["stars"]
    by_hip = {int(hip): i for i, hip in enumerate(catalog.stars["hip_id"])}
    teff_ranges = {
        "Sirius": (9000.0, 11000.0),
        "Vega": (9000.0, 11000.0),
        "Betelgeuse": (3500.0, 4200.0),
        "Polaris": (5400.0, 6400.0),
    }
    for name, record in expected.items():
        index = by_hip[record["hip"]]
        assert catalog.ra_deg[index] == pytest.approx(record["ra_deg"], abs=1e-8)
        assert catalog.dec_deg[index] == pytest.approx(record["dec_deg"], abs=1e-8)
        assert catalog.mag[index] == pytest.approx(record["vmag"], abs=1e-5)
        assert catalog.b_v[index] == pytest.approx(record["b_v"], abs=1e-5)
        assert catalog.flux[index] == pytest.approx(
            float(flux_from_magnitude(record["vmag"])), rel=1e-6
        )
        teff = float(catalog.t_eff_k[index])
        lo, hi = teff_ranges[name]
        assert lo <= teff <= hi
        nearest, separation = catalog.nearest(record["ra_deg"], record["dec_deg"])
        assert nearest == index
        assert separation == pytest.approx(0.0, abs=1e-10)


def test_ballesteros_solar_anchor():
    teff = float(ballesteros_teff(SOLAR_BV))
    assert teff == pytest.approx(SOLAR_TEFF_K, abs=80.0)


def test_gaia_colour_transforms_reject_out_of_range_bp_rp():
    g_mag = np.array([8.0, 8.0, 8.0, 8.0])
    bp_rp = np.array([-3.0, 6.0, 4.5, 0.65])
    v_mag = gaia_g_to_johnson_v(g_mag, bp_rp)
    b_v = gaia_bp_rp_to_b_v(bp_rp)
    # Out-of-range G-V colours keep G as the V proxy.
    assert v_mag[0] == pytest.approx(8.0)
    assert v_mag[1] == pytest.approx(8.0)
    # 4.5 is inside G-V but outside G-B / B-V.
    assert v_mag[2] != pytest.approx(8.0)
    assert np.isnan(b_v[0]) and np.isnan(b_v[1]) and np.isnan(b_v[2])
    assert np.isfinite(b_v[3])
    assert np.isfinite(v_mag[3])

    csv_text = (
        "source_id,ra,dec,phot_g_mean_mag,bp_rp,hip_id\n"
        "20001,10.0,20.0,8.0,-3.0,\n"
        "20002,11.0,21.0,8.0,6.0,\n"
    )
    catalog = parse_gaia_csv(csv_text)
    assert len(catalog) == 2
    np.testing.assert_allclose(catalog.mag, [8.0, 8.0])
    assert np.all(np.isnan(catalog.b_v))
    assert np.all(np.isnan(catalog.t_eff_k))
    np.testing.assert_allclose(catalog.flux, flux_from_magnitude([8.0, 8.0]))


def test_merge_keeps_hipparcos_bright_end_and_deduplicates():
    hip = _bright_fixture_catalog()
    gaia = parse_gaia_csv(GAIA_FIXTURE)
    merged = merge_hipparcos_gaia(hip, gaia, bright_limit=3.0, match_radius_arcsec=2.0)

    hip_by_id = {int(hip_id): i for i, hip_id in enumerate(hip.stars["hip_id"])}
    merged_hips = [int(h) for h in merged.stars["hip_id"] if int(h) > 0]
    for hip_id in (32349, 91262, 27989, 11767):
        assert merged_hips.count(hip_id) == 1
        src = hip_by_id[hip_id]
        matches = np.flatnonzero(merged.stars["hip_id"] == hip_id)
        assert matches.size == 1
        dst = int(matches[0])
        assert merged.stars["source"][dst] == SOURCE_HIPPARCOS
        assert merged.ra_deg[dst] == pytest.approx(hip.ra_deg[src], abs=0.0)
        assert merged.dec_deg[dst] == pytest.approx(hip.dec_deg[src], abs=0.0)
        assert merged.flux[dst] == pytest.approx(hip.flux[src], abs=0.0)
        assert merged.mag[dst] == pytest.approx(hip.mag[src], abs=0.0)

    # Saturated Gaia duplicates of Sirius/Polaris are absent.
    assert 10001 not in set(int(s) for s in merged.stars["source_id"])
    assert 10004 not in set(int(s) for s in merged.stars["source_id"])
    assert 10005 not in set(int(s) for s in merged.stars["source_id"])
    # G=2.5 with BP-RP=2 converts to V>3, but the Gaia cutoff uses native G.
    assert 10006 not in set(int(s) for s in merged.stars["source_id"])
    gaia_row = gaia.subset(gaia.stars["source_id"] == 10006)
    assert float(gaia_row.g_mag[0]) == pytest.approx(2.5)
    assert float(gaia_row.mag[0]) > 3.0

    # HIP 1 is faint, so the Gaia counterpart replaces it; the Gaia-only
    # star is added.
    hip1 = np.flatnonzero(merged.stars["hip_id"] == 1)
    assert hip1.size == 1
    assert merged.stars["source"][int(hip1[0])] == SOURCE_GAIA
    assert 10003 in set(int(s) for s in merged.stars["source_id"])
    assert count_duplicate_positions(merged, match_radius_arcsec=2.0) == 0
    bright = merged.subset(merged.mag < 3.0)
    assert set(int(h) for h in bright.stars["hip_id"]) == {32349, 91262, 27989, 11767}

    gaia.provenance["g_max"] = 10.0
    labeled = merge_hipparcos_gaia(hip, gaia, bright_limit=3.0, match_radius_arcsec=2.0)
    assert labeled.provenance["optional"]["g_max"] == pytest.approx(10.0)
    overridden = merge_hipparcos_gaia(
        hip, gaia, bright_limit=3.0, match_radius_arcsec=2.0, g_max=11.0
    )
    assert overridden.provenance["optional"]["g_max"] == pytest.approx(11.0)


def test_provenance_and_citation_metadata():
    hip = hipparcos_metadata()
    gaia = gaia_metadata()
    merged = merged_metadata()
    assert hip["agency"] == "ESA"
    assert hip["mission"] == "Hipparcos"
    assert "Hipparcos" in HIPPARCOS_CITATION
    assert "ESA" in HIPPARCOS_CREDIT
    assert hip["citation"] == HIPPARCOS_CITATION
    assert hip["sha256"] == HIPPARCOS_SHA256
    assert len(HIPPARCOS_SHA256) == 64
    int(HIPPARCOS_SHA256, 16)
    assert gaia["agency"] == "ESA"
    assert gaia["consortium"] == "DPAC"
    assert "Gaia" in GAIA_CITATION
    assert "DPAC" in GAIA_CREDIT
    assert gaia["credit"] == GAIA_CREDIT
    assert "ESA/Hipparcos" in merged["credit"] or "Hipparcos" in merged["credit"]
    assert "Gaia" in merged["citation"]
    query = bright_subset_adql(g_max=12.0)
    assert "gaiadr3.gaia_source" in query
    assert "phot_g_mean_mag <= 12.0000" in query
    fixture_catalog = _bright_fixture_catalog()
    assert fixture_catalog.provenance["mission"] == "Hipparcos"
    gaia_catalog = parse_gaia_csv(GAIA_FIXTURE)
    assert gaia_catalog.provenance["consortium"] == "DPAC"


def test_sha256_verify_rejects_tampered_raw(tmp_path):
    path = tmp_path / "hip_main.dat"
    path.write_bytes(b"not the hipparcos catalog")
    assert sha256_file(path) != HIPPARCOS_SHA256
    assert verify_hipparcos_raw(path) is False


def test_parse_gaia_csv_accepts_multirow_text():
    text = GAIA_FIXTURE.read_text(encoding="utf-8")
    assert len(text) > 255
    assert "\n" in text
    from_text = parse_gaia_csv(text)
    from_path = parse_gaia_csv(GAIA_FIXTURE)
    assert len(from_text) == len(from_path)
    np.testing.assert_array_equal(from_text.stars["source_id"], from_path.stars["source_id"])
    np.testing.assert_allclose(from_text.ra_deg, from_path.ra_deg)
    np.testing.assert_allclose(from_text.g_mag, from_path.g_mag)


def test_gaia_cache_names_depend_on_g_max(tmp_path):
    from simularity.sky.gaia import build_gaia_cache, load_gaia_catalog
    from simularity.sky.provenance import gaia_binary_name, gaia_raw_csv_name

    assert gaia_raw_csv_name(10.0) != gaia_raw_csv_name(12.0)
    csv_path = tmp_path / gaia_raw_csv_name(10.0)
    csv_path.write_text(GAIA_FIXTURE.read_text(encoding="utf-8"), encoding="utf-8")
    binary = build_gaia_cache(tmp_path, g_max=10.0, fetch=False)
    assert binary.name == gaia_binary_name(10.0)
    loaded = load_gaia_catalog(tmp_path, g_max=10.0, fetch=False)
    assert loaded.provenance["g_max"] == pytest.approx(10.0)
    with pytest.raises(FileNotFoundError):
        load_gaia_catalog(tmp_path, g_max=12.0, fetch=False)


def test_empty_catalog_round_trip(tmp_path):
    catalog = StarCatalog(empty_stars(0), hipparcos_metadata())
    path = tmp_path / "empty.skybin"
    catalog.save(path)
    loaded = StarCatalog.load(path)
    assert len(loaded) == 0
    with pytest.raises(ValueError, match="non-empty"):
        loaded.nearest(0.0, 0.0)
