"""Counts of a cube inside one site, and what uncertain positions do to them."""

import numpy as np
import pytest

pytest.importorskip("pandas")
pytest.importorskip("rasterio")

from healpix_connector import cube, sites

WEST, SOUTH, EAST, NORTH = 9.10, 47.70, 9.15, 47.74  # about 3.7 by 4.4 km


def feature(*rings):
    return {"type": "Feature", "properties": {"SITECODE": "X1"},
            "geometry": {"type": "Polygon", "coordinates": [[list(p) for p in r] for r in rings]}}


def ring(w, s, e, n):
    return [(w, s), (e, s), (e, n), (w, n), (w, s)]


SITE = sites.from_geojson(feature(ring(WEST, SOUTH, EAST, NORTH)), 15)[0]


def rec(lon=9.125, lat=47.72, unc=None, taxon=1, date="2019-05-01"):
    return {"source": "GBIF", "taxonomy": "COL XR", "taxonomy_key": "k", "taxon_id": taxon, "taxon_name": f"t{taxon}",
            "eventDate": date, "decimalLongitude": lon, "decimalLatitude": lat, "coordinateUncertaintyInMeters": unc}


def row(*records, **options):
    t = cube.build(records).in_site(SITE, **options)
    return t[["n", "n_certain", "n_possible", "n_unknown"]].to_numpy().tolist() if len(t) else []


@pytest.mark.parametrize("record, counts", [
    (rec(unc=100), [[1, 1, 1, 0]]),  # well inside
    (rec(unc=5000), [[1, 0, 1, 0]]),  # published inside, but the circle leaves the site
    (rec(lon=9.16, unc=1500), [[0, 0, 1, 0]]),  # published 0.7 km outside, may be inside
    (rec(lon=9.16, unc=100), []),  # certainly outside
    (rec(unc=None), [[1, 0, 1, 1]]),  # inside, and nobody knows how precisely
    (rec(lon=9.16, unc=None), [])])
def test_one_record(record, counts):
    assert row(record) == counts


def test_taxa_and_years_are_separate():
    t = cube.build([rec(), rec(), rec(taxon=2), rec(date="2020")]).in_site(SITE)
    assert t[["taxon_id", "year", "n"]].to_numpy().tolist() == [[1, 2019, 2], [1, 2020, 1], [2, 2019, 1]]


def test_a_hole_is_outside():
    site = sites.from_geojson(feature(ring(WEST, SOUTH, EAST, NORTH), ring(9.115, 47.712, 9.135, 47.728)[::-1]), 15)[0]
    c = cube.build([rec(unc=50), rec(unc=1200)])
    assert c.in_site(site)[["n", "n_certain", "n_possible"]].to_numpy().tolist() == [[0, 0, 1]]


def test_the_range_brackets_the_count():
    rng = np.random.default_rng(0)
    records = [rec(lon, lat, unc, int(k)) for lon, lat, unc, k in zip(
        rng.uniform(9.05, 9.2, 400), rng.uniform(47.66, 47.78, 400), rng.choice([10, 200, 1000, 3000, None], 400),
        rng.integers(1, 5, 400))]
    t = cube.build(records).in_site(SITE)
    assert (t["n_certain"] <= t["n"]).all() and (t["n"] <= t["n_possible"]).all()
    # a longitude and latitude box has straight sides, so the count is known
    expected = sum(WEST <= r["decimalLongitude"] <= EAST and SOUTH <= r["decimalLatitude"] <= NORTH for r in records)
    assert abs(t["n"].sum() - expected) <= 5  # records within half a cell of the boundary


def test_without_the_range_and_without_records():
    t = cube.build([rec(unc=100)]).in_site(SITE, uncertainty=False)
    assert "n_certain" not in t and t["n"].tolist() == [1]
    assert len(cube.build([]).in_site(SITE)) == 0


def test_a_site_finer_than_the_cube_is_refused():
    with pytest.raises(ValueError, match="finer than the stored"):
        cube.build([rec()], depth=12).in_site(SITE)


def test_a_circle_much_larger_than_the_site_is_not_drawn():
    # 300 km around, at cells of about 200 m: 7 million cells if it were drawn
    assert row(rec(unc=300_000)) == [[1, 0, 1, 0]]
    assert row(rec(lon=11.0, unc=300_000)) == [[0, 0, 1, 0]]
    assert row(rec(lon=11.0, unc=100_000)) == []  # 138 km away


def test_a_circle_touches_the_site_when_it_reaches_its_side():
    # the east side is at 9.15: 0.01 degrees of longitude is 750 m here
    assert row(rec(lon=9.16, unc=1000)) == [[0, 0, 1, 0]]
    assert row(rec(lon=9.16, unc=450)) == []


def test_distance_to_cells_is_the_geodesic_distance():
    pyproj = pytest.importorskip("pyproj")
    from healpix_geo import nested

    from healpix_connector.cells import distance_to_cells_m

    cells = SITE.cell_ids[:200]
    x, y = nested.healpix_to_lonlat(cells, np.uint8(SITE.depth), ellipsoid="WGS84")
    geod = pyproj.Geod(ellps="WGS84")
    lon, lat = np.array([9.0, 9.4, 10.0, 9.0]), np.array([47.6, 47.7, 48.3, 47.6])
    truth = [geod.inv(np.full(len(x), a), np.full(len(x), b), x, y)[2].min() for a, b in zip(lon, lat)]
    assert np.allclose(distance_to_cells_m(lon, lat, cells, SITE.depth), truth, atol=1.0)
