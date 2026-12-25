"""Named areas as cell sets: bounded area, holes as set difference, integer joins.

All offline: the geometry is synthetic GeoJSON, because every public route to
Natura 2000 geometry was unreachable when this was written (see the module
docstring of examples/site_cells.py).
"""

import json

import numpy as np
import pytest

from healpix_connector import sites
from healpix_connector.conventions import cell_area_m2

DEPTH = 10


def square(x0, y0, x1, y1):
    return [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]


def feature(geom, **props):
    return {"type": "Feature", "geometry": geom, "properties": props}


def collection(*features):
    return {"type": "FeatureCollection", "features": list(features)}


def test_a_square_becomes_a_cell_set_with_bounded_area():
    fc = collection(feature({"type": "Polygon", "coordinates": square(-4, 40, -3, 41)},
                            SITECODE="ES0000001", SITENAME="Test site"))
    (site,) = sites.from_geojson(fc, DEPTH)
    assert site.site_id == "ES0000001" and site.name == "Test site"
    assert site.depth == DEPTH and site.n_cells > 0
    lo, hi = site.area_bounds_km2()
    assert 0 < lo < hi
    # the interior is a subset of the covering set
    assert np.isin(site.interior, site.cell_ids).all()
    assert site.interior.size <= site.cell_ids.size
    assert lo <= site.area_km2 <= hi


def test_the_area_bounds_bracket_the_true_area_and_narrow_with_depth():
    """A 1x1 degree box at 40N: the bracket must contain the real area."""
    from examples_area import box_area_km2  # noqa: F401 - helper defined below

    fc = collection(feature({"type": "Polygon", "coordinates": square(-4, 40, -3, 41)}))
    truth = box_area_km2(-4, 40, -3, 41)
    widths = []
    for depth in (8, 9, 10, 11):
        (site,) = sites.from_geojson(fc, depth)
        lo, hi = site.area_bounds_km2()
        assert lo <= truth <= hi, (depth, lo, truth, hi)
        widths.append(hi - lo)
    # each depth quarters the cell area, so the boundary band halves
    assert widths == sorted(widths, reverse=True)


def test_a_hole_is_removed_as_a_set_difference():
    solid = collection(feature({"type": "Polygon", "coordinates": square(-4, 40, -3, 41)}))
    holed = collection(feature({"type": "Polygon", "coordinates":
                                square(-4, 40, -3, 41) + square(-3.7, 40.3, -3.3, 40.7)}))
    (a,) = sites.from_geojson(solid, DEPTH)
    (b,) = sites.from_geojson(holed, DEPTH)
    assert b.n_cells < a.n_cells
    assert np.isin(b.cell_ids, a.cell_ids).all()          # nothing new appears
    assert b.area_bounds_km2()[1] < a.area_bounds_km2()[1]


def test_a_multipolygon_is_the_union_of_its_parts():
    parts = {"type": "MultiPolygon",
             "coordinates": [square(-4, 40, -3.5, 40.5), square(-3.2, 40.6, -3.0, 40.9)]}
    (both,) = sites.from_geojson(collection(feature(parts)), DEPTH)
    (one,) = sites.from_geojson(
        collection(feature({"type": "Polygon", "coordinates": square(-4, 40, -3.5, 40.5)})), DEPTH)
    (two,) = sites.from_geojson(
        collection(feature({"type": "Polygon", "coordinates": square(-3.2, 40.6, -3.0, 40.9)})),
        DEPTH)
    assert np.array_equal(both.cell_ids, np.union1d(one.cell_ids, two.cell_ids))


def test_identifiers_are_picked_up_without_being_named():
    fc = collection(
        feature({"type": "Polygon", "coordinates": square(-4, 40, -3.9, 40.1)}, SITECODE="N1"),
        feature({"type": "Polygon", "coordinates": square(-3, 40, -2.9, 40.1)}, WDPAID=555),
        feature({"type": "Polygon", "coordinates": square(-2, 40, -1.9, 40.1)}),
    )
    got = sites.from_geojson(fc, DEPTH)
    assert [s.site_id for s in got] == ["N1", "555", "feature-2"]


def test_set_operations_are_what_a_site_query_becomes():
    a = sites.from_geojson(
        collection(feature({"type": "Polygon", "coordinates": square(-4, 40, -3, 41)},
                           SITECODE="A")), DEPTH)[0]
    b = sites.from_geojson(
        collection(feature({"type": "Polygon", "coordinates": square(-3.5, 40.5, -2.5, 41.5)},
                           SITECODE="B")), DEPTH)[0]
    overlap = np.intersect1d(a.cell_ids, b.cell_ids)
    assert overlap.size > 0
    assert np.isin(overlap, sites.cells_of([a, b])).all()
    assert sites.cells_of([a, b]).size == np.union1d(a.cell_ids, b.cell_ids).size
    # overlap area is exact arithmetic on equal-area cells
    assert overlap.size * cell_area_m2(DEPTH) / 1e6 > 0


def test_records_are_tagged_by_integer_membership():
    site = sites.from_geojson(
        collection(feature({"type": "Polygon", "coordinates": square(-4, 40, -3, 41)},
                           SITECODE="A")), DEPTH)[0]
    inside = int(site.cell_ids[0])
    records = [{"record_id": "r1", "cell": inside},
               {"record_id": "r2", "cell": int(np.uint64(1))}]
    tagged = sites.tag_records(records, [site])
    assert tagged[0]["sites"] == ["A"]
    assert tagged[1]["sites"] == []


def test_contains_cells_can_be_restricted_to_the_interior():
    site = sites.from_geojson(
        collection(feature({"type": "Polygon", "coordinates": square(-4, 40, -3, 41)})), DEPTH)[0]
    boundary = np.setdiff1d(site.cell_ids, site.interior)
    assert boundary.size > 0
    assert site.contains_cells(boundary).all()
    assert not site.contains_cells(boundary, interior_only=True).any()


def test_a_path_is_accepted_as_well_as_an_object(tmp_path):
    p = tmp_path / "s.geojson"
    p.write_text(json.dumps(collection(
        feature({"type": "Polygon", "coordinates": square(-4, 40, -3.9, 40.1)}, SITECODE="P"))))
    (site,) = sites.from_geojson(p, DEPTH)
    assert site.site_id == "P"


def test_unsupported_geometry_and_document_types_are_refused():
    with pytest.raises(ValueError, match="Polygon or MultiPolygon"):
        sites.from_geojson(collection(feature({"type": "Point", "coordinates": [0, 0]})), DEPTH)
    with pytest.raises(ValueError, match="Feature or FeatureCollection"):
        sites.from_geojson({"type": "Polygon", "coordinates": square(-1, 0, 1, 1)}, DEPTH)


def test_cells_of_no_sites_is_an_empty_uint64_set():
    out = sites.cells_of([])
    assert out.size == 0 and out.dtype == np.uint64
    assert sites.tag_records([], []) == []
