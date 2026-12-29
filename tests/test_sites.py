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


def test_a_hole_in_another_part_is_still_subtracted():
    """A hole need not be filed under the part whose shell contains it.

    ICES area 27.1.b arrives as 151 parts: one shell of 1,654,007 km2, and 150
    whose own shells total 12 km2 but whose inner rings total 106,669 km2 --
    Novaya Zemlya and Franz Josef Land, each a hole far larger than the ring that
    nominally contains it. Odd but legal, and ICES's own published area is a
    signed sum over every ring, so those islands have to come off. Subtracting
    holes part by part left them in and made 27.1.b 3.2% larger than ICES's
    figure, with the *lower* bound above it -- impossible for cells that are all
    wholly inside, which is what gave the bug away.
    """
    big = square(-4, 40, -3, 41)
    # A second part whose shell is tiny and whose hole bites into the first part.
    decoy = square(-3.52, 40.52, -3.50, 40.54) + square(-3.8, 40.2, -3.2, 40.8)
    geom = {"type": "MultiPolygon", "coordinates": [big, decoy]}

    (whole,) = sites.from_geojson(
        collection(feature({"type": "Polygon", "coordinates": big})), DEPTH)
    (holed,) = sites.from_geojson(collection(feature(geom)), DEPTH)

    assert holed.n_cells < whole.n_cells, "the hole in the other part was ignored"
    assert holed.interior.size < whole.interior.size
    # Nothing outside the shells appears, and the bite is really gone.
    assert np.isin(holed.cell_ids, whole.cell_ids).all()


def test_a_hole_smaller_than_a_cell_clips_the_interior_not_the_cover():
    """Touched and wholly-inside are opposite rules, and must stay that way.

    Dropping every cell a hole touches is the other way to get this wrong: at
    depth 10 a cell is 41 km2, so an islet of 0.5 km2 would take all of it. ICES
    area 27.3.d.29 encodes 9,654 islands as holes in one part and came out at
    29,267-36,442 km2 against a true 47,083 -- the upper bound below the truth,
    which an upper bound cannot be.
    """
    outer = square(-4, 40, -3, 41)
    speck = [[[-3.5, 40.5], [-3.497, 40.5], [-3.497, 40.503], [-3.5, 40.503], [-3.5, 40.5]]]
    geom = {"type": "Polygon", "coordinates": outer + speck}

    (solid,) = sites.from_geojson(
        collection(feature({"type": "Polygon", "coordinates": outer})), DEPTH)
    (pricked,) = sites.from_geojson(collection(feature(geom)), DEPTH)

    # The speck is far smaller than one cell, so it cannot swallow any cell whole.
    assert pricked.n_cells == solid.n_cells, "a sub-cell hole removed a covering cell"
    # But the cell it clips is no longer wholly inside the site.
    assert pricked.interior.size == solid.interior.size - 1
    lo, hi = pricked.area_bounds_km2()
    assert lo < hi


def test_the_three_sets_nest():
    """interior is inside centre is inside covering, always.

    A cell wholly inside the boundary has its centre inside it; a cell whose
    centre is inside is at least touched by it. The bounds are useless if these
    ever cross.
    """
    geom = {"type": "Polygon",
            "coordinates": square(-4, 40, -3, 41) + square(-3.7, 40.3, -3.3, 40.7)}
    (s,) = sites.from_geojson(collection(feature(geom)), DEPTH)
    assert np.isin(s.interior, s.centre).all()
    assert np.isin(s.centre, s.cell_ids).all()
    assert s.interior.size <= s.centre.size <= s.n_cells


def test_the_centre_set_excludes_cells_centred_in_a_hole():
    """A cell sitting over a hole big enough to hold its centre is not owned.

    This is what makes the centre set a single-owner answer: it follows the
    geometry rather than a tie-break, so a cell centred in a hole belongs to
    nobody, exactly as a cell centred in the sea belongs to nobody.
    """
    solid = {"type": "Polygon", "coordinates": square(-4, 40, -3, 41)}
    holed = {"type": "Polygon",
             "coordinates": square(-4, 40, -3, 41) + square(-3.6, 40.4, -3.4, 40.6)}
    (a,) = sites.from_geojson(collection(feature(solid)), DEPTH)
    (b,) = sites.from_geojson(collection(feature(holed)), DEPTH)
    assert b.centre.size < a.centre.size
    assert np.isin(b.centre, a.centre).all()


def test_area_km2_lies_within_the_bounds():
    """The single estimate must sit between the bounds it is an estimate of."""
    geom = {"type": "Polygon",
            "coordinates": square(-4, 40, -3, 41) + square(-3.7, 40.3, -3.3, 40.7)}
    (s,) = sites.from_geojson(collection(feature(geom)), DEPTH)
    lo, hi = s.area_bounds_km2()
    assert lo <= s.area_km2 <= hi


@pytest.mark.parametrize("depth", [8, 9, 10])
def test_an_island_inside_a_hole_is_kept(depth):
    """A lake cut out of a site, with an island in it that belongs to the site.

    The island is a part of its own, lying in another part's hole. Dropping every
    cell a hole contains dropped the island too, which put the true area outside
    the bounds that are supposed to bracket it.
    """
    from healpix_connector.conventions import box_area_m2

    island = square(-3.7, 40.3, -3.3, 40.7)
    lake = square(-3.95, 40.05, -3.05, 40.95)
    geom = {"type": "MultiPolygon", "coordinates": [square(-4, 40, -3, 41) + lake, island]}
    (s,) = sites.from_geojson(collection(feature(geom)), depth)
    (alone,) = sites.from_geojson(
        collection(feature({"type": "Polygon", "coordinates": island})), depth)

    assert np.isin(alone.cell_ids, s.cell_ids).all()
    assert np.isin(alone.centre, s.centre).all()
    assert np.isin(s.interior, s.centre).all() and np.isin(s.centre, s.cell_ids).all()

    truth = (box_area_m2(-4, 40, -3, 41) - box_area_m2(-3.95, 40.05, -3.05, 40.95)
             + box_area_m2(-3.7, 40.3, -3.3, 40.7)) / 1e6
    lo, hi = s.area_bounds_km2()
    assert lo <= truth <= hi
