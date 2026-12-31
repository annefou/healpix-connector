"""ICES statistical rectangles.

The expected values are ICES's own, taken from the reference layer at
gis.ices.dk/gis/rest/services/ICES_reference_layers/ICES_Statrec_complete on
2026-12-26 and written in here, so the suite checks us against them offline.
"""

import numpy as np
import pytest

from healpix_connector import ices
from healpix_connector.conventions import ELLIPSOID
from healpix_geo import nested

# (name, west, south, east, north, ICES's published AREA_KM2)
ICES_PUBLISHED = [
    ("01A0", -44.0, 36.0, -43.0, 36.5, 4987),
    ("02A0", -44.0, 36.5, -43.0, 37.0, 4955),
    ("03A0", -44.0, 37.0, -43.0, 37.5, 4923),
    ("39A0", -44.0, 55.0, -43.0, 55.5, 3540),
    ("39M8", 68.0, 55.0, 69.0, 55.5, 3540),
]


@pytest.mark.parametrize("name,west,south,east,north,_area", ICES_PUBLISHED)
def test_bounds_match_the_reference_layer(name, west, south, east, north, _area):
    assert ices.rectangle_bounds(name) == (west, south, east, north)


@pytest.mark.parametrize("name,_w,_s,_e,_n,area", ICES_PUBLISHED)
def test_our_area_reproduces_the_published_area(name, _w, _s, _e, _n, area):
    """ICES publishes integers, so agreement means rounding to the same integer."""
    assert round(ices.rectangle_area_km2(name)) == area


def test_the_letter_i_is_skipped():
    """The detail that silently shifts every column east of 30E by ten degrees."""
    assert "I" not in ices.LETTERS
    # with I included, M8 would start at 78E; ICES puts it at 68E
    assert ices.rectangle_bounds("39M8")[0] == 68.0
    with pytest.raises(ValueError, match="I is skipped"):
        ices.rectangle_bounds("39I0")


def test_a_name_round_trips_through_coordinates():
    for name, west, south, east, north, _ in ICES_PUBLISHED:
        mid_lon = (west + east) / 2
        mid_lat = (south + north) / 2
        assert ices.rectangle_name(mid_lon, mid_lat) == name


def test_the_west_and_south_edges_belong_to_the_rectangle():
    """Half-open, matching ICES's own WEST/SOUTH/EAST/NORTH fields."""
    west, south, east, north = ices.rectangle_bounds("39F1")
    assert ices.rectangle_name(west, south) == "39F1"
    assert ices.rectangle_name(east, north) != "39F1"


def test_the_first_letter_carries_four_columns_and_later_ones_ten():
    assert ices.rectangle_bounds("01A0")[0] == -44.0
    assert ices.rectangle_bounds("01A3")[0] == -41.0
    assert ices.rectangle_bounds("01B0")[0] == -40.0  # not A4
    assert ices.rectangle_bounds("01B9")[0] == -31.0
    assert ices.rectangle_bounds("01C0")[0] == -30.0


def test_area_falls_with_latitude_by_a_factor_of_nearly_nine():
    """The reason the module exists: a degree box is not a unit of area."""
    south = ices.rectangle_area_km2("01A0")      # 36.0 to 36.5 N
    north = ices.rectangle_area_km2("98A0")      # 84.5 to 85.0 N
    assert south > north
    assert south / north == pytest.approx(8.73, rel=0.01)
    # and ICES's own figures say the same: 4987 and 571
    assert round(south) == 4987
    assert round(north) == 571


def test_area_does_not_depend_on_longitude():
    same_row = [ices.rectangle_area_km2(f"39{c}") for c in ("A0", "B0", "F1", "M8")]
    assert len(set(round(a, 6) for a in same_row)) == 1


def test_coordinates_outside_the_grid_are_refused():
    with pytest.raises(ValueError, match="outside the ICES rectangle grid"):
        ices.rectangle_name(0.0, 20.0)
    with pytest.raises(ValueError, match="outside the ICES rectangle grid"):
        ices.rectangle_name(-60.0, 55.0)


def test_a_malformed_name_is_refused():
    for bad in ("F1", "399F1", "39F", "hello", ""):
        with pytest.raises(ValueError, match="not an ICES rectangle name"):
            ices.rectangle_bounds(bad)


# ----------------------------------------------------------------- cells


def test_interior_cells_are_a_subset_of_the_covering_cells():
    covering, interior = ices.rectangle_cells("39F1", 10)
    assert np.isin(interior, covering).all()
    assert interior.size < covering.size


def test_the_cell_bracket_contains_the_true_area():
    from healpix_connector.conventions import cell_area_m2

    truth = ices.rectangle_area_km2("39F1")
    for level in (9, 10, 11):
        covering, interior = ices.rectangle_cells("39F1", level)
        area = cell_area_m2(level) / 1e6
        assert interior.size * area <= truth <= covering.size * area


def test_a_cells_centre_maps_back_to_a_rectangle_it_touches():
    covering, _ = ices.rectangle_cells("39F1", 10)
    names = ices.cells_to_rectangles(covering, 10)
    # covering cells overrun the boundary, so neighbours appear too
    assert "39F1" in set(names)
    assert set(names) <= {"38F1", "39F1", "40F1", "39F0", "39F2"}


def test_cells_outside_the_grid_get_an_empty_name_rather_than_raising():
    from healpix_geo import nested

    from healpix_connector.conventions import ELLIPSOID

    equator = nested.lonlat_to_healpix(
        np.array([0.0]), np.array([0.0]), np.uint8(8), ellipsoid=ELLIPSOID
    )
    assert ices.cells_to_rectangles(np.asarray(equator, dtype="uint64"), 8)[0] == ""


# ------------------------------------------------------------- aggregate


class _Stats:
    """The parts of CellStats that aggregate reads."""

    def __init__(self, level, cell_ids, mean, coverage):
        self.level = level
        self.cell_ids = np.asarray(cell_ids, dtype="uint64")
        self.mean = np.asarray(mean, dtype=float)
        self.coverage = np.asarray(coverage, dtype=float)


def test_a_constant_field_aggregates_to_that_constant():
    covering, _ = ices.rectangle_cells("39F1", 10)
    stats = _Stats(10, covering, np.full(covering.size, 7.25), np.ones(covering.size))
    names, mean, _ = ices.aggregate(stats, ["39F1"])
    assert names == ["39F1"]
    assert mean[0] == pytest.approx(7.25)


def test_coverage_is_the_share_of_the_rectangle_the_cells_account_for():
    _, interior = ices.rectangle_cells("39F1", 10)
    stats = _Stats(10, interior, np.ones(interior.size), np.ones(interior.size))
    _, _, coverage = ices.aggregate(stats, ["39F1"])
    # interior cells alone cannot cover the whole rectangle
    assert 0.0 < coverage[0] < 1.0


def test_a_rectangle_with_no_cells_reads_nan_not_zero():
    covering, _ = ices.rectangle_cells("39F1", 10)
    stats = _Stats(10, covering, np.ones(covering.size), np.ones(covering.size))
    _, mean, coverage = ices.aggregate(stats, ["39F1", "01A0"])
    assert np.isfinite(mean[0])
    assert np.isnan(mean[1])
    assert coverage[1] == 0.0


def test_cells_are_weighted_by_their_valid_area():
    covering, _ = ices.rectangle_cells("39F1", 10)
    values = np.where(np.arange(covering.size) % 2 == 0, 0.0, 10.0)
    full = np.ones(covering.size)
    # halve the weight of every cell holding 10, and the mean must fall
    partial = np.where(values == 10.0, 0.5, 1.0)
    _, even, _ = ices.aggregate(_Stats(10, covering, values, full), ["39F1"])
    _, tilted, _ = ices.aggregate(_Stats(10, covering, values, partial), ["39F1"])
    assert tilted[0] < even[0]


def test_cells_to_rectangles_works_west_of_greenwich():
    """healpix-geo returns longitude in [0, 360); the ICES grid is in [-180, 180).

    Without the wrap every cell west of Greenwich silently gets "", which is a
    third of the grid (it reaches 44W). Checked against `rectangle_name` fed the
    coordinates directly, which is the path the other tests take and the reason
    this went unnoticed.
    """
    lons = np.array([-40.0, -20.0, -7.5, -0.5, 0.5, 20.0, 60.0])
    lats = np.full(lons.size, 50.0)
    level = 10
    cells = np.asarray(
        nested.lonlat_to_healpix(lons, lats, np.uint8(level), ellipsoid=ELLIPSOID),
        dtype="uint64",
    )
    got = ices.cells_to_rectangles(cells, level)
    assert "" not in got.tolist(), f"empty names for {lons[got == '']}"

    # Each cell's own centre decides, so compare against the centre, not the input.
    clon, clat = nested.healpix_to_lonlat(cells, np.uint8(level), ellipsoid=ELLIPSOID)
    clon = np.asarray(clon, dtype=float)
    clon = np.where(clon > 180.0, clon - 360.0, clon)
    expected = [ices.rectangle_name(float(a), float(b)) for a, b in zip(clon, np.asarray(clat))]
    assert got.tolist() == expected


@pytest.mark.parametrize(
    "name,lon_signed",
    [("29E2", -7.5), ("39A0", -43.5), ("29F0", 0.5), ("39M8", 68.5)],
)
def test_rectangle_name_accepts_either_longitude_convention(name, lon_signed):
    """`rectangle_name` takes [0, 360) as well as [-180, 180).

    It is public and it is the function `healpix_to_lonlat`'s output flows into, so
    rejecting [0, 360) made it raise on precisely the values the rest of the stack
    produces. `cells_to_rectangles` wrapped its own input and so answered correctly
    for the same point, which is how the asymmetry survived: 352.517 is -7.5.
    """
    lat = 50.0 if name.startswith("29") else 55.25
    unsigned = lon_signed + 360.0 if lon_signed < 0 else lon_signed
    assert ices.rectangle_name(lon_signed, lat) == ices.rectangle_name(unsigned, lat)


def test_rectangle_name_agrees_with_cells_to_rectangles_unwrapped():
    """The two paths agree on a cell centre taken straight from healpix-geo.

    The existing round-trip test wraps the centre by hand before comparing, so it
    could not see this. Here the centre goes in as `healpix_to_lonlat` returns it.
    """
    lons = np.array([-40.0, -7.5, -0.5, 0.5, 20.0])
    lats = np.full(lons.size, 50.0)
    level = 10
    cells = np.asarray(
        nested.lonlat_to_healpix(lons, lats, np.uint8(level), ellipsoid=ELLIPSOID),
        dtype="uint64",
    )
    clon, clat = nested.healpix_to_lonlat(cells, np.uint8(level), ellipsoid=ELLIPSOID)
    direct = [
        ices.rectangle_name(float(a), float(b))
        for a, b in zip(np.asarray(clon, dtype=float), np.asarray(clat, dtype=float))
    ]
    assert ices.cells_to_rectangles(cells, level).tolist() == direct


def test_rectangle_name_still_rejects_a_longitude_off_the_grid():
    """Wrapping is not a licence to accept anything.

    200 wraps to -160, which is genuinely outside the grid's 44W, so it must still
    raise -- and the message must quote 200, the value passed, not -160, or it
    reads as a fault in here rather than in the call.
    """
    with pytest.raises(ValueError, match="200"):
        ices.rectangle_name(200.0, 50.0)


# --- areas and ecoregions ------------------------------------------------

# (lon, lat, ICES area, ICES ecoregion) for positions whose level-10 cell touches
# exactly one area and one ecoregion, so the expected value is the geometry's
# answer and not a tie-break's. The first draft used (-3.0, 45.0), which sits on
# the 27.8.b / 27.8.d.2 line at 3W: its cell centre falls at -3.037 and so lies in
# 27.8.d.2, while the test expected 27.8.b -- which was only ever what the old
# alphabetical tie-break returned. A test point on a boundary tests the tie-break.
UNIT_POINTS = [
    (4.0, 56.0, "27.4.b", "Greater North Sea"),
    (35.0, 73.0, "27.1.b", "Barents Sea"),
    (-2.0, 45.0, "27.8.b", "Bay of Biscay and the Iberian Coast"),
    (20.0, 57.0, "27.3.d.28.2", "Baltic Sea"),
]


def _cells_at(points, level=10):
    lons = np.array([p[0] for p in points], dtype=float)
    lats = np.array([p[1] for p in points], dtype=float)
    return np.asarray(
        nested.lonlat_to_healpix(lons, lats, np.uint8(level), ellipsoid=ELLIPSOID),
        dtype="uint64",
    )


def test_cells_to_areas_and_ecoregions_on_known_positions():
    cells = _cells_at(UNIT_POINTS)
    assert ices.cells_to_areas(cells, 10).tolist() == [p[2] for p in UNIT_POINTS]
    assert ices.cells_to_ecoregions(cells, 10).tolist() == [p[3] for p in UNIT_POINTS]


def test_a_land_cell_belongs_to_no_marine_unit():
    cells = _cells_at([(5.0, 25.0)])  # central Sahara
    assert ices.cells_to_areas(cells, 10).tolist() == [""]
    assert ices.cells_to_ecoregions(cells, 10).tolist() == [""]


def test_overlapping_covering_sets_do_not_hide_a_unit():
    """50N 7.5W is in Celtic Seas, and a flat range table said it was outside.

    Units do not overlap, but their covering sets do: a covering set holds every
    cell the boundary touches, so neighbours share boundary cells and their ranges
    interleave. One `searchsorted` over all ranges then returns the last range
    beginning at or before the cell, which here was an Oceanic north-east Atlantic
    range that does not contain it, while the Celtic Seas range that does began
    earlier. Hence the per-unit table.
    """
    cells = _cells_at([(-7.5, 50.0)])
    assert ices.cells_to_ecoregions(cells, 10).tolist() == ["Celtic Seas"]


def test_units_touching_reports_every_unit_on_a_shared_boundary():
    """Somewhere on the grid, a cell must belong to more than one covering set.

    If nothing ever did, the fallback in `_cells_to_units` would be dead code and
    the ambiguity it documents would not exist.
    """
    level = 10
    cells = np.asarray(
        nested.lonlat_to_healpix(
            np.linspace(-12.0, 30.0, 400), np.full(400, 56.0),
            np.uint8(level), ellipsoid=ELLIPSOID,
        ),
        dtype="uint64",
    )
    touching = ices.units_touching(cells, level, "ecoregions")
    assert max(len(t) for t in touching) >= 2, "no shared-boundary cell found"


@pytest.mark.parametrize(
    "code,parts,expected",
    [("27.3.d.27", 3, "27.3.d"), ("27.3.d.27", 2, "27.3"), ("27.3.d.27", 1, "27"),
     ("27.7.g", 2, "27.7")],
)
def test_parent_area_rolls_up_by_code(code, parts, expected):
    assert ices.parent_area(code, parts) == expected


def test_parent_area_rejects_more_parts_than_the_code_has():
    with pytest.raises(ValueError):
        ices.parent_area("27.7.g", 4)


def test_area_bounds_bracket_every_published_figure():
    """Our bounded area contains ICES's own Area_km2 for all 66 areas.

    This is the check that found two bugs in `sites`, so it is worth saying what
    it can do. The bounds come from counting cells; ICES's figure comes from a
    signed shoelace over the polygon's rings. The two share no code, so when ten
    areas failed to bracket -- some with the lower bound above the figure, some
    with the upper bound below it, both impossible for honest bounds -- the
    arithmetic itself said something was wrong, and in which direction. See
    tests/test_sites.py for the two causes.

    It is a weak test of accuracy and a strong test of correctness: bounds this
    wide would contain the figure even if the cell sets were somewhat off, but
    they cannot contain it if the sets are wrong in the ways they were.
    """
    import csv
    from pathlib import Path

    path = Path(ices.__file__).parent / "data" / "ices_areas_d10_areas.csv"
    rows = [r for r in csv.DictReader(ln for ln in path.open() if not ln.startswith("#"))]
    assert len(rows) == 66

    outside = []
    for r in rows:
        lo, hi = float(r["lower_km2"]), float(r["upper_km2"])
        pub = float(r["published_km2"])
        assert lo <= hi, f"{r['code']}: lower bound above upper"
        if not lo <= pub <= hi:
            outside.append(f"{r['code']}: {lo:,.0f}-{hi:,.0f} vs {pub:,.0f}")

    assert not outside, "areas no longer bracketing their published figure: " + "; ".join(outside)


def test_every_shipped_unit_has_all_three_sets():
    """Covering and interior bound the area; centre decides which unit owns a cell."""
    for kind_of_unit, expected in (("areas", 66), ("ecoregions", 17)):
        table = _unit_table = ices._unit_table(kind_of_unit, 10)
        for kind in ("covering", "interior", "centre"):
            codes = {c for c, k in table if k == kind}
            assert len(codes) >= expected - 2, (
                f"{kind_of_unit}: only {len(codes)} of {expected} have a {kind} set"
            )
        covering = {c for c, k in table if k == "covering"}
        assert len(covering) == expected, f"{kind_of_unit}: {len(covering)} covering sets"


def test_the_assignment_does_not_simply_follow_the_alphabet():
    """Guards the bug this replaced: ties broken by sort order.

    The lookup used to take the first covering unit in sort order. Every one of
    the 223 cells where we disagreed with the ecoregion EMODnet ships was a cell
    touching two ecoregions where ours sorted first, and in 88% of them the
    cell's centre was in EMODnet's unit. A cell's centre lies in exactly one
    non-overlapping unit, so the centre set needs no tie-break at all.

    So: find cells that touch two ecoregions, and require that at least some are
    assigned to the one that sorts *later*. Under the old rule that number is
    zero by construction.
    """
    level = 10
    # A grid rather than a transect: a line can miss every shared boundary, and two
    # chosen by hand did -- both found cells touching one ecoregion and none
    # touching two, so the test passed on nothing at all.
    glon, glat = np.meshgrid(np.linspace(-14.0, 12.0, 90), np.linspace(44.0, 62.0, 90))
    cells = np.unique(np.asarray(
        nested.lonlat_to_healpix(glon.ravel(), glat.ravel(),
                                 np.uint8(level), ellipsoid=ELLIPSOID),
        dtype="uint64"))

    assigned = ices.cells_to_ecoregions(cells, level)
    touching = ices.units_touching(cells, level, "ecoregions")

    later = 0
    shared = 0
    for name, units in zip(assigned, touching):
        if len(units) < 2 or not name:
            continue
        shared += 1
        if name != sorted(units)[0]:
            later += 1

    assert shared >= 20, f"only {shared} shared-boundary cells found; too few to tell"
    assert later >= shared // 4, (
        f"all {shared} shared-boundary cells went to the alphabetically first unit, "
        "which is what the old tie-break did"
    )
