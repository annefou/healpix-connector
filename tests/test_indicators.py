"""Area-based indicators: the share of one area that lies in another.

Every framework this serves -- the Kunming-Montreal GBF, the EU Nature
Restoration Regulation, OSPAR and MSFD assessment -- reports a ratio of two
areas. On equal-area cells that ratio is a ratio of cell counts, so these tests
are mostly about what the bounds mean and where they come from.
"""

import numpy as np
import pytest

from healpix_connector import indicators, sites
from healpix_connector.conventions import cell_area_m2

DEPTH = 10


def square(x0, y0, x1, y1):
    return {"type": "Polygon", "coordinates": [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]}


def feature(geom, **props):
    return {"type": "Feature", "geometry": geom, "properties": props}


def collection(*features):
    return {"type": "FeatureCollection", "features": list(features)}


# --- the arithmetic ---------------------------------------------------------


def test_a_share_of_cell_counts_is_a_share_of_area():
    """The whole point of an equal-area grid: no weighting step to get wrong."""
    region = np.arange(1000, 1100, dtype=np.uint64)
    subset = np.arange(1000, 1025, dtype=np.uint64)
    sh = indicators.area_share(region, subset, depth=DEPTH)
    assert sh.n_region == 100 and sh.n_in == 25
    assert sh.share == pytest.approx(0.25)
    assert sh.percent == pytest.approx(25.0)
    a = cell_area_m2(DEPTH) / 1e6
    assert sh.region_area_km2 == pytest.approx(100 * a)
    assert sh.area_km2 == pytest.approx(25 * a)


def test_a_subset_outside_the_region_does_not_count():
    """The numerator is an intersection with the region, not the subset's size."""
    region = np.arange(1000, 1100, dtype=np.uint64)
    subset = np.arange(5000, 5100, dtype=np.uint64)
    sh = indicators.area_share(region, subset, depth=DEPTH)
    assert sh.n_in == 0
    assert sh.share == pytest.approx(0.0)


def test_an_empty_region_gives_nan_not_a_division_error():
    sh = indicators.area_share(np.empty(0, dtype=np.uint64),
                               np.arange(3, dtype=np.uint64), depth=DEPTH)
    assert np.isnan(sh.share)
    assert all(np.isnan(x) for x in sh.share_bounds)


# --- what the bounds bound --------------------------------------------------


def test_bounds_collapse_for_a_plain_array_and_that_is_honest():
    """An array of ids does not know where its boundary is ambiguous.

    The interval is only wider than a point when the input actually carries
    boundary information. Returning a wide interval for a bare array would
    invent an uncertainty nobody measured.
    """
    region = np.arange(1000, 1100, dtype=np.uint64)
    subset = np.arange(1000, 1025, dtype=np.uint64)
    sh = indicators.area_share(region, subset, depth=DEPTH)
    lo, hi = sh.share_bounds
    assert lo == hi == pytest.approx(sh.share)


def test_bounds_widen_when_the_subset_is_a_site():
    """A site knows its interior, its centre set and everything it touches."""
    region = sites.from_geojson(collection(feature(square(0.0, 50.0, 2.0, 51.0), id="R")), DEPTH)[0]
    subset = sites.from_geojson(collection(feature(square(0.5, 50.2, 1.0, 50.6), id="S")), DEPTH)[0]
    sh = indicators.area_share(region, subset, region_name="R", subset_name="S")
    lo, hi = sh.share_bounds
    assert lo < sh.share < hi, "the subset's edge cells are genuinely ambiguous"
    assert 0.0 <= lo and hi <= 1.0
    assert sh.n_in_lower < sh.n_in < sh.n_in_upper


def test_the_regions_own_area_uncertainty_is_reported_separately():
    """Not folded into the share, deliberately.

    Dividing the smallest possible numerator by the largest possible denominator
    gives an interval so wide it says nothing, and a policy figure has to be one
    somebody can defend rather than one nobody can contradict. So the
    denominator's uncertainty is reported beside the share, not inside it.
    """
    region = sites.from_geojson(collection(feature(square(0.0, 50.0, 2.0, 51.0), id="R")), DEPTH)[0]
    subset = sites.from_geojson(collection(feature(square(0.5, 50.2, 1.0, 50.6), id="S")), DEPTH)[0]
    sh = indicators.area_share(region, subset)
    rlo, rhi = sh.region_area_bounds_km2
    assert rlo < sh.region_area_km2 < rhi
    assert rlo == pytest.approx(region.interior.size * sh.cell_area_km2)
    assert rhi == pytest.approx(region.cell_ids.size * sh.cell_area_km2)


def test_bounds_narrow_as_depth_rises():
    """A boundary's ambiguity is the cells it crosses, and those get smaller."""
    widths = []
    for d in (8, 10):
        region = sites.from_geojson(collection(feature(square(0.0, 50.0, 2.0, 51.0), id="R")), d)[0]
        subset = sites.from_geojson(collection(feature(square(0.5, 50.2, 1.0, 50.6), id="S")), d)[0]
        lo, hi = indicators.area_share(region, subset).share_bounds
        widths.append(hi - lo)
    assert widths[1] < widths[0]


# --- guards -----------------------------------------------------------------


def test_cells_at_different_depths_are_refused():
    """Different depths are different index spaces; mixing them is meaningless."""
    r = sites.from_geojson(collection(feature(square(0.0, 50.0, 2.0, 51.0), id="R")), 10)[0]
    s = sites.from_geojson(collection(feature(square(0.5, 50.2, 1.0, 50.6), id="S")), 9)[0]
    with pytest.raises(ValueError, match="disagree"):
        indicators.area_share(r, s)


def test_depth_is_required_when_both_sides_are_plain_arrays():
    with pytest.raises(ValueError, match="depth is unknown"):
        indicators.area_share(np.arange(3, dtype=np.uint64), np.arange(2, dtype=np.uint64))


def test_an_unknown_basis_is_refused():
    with pytest.raises(ValueError, match="basis must be one of"):
        indicators.area_share(np.arange(3, dtype=np.uint64),
                              np.arange(2, dtype=np.uint64), depth=DEPTH, basis="middle")


@pytest.mark.parametrize("basis", indicators.BASES)
def test_every_declared_basis_works(basis):
    region = sites.from_geojson(collection(feature(square(0.0, 50.0, 2.0, 51.0), id="R")), DEPTH)[0]
    subset = sites.from_geojson(collection(feature(square(0.5, 50.2, 1.0, 50.6), id="S")), DEPTH)[0]
    sh = indicators.area_share(region, subset, basis=basis)
    assert 0.0 <= sh.share <= 1.0
    assert sh.basis == basis


# --- the hierarchy ----------------------------------------------------------


def test_to_depth_is_a_bit_shift():
    cells = np.array([0b110100, 0b110101, 0b110110, 0b110111], dtype=np.uint64)
    assert indicators.to_depth(cells, 3, 2).tolist() == [0b1101]
    assert indicators.to_depth(cells, 3, 3).tolist() == sorted(cells.tolist())


def test_coarsening_a_set_is_not_lossless_and_refining_is_refused():
    """A parent appears if any one child does, so the coarse set covers more."""
    one_child = np.array([0b110100], dtype=np.uint64)
    assert indicators.to_depth(one_child, 3, 2).tolist() == [0b1101]
    with pytest.raises(ValueError, match="cannot refine"):
        indicators.to_depth(one_child, 2, 3)


# --- change -----------------------------------------------------------------


def test_change_partitions_the_two_states():
    before = np.arange(100, 200, dtype=np.uint64)
    after = np.arange(150, 250, dtype=np.uint64)
    ch = indicators.change(before, after, depth=DEPTH)
    assert ch.gained.size == 50 and ch.lost.size == 50 and ch.retained.size == 50
    assert ch.net_cells == 0 and ch.net_km2 == pytest.approx(0.0)
    assert np.intersect1d(ch.gained, ch.lost).size == 0, "at its own depth, disjoint"
    assert np.union1d(np.union1d(ch.gained, ch.lost), ch.retained).size == 150


def test_a_parent_can_be_both_gained_and_lost_when_coarsened():
    """The finding that makes a coarse net different from a fine one.

    A gained cell and a neighbouring lost cell roll up into the same parent,
    which is then in both sets. That is the truthful answer -- something changed
    in both directions inside that parent -- so ``net_km2`` at a coarse depth is
    not the net at a fine one, and the depth must be reported with the number.

    Measured on real data: Greater North Sea against ICES area 27.4.b at depth 10
    nets -387,730 km2, and the same change at depth 8 nets -501,354 km2 with 3
    parents appearing in both directions.
    """
    # A gained cell and a lost cell under one parent: the parent is in both sets.
    before = np.array([0b110100, 0b110101], dtype=np.uint64)
    after = np.array([0b110101, 0b110110], dtype=np.uint64)
    ch = indicators.change(before, after, depth=3)
    assert np.intersect1d(ch.gained, ch.lost).size == 0, "disjoint at their own depth"
    coarse = ch.at_depth(2)
    both = np.intersect1d(coarse.gained, coarse.lost)
    assert both.size == 1 and both[0] == 0b1101
    assert coarse.depth == 2

    # And the net genuinely changes: two children lost of three becomes one
    # parent lost, so -2 cells at depth 3 is -1 cell at depth 2, which is a
    # larger area because the cell is sixteen times bigger.
    shrink = indicators.change(
        np.array([0b110100, 0b110101, 0b110110], dtype=np.uint64),
        np.array([0b110100], dtype=np.uint64),
        depth=3,
    )
    assert shrink.net_cells == -2
    assert shrink.at_depth(2).net_cells == -1
    assert shrink.at_depth(2).net_km2 < shrink.net_km2 < 0, (
        "fewer cells, each sixteen times the area, so a bigger loss"
    )


def test_change_refuses_two_states_at_different_depths():
    r = sites.from_geojson(collection(feature(square(0.0, 50.0, 2.0, 51.0), id="R")), 10)[0]
    s = sites.from_geojson(collection(feature(square(0.0, 50.0, 2.0, 51.0), id="S")), 9)[0]
    with pytest.raises(ValueError, match="different depths"):
        indicators.change(r, s)


# --- reporting --------------------------------------------------------------


def test_as_dict_carries_the_figure_and_its_bounds():
    """A report row has to state the interval, not only the estimate."""
    region = sites.from_geojson(collection(feature(square(0.0, 50.0, 2.0, 51.0), id="R")), DEPTH)[0]
    subset = sites.from_geojson(collection(feature(square(0.5, 50.2, 1.0, 50.6), id="S")), DEPTH)[0]
    d = indicators.area_share(region, subset, region_name="R", subset_name="S").as_dict()
    for k in ("region", "subset", "depth", "basis", "percent", "percent_lower",
              "percent_upper", "area_km2", "area_lower_km2", "area_upper_km2",
              "region_area_lower_km2", "region_area_upper_km2", "n_region", "n_in"):
        assert k in d, k
    assert d["percent_lower"] <= d["percent"] <= d["percent_upper"]
    assert d["area_lower_km2"] <= d["area_km2"] <= d["area_upper_km2"]
