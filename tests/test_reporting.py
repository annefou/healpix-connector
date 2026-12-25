"""HEALPix cells onto the EEA reference grid."""

import numpy as np
import pytest

from healpix_connector.reporting import (
    EEA_CRS,
    ReportingGrid,
    build_operator,
    utm_crs_for,
    _to_projected,
)

IBERIA = (-10.0, 35.0, 4.0, 44.0)


def test_eea_grid_is_aligned_to_the_crs_origin():
    """A square's corner is a whole multiple of the resolution, as its code claims."""
    g = ReportingGrid.eea(10_000.0, IBERIA)
    assert g.crs == EEA_CRS
    assert g.east_min % 10_000.0 == 0.0
    assert g.north_min % 10_000.0 == 0.0
    assert g.n_east > 0 and g.n_north > 0


def test_cell_code_of_the_projection_origin():
    """lon 10, lat 52 is the false origin of EPSG:3035: (4 321 000, 3 210 000) m."""
    g = ReportingGrid.eea(10_000.0, (9.0, 51.0, 11.0, 53.0))
    x, y = _to_projected(EEA_CRS, np.array([10.0]), np.array([52.0]))
    assert x[0] == pytest.approx(4_321_000.0, abs=1.0)
    assert y[0] == pytest.approx(3_210_000.0, abs=1.0)
    idx = g.index_of_projected(x, y)[0]
    assert g.cell_codes()[idx] == "10kmE432N321"


def test_only_eea_resolutions_are_accepted():
    with pytest.raises(ValueError, match="EEA reference grid resolutions"):
        ReportingGrid.eea(5_000.0, IBERIA)


def test_square_centres_index_back_to_themselves():
    g = ReportingGrid.eea(100_000.0, IBERIA)
    e, n = g.square_centres()
    assert np.array_equal(g.index_of_projected(e, n), np.arange(g.n_squares))


def test_points_outside_the_grid_are_minus_one():
    g = ReportingGrid.eea(100_000.0, IBERIA)
    far = np.array([g.east_min - 1.0, g.east_min + g.n_east * g.resolution_m + 1.0])
    assert np.array_equal(g.index_of_projected(far, np.full(2, g.north_min + 1.0)), [-1, -1])


def test_a_constant_field_is_reproduced_exactly():
    """No latitude weighting is needed: both grids are equal-area."""
    g = ReportingGrid.eea(100_000.0, IBERIA)
    op = build_operator(g, depth=8, samples_per_axis=4)
    cells = np.unique(op.sample_cells)
    mean, coverage = op.apply(np.full(cells.size, 7.5), cells)
    assert np.allclose(mean, 7.5)
    assert np.allclose(coverage, 1.0)


def test_a_missing_cell_lowers_coverage_and_never_borrows():
    """A square answered by no stored cell reads NaN, not its neighbour's value."""
    g = ReportingGrid.eea(100_000.0, IBERIA)
    op = build_operator(g, depth=8, samples_per_axis=4)
    cells = np.unique(op.sample_cells)

    # Keep only the cells that one square is made of, and drop that square's
    # own cells from the store: it must read NaN while its neighbours do not.
    target = int(op.sample_square[0])
    its_cells = np.unique(op.sample_cells[op.sample_square == target])
    kept = np.setdiff1d(cells, its_cells)
    mean, coverage = op.apply(np.ones(kept.size), kept)

    assert np.isnan(mean[target])
    assert coverage[target] == 0.0
    assert np.isfinite(mean).any()
    assert np.nanmax(mean) == 1.0 and np.nanmin(mean) == 1.0


def test_a_nan_value_is_not_counted_as_coverage():
    g = ReportingGrid.eea(100_000.0, IBERIA)
    op = build_operator(g, depth=8, samples_per_axis=4)
    cells = np.unique(op.sample_cells)
    values = np.ones(cells.size)
    values[0] = np.nan
    mean, coverage = op.apply(values, cells)
    assert coverage.min() < 1.0
    assert np.nanmin(mean) == 1.0  # the finite samples still average to 1


def test_refining_the_lattice_converges():
    """The sample lattice approximates exact overlap; error falls as it is refined."""
    g = ReportingGrid.eea(10_000.0, (-3.0, 40.0, -2.0, 41.0))
    depth = 11  # cells ~3.2 km: squares are genuinely cut by cell boundaries
    fine = build_operator(g, depth, samples_per_axis=24)
    cells = np.unique(fine.sample_cells)
    rng = np.random.default_rng(0)
    field = rng.normal(size=cells.size)  # uncorrelated: the hardest case
    reference, _ = fine.apply(field, cells)

    errors = []
    for k in (2, 4, 8):
        mean, _ = build_operator(g, depth, samples_per_axis=k).apply(field, cells)
        errors.append(float(np.sqrt(np.nanmean((mean - reference) ** 2))))
    assert errors[0] > errors[1] > errors[2], errors


def test_apply_rejects_a_stack_of_fields():
    g = ReportingGrid.eea(100_000.0, IBERIA)
    op = build_operator(g, depth=8, samples_per_axis=2)
    cells = np.unique(op.sample_cells)
    with pytest.raises(ValueError, match="one value per cell"):
        op.apply(np.ones((3, cells.size)), cells)


# ------------------------------------------------- grids other than the EEA one


def test_utm_zone_of_known_places():
    assert utm_crs_for(-8.0, 50.0) == "EPSG:32629"   # Celtic Sea
    assert utm_crs_for(-3.0, 37.0) == "EPSG:32630"   # Sierra Nevada
    assert utm_crs_for(10.0, 52.0) == "EPSG:32632"   # the EPSG:3035 false origin
    assert utm_crs_for(151.2, -33.9) == "EPSG:32756"  # south of the equator


def test_utm_is_refused_outside_its_latitude_range():
    with pytest.raises(ValueError, match="-80..84"):
        utm_crs_for(0.0, 85.0)


def test_from_bounds_builds_a_utm_grid_aligned_to_the_crs_origin():
    crs = utm_crs_for(-8.0, 50.0)
    g = ReportingGrid.from_bounds(crs, 1000.0, (-9.0, 49.0, -7.0, 50.5))
    assert g.crs == crs
    assert g.resolution_m == 1000.0
    assert g.east_min % 1000.0 == 0.0 and g.north_min % 1000.0 == 0.0
    assert g.n_squares == g.n_east * g.n_north > 0
    e, n = g.square_centres()
    assert np.array_equal(g.index_of_projected(e, n), np.arange(g.n_squares))


def test_eea_delegates_to_from_bounds_and_still_checks_its_ladder():
    direct = ReportingGrid.from_bounds(EEA_CRS, 10_000.0, IBERIA)
    assert ReportingGrid.eea(10_000.0, IBERIA) == direct
    with pytest.raises(ValueError, match="EEA reference grid resolutions"):
        ReportingGrid.eea(2_000.0, IBERIA)
    # but an arbitrary resolution is fine on a plain projected grid
    assert ReportingGrid.from_bounds(EEA_CRS, 2_000.0, IBERIA).resolution_m == 2_000.0


def test_a_non_positive_resolution_is_refused():
    with pytest.raises(ValueError, match="resolution must be > 0"):
        ReportingGrid.from_bounds(EEA_CRS, 0.0, IBERIA)


def test_the_same_store_serves_two_different_projected_grids():
    """One operator per grid, one store: the point of deriving rather than storing."""
    bbox = (-4.0, 40.0, -3.0, 41.0)
    eea = ReportingGrid.eea(10_000.0, bbox)
    utm = ReportingGrid.from_bounds(utm_crs_for(-3.5, 40.5), 10_000.0, bbox)
    assert eea.crs != utm.crs

    op_eea = build_operator(eea, depth=10, samples_per_axis=6)
    op_utm = build_operator(utm, depth=10, samples_per_axis=6)
    cells = np.union1d(op_eea.sample_cells, op_utm.sample_cells)
    constant = np.full(cells.size, 12.25)

    for op in (op_eea, op_utm):
        mean, coverage = op.apply(constant, cells)
        answered = np.isfinite(mean)
        assert answered.any()
        assert np.allclose(mean[answered], 12.25)
        assert np.allclose(coverage[answered], 1.0)


def test_a_box_crossing_the_antimeridian_cannot_be_expressed_as_a_bbox():
    """Why a projected grid cannot answer a query across 180 degrees.

    (179, -1, -179, 1) is two degrees wide on the globe but inverted as bounds.
    Accepting it would silently build a grid over the 358 degrees not asked for.
    See examples/seamlessness.py, where HEALPix answers the same query as one set
    of cells.
    """
    with pytest.raises(ValueError, match="min < max"):
        ReportingGrid.from_bounds("EPSG:3857", 25_000.0, (179.0, -1.0, -179.0, 1.0))
    with pytest.raises(ValueError, match="min < max"):
        ReportingGrid.eea(10_000.0, (-5.0, 52.0, -5.0, 48.0))
