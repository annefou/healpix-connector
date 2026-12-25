"""HEALPix cells onto the EEA reference grid."""

import numpy as np
import pytest

from healpix_connector.reporting import (
    EEA_CRS,
    ReportingGrid,
    build_operator,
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
