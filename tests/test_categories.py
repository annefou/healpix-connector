"""Categorical binning: class fractions per cell, and their exact roll-up.

A class code is a label. These tests pin that it is never averaged, that a cell
reports what share of its area each class covers, and that the roll-up is exact
rather than a vote.
"""

import numpy as np
import pytest

from healpix_connector.binning import (
    bin_categories_to_cells,
    bin_to_cells,
    coarsen_categories,
)

RES = 1 / 120


def _grid(n_lon=120, n_lat=120):
    return np.arange(-4.0, -4.0 + n_lon * RES, RES), np.arange(41.0, 41.0 - n_lat * RES, -RES)


def _blocks(n_lon=120, n_lat=120, classes=(11, 22, 33, 44)):
    """A field of large blocks, so cells genuinely straddle class boundaries."""
    lon, lat = _grid(n_lon, n_lat)
    codes = np.empty((lat.size, lon.size), dtype=np.int32)
    for j in range(lat.size):
        for i in range(lon.size):
            codes[j, i] = classes[(j // 30) % 2 * 2 + (i // 30) % 2]
    return codes, lon, lat


def test_fractions_sum_to_one_in_every_cell():
    codes, lon, lat = _blocks()
    st = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=4)
    total = np.bincount(st.cell_index, weights=st.fraction, minlength=st.n_cells)
    assert np.allclose(total, 1.0, rtol=1e-12, atol=0)


def test_only_the_classes_present_appear_and_none_is_invented():
    codes, lon, lat = _blocks()
    st = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=4)
    assert set(st.classes.tolist()) == {11, 22, 33, 44}
    # the reduction groups labels; it never produces a value between two of them
    assert np.isin(st.classes, np.unique(codes)).all()


def test_a_uniform_field_is_one_class_at_full_share():
    lon, lat = _grid()
    codes = np.full((lat.size, lon.size), 7, dtype=np.int32)
    st = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=2)
    assert st.classes.tolist() == [7]
    assert np.allclose(st.fraction, 1.0)
    code, frac = st.dominant()
    assert np.all(code == 7) and np.allclose(frac, 1.0)


def test_dominant_is_the_largest_share_and_ties_break_on_the_code():
    codes, lon, lat = _blocks()
    st = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=4)
    code, frac = st.dominant()
    assert code.size == frac.size == st.n_cells
    for i in range(st.n_cells):
        here = st.cell_index == i
        assert frac[i] == pytest.approx(st.fraction[here].max())
        best = st.fraction[here].max()
        tied = st.classes[st.class_index[here][st.fraction[here] == best]]
        assert code[i] == tied.max()


def test_richness_counts_the_classes_in_a_cell():
    codes, lon, lat = _blocks()
    st = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=4)
    assert st.richness.sum() == st.cell_index.size
    assert st.richness.min() >= 1
    assert st.richness.max() <= st.classes.size


def test_fraction_of_a_class_is_dense_and_zero_where_absent():
    codes, lon, lat = _blocks()
    st = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=4)
    f = st.fraction_of(22)
    assert f.shape == (st.n_cells,)
    assert ((f >= 0) & (f <= 1)).all()
    assert st.fraction_of(999).max() == 0.0  # a class that is not in the legend


def test_nodata_lowers_coverage_rather_than_becoming_a_class():
    codes, lon, lat = _blocks()
    codes = codes.copy()
    codes[:30, :] = -9999
    st = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=4, nodata=-9999)
    assert -9999 not in st.classes.tolist()
    assert st.coverage.min() < st.coverage.max()


def test_every_pixel_nodata_is_refused():
    lon, lat = _grid()
    codes = np.full((lat.size, lon.size), -1, dtype=np.int32)
    with pytest.raises(ValueError, match="every pixel is nodata"):
        bin_categories_to_cells(codes, lon, lat, 9, RES, nodata=-1)


def test_the_shape_check_matches_the_continuous_reduction():
    codes, lon, lat = _blocks(n_lon=150, n_lat=90)   # rectangular, so .T really differs
    assert codes.shape == (lat.size, lon.size)
    with pytest.raises(ValueError, match="codes shape"):
        bin_categories_to_cells(codes.T, lon, lat, 9, RES)


# -------------------------------------------------------- the exact roll-up


def test_coarsening_fractions_equals_binning_at_the_coarse_depth():
    codes, lon, lat = _blocks()
    fine = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=4)
    for depth in (8, 7, 6):
        direct = bin_categories_to_cells(codes, lon, lat, depth, RES, oversample=4)
        rolled = coarsen_categories(fine, depth)
        assert np.array_equal(rolled.cell_ids, direct.cell_ids)
        assert np.array_equal(rolled.classes, direct.classes)
        for code in direct.classes:
            assert np.allclose(rolled.fraction_of(code), direct.fraction_of(code),
                               rtol=1e-11, atol=1e-13)
        assert np.allclose(rolled.coverage, direct.coverage, rtol=1e-12, atol=0)


def test_rolling_up_one_depth_at_a_time_matches_going_straight_there():
    codes, lon, lat = _blocks()
    fine = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=4)
    step = coarsen_categories(coarsen_categories(fine, 8), 7)
    jump = coarsen_categories(fine, 7)
    assert np.array_equal(step.cell_ids, jump.cell_ids)
    for code in jump.classes:
        assert np.allclose(step.fraction_of(code), jump.fraction_of(code),
                           rtol=1e-11, atol=1e-13)


def test_a_majority_vote_of_the_children_is_a_different_answer():
    """Why fractions and not a vote: the majority of majorities can be wrong."""
    codes, lon, lat = _blocks()
    fine = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=4)
    direct = bin_categories_to_cells(codes, lon, lat, 7, RES, oversample=4)
    rolled = coarsen_categories(fine, 7)

    truth, _ = direct.dominant()
    assert np.array_equal(rolled.dominant()[0], truth)   # fractions agree

    # the vote: each child's dominant, then the most common per parent
    child_code, _ = fine.dominant()
    parent = fine.cell_ids >> np.uint64(4)
    voted = np.empty(direct.cell_ids.size, dtype=truth.dtype)
    for i, pid in enumerate(direct.cell_ids):
        votes = child_code[parent == pid]
        vals, counts = np.unique(votes, return_counts=True)
        voted[i] = vals[np.argmax(counts)]
    assert not np.array_equal(voted, truth)


def test_coarsen_categories_refuses_to_go_finer():
    codes, lon, lat = _blocks()
    fine = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=2)
    with pytest.raises(ValueError, match="coarser depth"):
        coarsen_categories(fine, 10)
    assert coarsen_categories(fine, 9) is fine


def test_the_two_reductions_see_the_same_cells():
    """The categorical and continuous paths share _samples, so they must agree."""
    codes, lon, lat = _blocks()
    cat = bin_categories_to_cells(codes, lon, lat, 9, RES, oversample=4)
    con = bin_to_cells(codes.astype(float), lon, lat, 9, RES, oversample=4)
    assert np.array_equal(cat.cell_ids, con.cell_ids)
    assert np.allclose(cat.coverage, con.coverage, rtol=1e-12, atol=0)
