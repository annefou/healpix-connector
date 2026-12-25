"""The cell-id join used to place a resampler's output onto the cells asked for."""

import numpy as np
import pytest

from healpix_connector.resampling import take_by_cell


def test_same_set_in_a_different_order():
    """The usual case: every cell is there, the resampler returned them sorted."""
    want = np.array([40, 10, 30, 20], dtype=np.uint64)
    have = np.array([10, 20, 30, 40], dtype=np.uint64)
    values = np.array([1.0, 2.0, 3.0, 4.0])
    assert np.array_equal(take_by_cell(values, have, want), [4.0, 1.0, 3.0, 2.0])


def test_a_missing_cell_reads_nan_not_its_neighbour():
    """The case the bare searchsorted got wrong: cell 30 was not computed."""
    want = np.array([10, 20, 30, 40], dtype=np.uint64)
    have = np.array([10, 20, 40], dtype=np.uint64)
    values = np.array([1.0, 2.0, 4.0])
    out = take_by_cell(values, have, want)
    assert np.array_equal(out[[0, 1, 3]], [1.0, 2.0, 4.0])
    assert np.isnan(out[2])


def test_unsorted_source_cells():
    """searchsorted is only valid on a sorted array; the join sorts first."""
    want = np.array([10, 20, 30], dtype=np.uint64)
    have = np.array([30, 10, 20], dtype=np.uint64)
    values = np.array([3.0, 1.0, 2.0])
    assert np.array_equal(take_by_cell(values, have, want), [1.0, 2.0, 3.0])


def test_extra_cells_are_dropped():
    want = np.array([20], dtype=np.uint64)
    have = np.array([10, 20, 30], dtype=np.uint64)
    assert take_by_cell(np.array([1.0, 2.0, 3.0]), have, want) == np.array([2.0])


def test_leading_dimensions_are_kept():
    """A (time, cells) field keeps its time axis."""
    want = np.array([10, 20, 30], dtype=np.uint64)
    have = np.array([10, 30], dtype=np.uint64)
    values = np.array([[1.0, 3.0], [10.0, 30.0]])
    out = take_by_cell(values, have, want)
    assert out.shape == (2, 3)
    assert np.array_equal(out[:, [0, 2]], [[1.0, 3.0], [10.0, 30.0]])
    assert np.isnan(out[:, 1]).all()


@pytest.mark.parametrize("have,values", [(np.array([], np.uint64), np.array([]))])
def test_empty_source(have, values):
    want = np.array([10, 20], dtype=np.uint64)
    assert np.isnan(take_by_cell(values, have, want)).all()
