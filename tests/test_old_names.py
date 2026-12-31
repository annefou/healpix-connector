"""This package said ``depth`` until 0.8 and says ``level`` now. The old names still work."""

import warnings

import numpy as np
import pytest

from healpix_connector import conventions, cube, cube_files, indicators

CELLS = np.arange(8, dtype=np.uint64)
REC = {"taxon_id": "1", "taxon_name": "A", "decimalLongitude": -6.0, "decimalLatitude": 50.0,
       "eventDate": "2020-05-01", "coordinateUncertaintyInMeters": 10.0, "dataset_id": "d"}


def test_depth_is_still_accepted_as_a_keyword_with_a_warning():
    with pytest.warns(DeprecationWarning, match="'depth' is now 'level'"):
        old = conventions.cell_area_m2(depth=8)
    assert old == conventions.cell_area_m2(level=8) == conventions.cell_area_m2(8)
    with pytest.warns(DeprecationWarning):
        assert conventions.MAX_DEPTH == conventions.MAX_LEVEL


def test_both_names_at_once_are_refused():
    with pytest.raises(TypeError, match="old name 'depth'"):
        conventions.cell_size_m(level=8, depth=8)


def test_old_methods_and_attributes_give_the_same_answer():
    c = cube.build([REC], level=12)
    with pytest.warns(DeprecationWarning, match="at_depth"):
        old = c.at_depth(8, uncertainty=False)
    assert old.equals(c.at_level(8, uncertainty=False))
    with pytest.warns(DeprecationWarning):
        assert c.depth == c.level == 12
    with pytest.warns(DeprecationWarning):
        change = indicators.change(CELLS, CELLS[:4], depth=5)
    with pytest.warns(DeprecationWarning):
        assert change.at_depth(4).level == 4
    with pytest.warns(DeprecationWarning):
        assert np.array_equal(indicators.to_depth(CELLS, 5, 4), indicators.to_level(CELLS, 5, 4))


def test_the_new_names_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        c = cube.build([REC], level=12)
        c.at_level(8, uncertainty=False)
        assert c.level == 12


def test_a_cube_saved_before_the_change_still_opens(tmp_path):
    import zarr
    c = cube.build([REC], level=29)
    cube_files.write_zarr(c, tmp_path / "cube.zarr", level=10)
    root = zarr.open_group(tmp_path / "cube.zarr", mode="r+", use_consolidated=False)
    about = dict(root.attrs["cube"])
    about["depth"] = about.pop("level")
    root.attrs["cube"] = about
    zarr.consolidate_metadata(root.store)
    back = cube_files.read(tmp_path / "cube.zarr")
    assert back.level == 29 and back.table["n"].sum() == 1
