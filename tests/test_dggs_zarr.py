"""The DGGS-Zarr metadata we write, checked on the stored Zarr.

The convention is healpix-convert's (``core/healpix_conventions.py`` and
``core/metadata.py``), against the spec it cites, zarr-conventions/dggs v1.
These assert the *written* metadata, because that is what a reader sees.
"""

import json

import numpy as np
import pytest

from healpix_connector import dggs_zarr
from healpix_connector.dggs_zarr import (
    CF_CONVENTIONS,
    DGGS_CONVENTION,
    WGS84,
    cell_dataset,
    cf_grid_mapping_attrs,
    dggs_attrs,
)

DEPTH = 7


@pytest.fixture
def written(tmp_path):
    """A one-variable dataset written to Zarr v3, as {node path: metadata}."""
    ds = cell_dataset(
        np.array([9, 2, 5], dtype=np.uint64), DEPTH,
        {"temp": (np.array([1.0, 2.0, 3.0]), {"units": "degC"})},
        {"title": "conformance probe"},
    )
    store = tmp_path / "t.zarr"
    ds.to_zarr(store, mode="w", zarr_format=3, consolidated=False)
    return {
        (p.relative_to(store).parent.as_posix() or "."): json.loads(p.read_text())
        for p in store.rglob("zarr.json")
    }


def test_the_dggs_v1_convention_is_declared_verbatim(written):
    declared = written["."]["attributes"]["zarr_conventions"]
    assert declared == [DGGS_CONVENTION]
    assert DGGS_CONVENTION["uuid"] == "7b255807-140c-42ca-97f6-7a1cfecdbc38"
    assert DGGS_CONVENTION["name"] == "dggs"
    assert "zarr-conventions/dggs/refs/tags/v1/schema.json" in DGGS_CONVENTION["schema_url"]
    assert DGGS_CONVENTION["spec_url"].endswith("/dggs/blob/v1/README.md")


def test_the_dggs_block_carries_every_field_the_v1_schema_requires(written):
    dggs = written["."]["attributes"]["dggs"]
    # required by $defs/dggsProperties
    for field in ("name", "refinement_level", "spatial_dimension"):
        assert field in dggs, field
    assert dggs["name"] == "healpix"
    assert dggs["refinement_level"] == DEPTH
    assert dggs["spatial_dimension"] == "cells"
    assert dggs["coordinate"] == "cell_ids"
    assert dggs["compression"] == "none"
    # NESTED only: the hierarchical join relies on parent = cell >> 2.
    assert dggs["indexing_scheme"] == "nested"


def test_the_ellipsoid_is_wgs84_and_spelled_as_the_schema_names_it(written):
    ell = written["."]["attributes"]["dggs"]["ellipsoid"]
    assert ell == WGS84
    # $defs/ellipsoidObject spells it with underscores; semimajor_axis is not a
    # field of the v1 schema.
    assert "semi_major_axis" in ell and "semimajor_axis" not in ell
    assert ell["semi_major_axis"] == 6378137.0
    assert ell["inverse_flattening"] == pytest.approx(298.257223563)


def test_the_root_group_declares_the_cf_version(written):
    """The CF HEALPix grid mapping is CF 1.13+, declared once in the root group."""
    assert written["."]["attributes"]["Conventions"] == CF_CONVENTIONS == "CF-1.13"


def test_the_crs_variable_carries_the_cf_healpix_grid_mapping(written):
    crs = written["crs"]["attributes"]
    assert crs == cf_grid_mapping_attrs(DEPTH)
    assert crs["grid_mapping_name"] == "healpix"
    assert crs["refinement_level"] == DEPTH
    assert crs["indexing_scheme"] == "nested"
    assert crs["reference_ellipsoid_name"] == "WGS84"


def test_the_two_ellipsoid_spellings_agree(written):
    """The dggs block and the CF grid mapping must not disagree with each other."""
    at = written["."]["attributes"]
    assert at["dggs"]["ellipsoid"]["name"] == written["crs"]["attributes"]["reference_ellipsoid_name"]


def test_the_cell_ids_coordinate_is_cf_named(written):
    at = written["cell_ids"]["attributes"]
    assert at["standard_name"] == "healpix_index"
    assert at["units"] == "1"


def test_a_data_variable_points_at_both_the_grid_mapping_and_the_cell_ids(written):
    """``coordinates`` is xarray's own encoding; without it a reader cannot tell
    that cell_ids is an auxiliary coordinate rather than another data array."""
    at = written["temp"]["attributes"]
    assert at["grid_mapping"] == "crs"
    assert at["coordinates"] == "cell_ids"
    assert at["units"] == "degC"


def test_cells_are_stored_in_ascending_cell_id_order():
    ds = cell_dataset(np.array([9, 2, 5], dtype=np.uint64), DEPTH,
                      {"temp": (np.array([1.0, 2.0, 3.0]), {})}, {})
    assert ds.cell_ids.values.tolist() == [2, 5, 9]
    assert ds.temp.values.tolist() == [2.0, 3.0, 1.0]  # values follow their cells


def test_duplicate_cell_ids_are_refused():
    with pytest.raises(ValueError, match="unique"):
        cell_dataset(np.array([2, 2], dtype=np.uint64), DEPTH,
                     {"temp": (np.array([1.0, 2.0]), {})}, {})


def test_dggs_attrs_and_the_written_group_agree():
    """dggs_attrs is used directly by sources that build their own Dataset."""
    a = dggs_attrs(DEPTH)
    assert a["Conventions"] == CF_CONVENTIONS
    assert a["dggs"]["ellipsoid"]["name"] == "WGS84"


# ------------------------------------------------------------ raster:bands


def _dataset():
    from healpix_connector.binning import bin_to_cells
    from healpix_connector.sources import chelsa

    lon = np.arange(-3.9958, -3.0, 1 / 120)
    lat = np.arange(40.9958, 40.0, -1 / 120)
    values = np.full((lat.size, lon.size), 14.5)
    return chelsa.to_dataset(bin_to_cells(values, lon, lat, 8, 1 / 120), 1)


def test_every_data_variable_becomes_a_band():
    ds = _dataset()
    bands = dggs_zarr.raster_bands(ds)
    expected = [v for v in ds.data_vars if v not in ("crs", "time_bnds")]
    assert [b["name"] for b in bands] == [str(v) for v in expected]


def test_the_grid_mapping_is_not_a_band():
    ds = _dataset()
    names = [b["name"] for b in dggs_zarr.raster_bands(ds)]
    assert "crs" not in names


def test_the_band_unit_is_the_variables_cf_unit():
    """The catalogue must not disagree with the store it describes."""
    ds = _dataset()
    for band in dggs_zarr.raster_bands(ds):
        assert band["unit"] == ds[band["name"]].attrs["units"]


def test_the_band_field_is_unit_not_units():
    """CF spells it ``units`` on the variable, the raster extension ``unit``."""
    ds = _dataset()
    for band in dggs_zarr.raster_bands(ds):
        assert "units" not in band
        assert "unit" in band


def test_float_bands_declare_nan_as_nodata_and_integer_bands_do_not():
    ds = _dataset()
    for band in dggs_zarr.raster_bands(ds):
        if ds[band["name"]].dtype.kind == "f":
            assert band["nodata"] == "nan"
        else:
            assert "nodata" not in band


def test_scale_and_offset_are_left_out():
    """The values are physical already; the extension defaults them to 1 and 0."""
    ds = _dataset()
    for band in dggs_zarr.raster_bands(ds):
        assert "scale" not in band
        assert "offset" not in band


def test_the_stac_item_declares_the_raster_extension_and_its_bands():
    from healpix_connector.sources import chelsa

    ds = _dataset()
    item = chelsa.stac_item(ds, "x.zarr", (-4.0, 40.0, -3.0, 41.0))
    assert dggs_zarr.RASTER_EXTENSION in item["stac_extensions"]
    bands = item["assets"]["data"]["raster:bands"]
    assert bands == dggs_zarr.raster_bands(ds)
    # the point of the exercise: a unit is discoverable without opening the store
    assert all("unit" in b for b in bands)
