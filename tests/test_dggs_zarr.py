"""The DGGS-Zarr metadata we write, checked on the stored Zarr.

The convention is healpix-convert's (``core/healpix_conventions.py`` and
``core/metadata.py``), against the spec it cites, zarr-conventions/dggs v1.
These assert the *written* metadata, because that is what a reader sees.
"""

import json

import numpy as np
import pytest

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
