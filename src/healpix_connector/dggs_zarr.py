"""GRID4EARTH DGGS-Zarr metadata, matching healpix-convert's output.

The convention is healpix-convert's ``core/healpix_conventions.py`` and
``core/metadata.py`` - the public GRID4EARTH converter - against the external
spec it cites, zarr-conventions/dggs v1. Group attributes carry the dggs v1
declaration; a scalar ``crs`` variable carries the CF HEALPix grid mapping; the
cell-id coordinate is ``cell_ids`` with the CF ``healpix_index`` standard name;
every data variable points at ``crs`` through ``grid_mapping`` and at the cell
ids through ``coordinates`` (xarray emits the latter itself on encode, so it is
not set here: setting it in both attrs and encoding is an error).

Other HEALPix-Zarr writers in this space use a shorter form - ``grid_name``,
``level``, and a plain ``"WGS84"`` string, all on the cell-ids array rather than
on the group. That carries the same four facts but is not the GRID4EARTH
convention and is not what this module emits.
"""

from __future__ import annotations

from healpix_connector.conventions import (
    ELLIPSOID,
    INDEXING_SCHEME,
    INVERSE_FLATTENING,
    SEMI_MAJOR_AXIS_M,
    _was_depth,
)

DGGS_CONVENTION = {
    "uuid": "7b255807-140c-42ca-97f6-7a1cfecdbc38",
    "name": "dggs",
    "schema_url": "https://raw.githubusercontent.com/zarr-conventions/dggs/refs/tags/v1/schema.json",
    "spec_url": "https://github.com/zarr-conventions/dggs/blob/v1/README.md",
    "description": "Discrete Global Grid Systems convention for zarr",
}

# The CF HEALPix grid mapping is CF 1.13 and later. healpix-convert writes this
# in the root group only, so that it cannot go stale in a child; every dataset
# here is written as a single root group, which satisfies that.
CF_CONVENTIONS = "CF-1.13"

# healpix-convert normalises the ellipsoid name to upper case; the dggs v1 schema
# only types it as a string, so the case comes from the converter, not the spec.
# Built from conventions, so the metadata we publish and the figures we compute
# are the same ellipsoid by construction.
WGS84 = {
    "name": ELLIPSOID,
    "semi_major_axis": SEMI_MAJOR_AXIS_M,
    "inverse_flattening": INVERSE_FLATTENING,
}


@_was_depth
def dggs_attrs(level: int) -> dict:
    """Group attributes declaring a NESTED WGS84 HEALPix grid at ``level``."""
    return {
        "Conventions": CF_CONVENTIONS,
        "zarr_conventions": [DGGS_CONVENTION],
        "dggs": {
            "name": "healpix",
            "refinement_level": int(level),
            "indexing_scheme": "nested",
            "ellipsoid": dict(WGS84),
            "spatial_dimension": "cells",
            "coordinate": "cell_ids",
            "compression": "none",
        },
    }


@_was_depth
def cell_dataset(cell_ids, level: int, variables: dict, attrs: dict, *, time_bounds=None):
    """A DGGS-Zarr dataset of ``variables`` over ``cell_ids`` (sorted on the way in).

    ``variables`` maps a name to ``(values, var_attrs)``; values are ``(cells,)``
    or, when ``time_bounds`` (``(T, 2)`` start and exclusive end) is given,
    ``(time, cells)``. The time axis follows CF: ``time`` is each step's start and
    its ``bounds`` attribute names ``time_bnds``. Every variable gets ``grid_mapping``.
    """
    import numpy as np
    import xarray as xr

    ids = np.asarray(cell_ids, dtype=np.uint64)
    order = np.argsort(ids, kind="stable")
    if np.any(np.diff(ids[order].astype(np.int64)) == 0):
        raise ValueError("cell_ids must be unique")
    data = {}
    for name, (v, va) in variables.items():
        v = np.asarray(v)
        if v.ndim == 2 and time_bounds is None:
            raise ValueError(f"{name} has a time axis but no time_bounds were given")
        data[name] = (("cells",) if v.ndim == 1 else ("time", "cells"), v[..., order],
                      {**va, "grid_mapping": "crs"})
    data["crs"] = ((), np.int8(0), cf_grid_mapping_attrs(level))
    coords = {"cell_ids": ("cells", ids[order], {"standard_name": "healpix_index", "units": "1"})}
    if time_bounds is not None:
        tb = np.asarray(time_bounds, dtype="datetime64[ns]")
        coords["time"] = ("time", tb[:, 0], {"bounds": "time_bnds", "standard_name": "time"})
        data["time_bnds"] = (("time", "bnds"), tb)
    ds = xr.Dataset(data, coords=coords)
    ds.attrs.update(dggs_attrs(level))
    ds.attrs.update(attrs)
    return ds


def concat_time(datasets):
    """Join datasets built by :func:`cell_dataset` (same cells) along time, in time order.

    Variables without a time axis (a per-cell flag, ``crs``) are taken from the first.
    """
    import numpy as np
    import xarray as xr

    first = datasets[0]["cell_ids"].values
    if any(not np.array_equal(d["cell_ids"].values, first) for d in datasets[1:]):
        raise ValueError("datasets cover different cells")
    out = xr.concat(datasets, dim="time", data_vars="minimal", coords="minimal",
                    compat="override", combine_attrs="override").sortby("time")
    if np.unique(out["time"].values).size != out.sizes["time"]:
        raise ValueError("the same time step appears twice")
    return out


def month_bounds(year: int, months) -> "np.ndarray":
    """``(len(months), 2)`` start and exclusive end of each month of ``year``."""
    import numpy as np

    starts = np.array([f"{year}-{m:02d}" for m in months], dtype="datetime64[M]")
    return np.stack([starts, starts + np.timedelta64(1, "M")], axis=1).astype("datetime64[s]")


@_was_depth
def cf_grid_mapping_attrs(level: int) -> dict:
    """Attributes of the scalar ``crs`` grid-mapping variable."""
    return {
        "grid_mapping_name": "healpix",
        "refinement_level": int(level),
        "indexing_scheme": "nested",
        "reference_ellipsoid_name": "WGS84",
        "semi_major_axis": WGS84["semi_major_axis"],
        "inverse_flattening": WGS84["inverse_flattening"],
    }


# The STAC raster extension, which is where an asset declares what its bands
# hold. Note the spelling difference from CF, which catches people out: CF uses
# ``units`` on the variable, the raster extension uses ``unit`` on the band.
RASTER_EXTENSION = "https://stac-extensions.github.io/raster/v1.1.0/schema.json"

# Not data: the grid mapping and the CF time bounds.
_NOT_A_BAND = ("crs", "time_bnds")


def raster_bands(ds) -> list[dict]:
    """``raster:bands`` for a DGGS dataset's data variables, from the dataset itself.

    Derived rather than written by hand, so the catalogue cannot drift from the
    store it describes. A consumer can then learn a band's unit without opening
    the data, which is the whole point of a catalogue; the CF ``units`` attribute
    on the variable remains the authoritative copy, because it travels with the
    bytes when a store is moved or handed on without its STAC item.

    ``scale`` and ``offset`` are left out deliberately: these variables hold
    physical values already, and the extension defaults them to 1 and 0, so
    stating them would only invite the question of whether they have been applied.
    """
    bands = []
    for name, v in ds.data_vars.items():
        if name in _NOT_A_BAND:
            continue
        band = {"name": str(name), "data_type": str(v.dtype)}
        for key, field in (("units", "unit"), ("long_name", "description")):
            if v.attrs.get(key):
                band[field] = str(v.attrs[key])
        if v.dtype.kind == "f":
            # the stores are written with NaN as the fill value
            band["nodata"] = "nan"
        bands.append(band)
    return bands
