# `healpix_connector.dggs_zarr`

GRID4EARTH DGGS-Zarr metadata, matching healpix-convert's output.

The convention is healpix-convert's `core/healpix_conventions.py` and
`core/metadata.py` - the public GRID4EARTH converter - against the external
spec it cites, zarr-conventions/dggs v1. Group attributes carry the dggs v1
declaration; a scalar `crs` variable carries the CF HEALPix grid mapping; the
cell-id coordinate is `cell_ids` with the CF `healpix_index` standard name;
every data variable points at `crs` through `grid_mapping` and at the cell
ids through `coordinates` (xarray emits the latter itself on encode, so it is
not set here: setting it in both attrs and encoding is an error).

Other HEALPix-Zarr writers in this space use a shorter form - `grid_name`,
`level`, and a plain `"WGS84"` string, all on the cell-ids array rather than
on the group. That carries the same four facts but is not the GRID4EARTH
convention and is not what this module emits.

## `dggs_attrs`

```python
dggs_attrs(depth: int) -> dict
```

Group attributes declaring a NESTED WGS84 HEALPix grid at `depth`.

## `cell_dataset`

```python
cell_dataset(cell_ids, depth: int, variables: dict, attrs: dict, *, time_bounds=None)
```

A DGGS-Zarr dataset of `variables` over `cell_ids` (sorted on the way in).

`variables` maps a name to `(values, var_attrs)`; values are `(cells,)`
or, when `time_bounds` (`(T, 2)` start and exclusive end) is given,
`(time, cells)`. The time axis follows CF: `time` is each step's start and
its `bounds` attribute names `time_bnds`. Every variable gets `grid_mapping`.

## `concat_time`

```python
concat_time(datasets)
```

Join datasets built by `cell_dataset` (same cells) along time, in time order.

Variables without a time axis (a per-cell flag, `crs`) are taken from the first.

## `month_bounds`

```python
month_bounds(year: int, months) -> 'np.ndarray'
```

`(len(months), 2)` start and exclusive end of each month of `year`.

## `cf_grid_mapping_attrs`

```python
cf_grid_mapping_attrs(depth: int) -> dict
```

Attributes of the scalar `crs` grid-mapping variable.

## `raster_bands`

```python
raster_bands(ds) -> list[dict]
```

`raster:bands` for a DGGS dataset's data variables, from the dataset itself.

Derived rather than written by hand, so the catalogue cannot drift from the
store it describes. A consumer can then learn a band's unit without opening
the data, which is the whole point of a catalogue; the CF `units` attribute
on the variable remains the authoritative copy, because it travels with the
bytes when a store is moved or handed on without its STAC item.

`scale` and `offset` are left out deliberately: these variables hold
physical values already, and the extension defaults them to 1 and 0, so
stating them would only invite the question of whether they have been applied.
