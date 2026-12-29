# `healpix_connector.sources.climatedt`

Climate DT (DestinE, IFS-NEMO) as a source of cell values.

The dataset definition, the MARS request, the Polytope endpoint and the
sphere -> WGS84 correction all come from GRID4EARTH's healpix-convert
(`ClimateDTConverter`); nothing about the source is redefined here. This
module adds only what a connector needs on top of it:

* a whole month per request instead of one timestep, so a decade is 120
  requests rather than ~90,000;
* aggregation to monthly means;
* the correction restricted to the cells the caller asked for.

Climate DT is delivered on HEALPix depth 7 (nside 128) NESTED, but on a sphere,
while our cell ids are WGS84. healpix-convert leaves that difference uncorrected
by default and declares `nearest` as its resampler for these fields, offering
`PSFResampler` as an optional rigorous correction. Both are available here
through `method`, restricted to the caller's cells (`out_cell_ids`), which
is what makes a decade affordable. `nearest` is the default because PSF is a
deconvolution: on precipitation it overshoots into negative values (114 of 480
Iberian cells for a January mean), which a non-negative quantity cannot take.
PSF is therefore solved with healpix-resample's bounded fit (`clip`, >= 2026.10.2)
for the variables in `LOWER_BOUND`: the bound is imposed inside the solve, not by
clipping its result, and the number of cells held at it is reported per variable.
`bilinear_conservative` (added 2026-10-23, `healpix_connector.resampling`) is the
recommended method: it preserves the field's integral, cannot ring, and against an
exact polygon overlap it differs by 0.07 degC on average at depth 10. `nearest`
stays the default so that results made with v0.1.0 reproduce unchanged.
For generation 2 monthly means at depth 10 (stream `clmn`), see
`healpix_connector.sources.climatedt_monthly`.
Resampling is linear, so correcting the monthly mean is the same as correcting
every timestep and then averaging.

## `MonthConverter`

ClimateDTConverter over a whole month, with a filename-safe cache path.

Temporary (to move upstream): healpix-convert takes a single date and builds
its cache name from it, so a MARS date range - which Polytope accepts and
which the request itself already supports - cannot be cached. Only the file
name is changed here; the request is the converter's own.

### `MonthConverter.download`

```python
MonthConverter.download() -> Path
```

Fetch the GRIB if it is not already cached, and return its path.

### `MonthConverter.dataset`

```python
MonthConverter.dataset()
```

The GRIB as an xarray dataset, opened the way the converter opens it.

## `MonthlyMeans`

Monthly mean of each variable over `cell_ids` (depth-7 WGS84 cells).

**Fields**

- `year`: `int`
- `month`: `int`
- `cell_ids`: `np.ndarray`
- `values`: `dict[str, np.ndarray]`
- `method`: `str`
- `support_m`: `float`
- `filled_cells`: `np.ndarray`
- `clipped_cells`: `dict[str, int]`

### `MonthlyMeans.to_dataset`

```python
MonthlyMeans.to_dataset()
```

This month as a DGGS dataset with a one-step CF time axis (units as delivered).

Join months with `dggs_zarr.concat_time`; sample with `sample.from_dataset`.

## `MonthlySampler`

Monthly means of Climate DT variables over a fixed set of cells.

The sphere -> WGS84 resampler is built once (the grid does not change from
month to month) and reused, which is what makes a decade affordable.

`method="nearest"` is healpix-convert's declared resampler for these
fields. `method="psf"` uses its optional PSF correction instead; that one
can leave cells with too little kernel support, which healpix-resample's own
fallback fills, and on variables in `LOWER_BOUND` it is solved as a bounded
fit so that precipitation cannot go negative (see the module docstring).

### `MonthlySampler.month`

```python
MonthlySampler.month(year: int, month: int) -> MonthlyMeans
```

Monthly means of the requested variables for one month, on WGS84 cells.

## `month`

```python
month(year: int, month: int, variables: list[str], cell_ids, **kwargs) -> MonthlyMeans
```

One month for one set of cells; see `MonthlySampler` for a series.
