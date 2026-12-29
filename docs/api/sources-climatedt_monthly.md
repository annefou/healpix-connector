# `healpix_connector.sources.climatedt_monthly`

Climate DT generation 2 monthly means (stream `clmn`) as a source of cell values.

Generation 2 of the Climate DT (DestinE) publishes monthly means beside the hourly
`clte` stream, at both resolutions: `high` = HEALPix depth 10 (nside 1024, ~6.4 km)
and `standard` = depth 7 (nside 128, ~51 km), NESTED, **on a sphere**; historical
1990-2014 (activity `baseline`, experiment `hist`) and SSP3-7.0 2015-2049
(activity `projections`). Measured 2026-10-23 with IFS-FESOM (LUMI) and IFS-NEMO
(MareNostrum 5). healpix-convert's settings still describe generation 1 (`clte`,
depth 7, 2020-2039), which is why this source builds its own request.

What the monthly stream holds and what it does not (2026-10-23): `avg_2t`
(228004), `avg_tprate` (235055), `avg_2d` (235168) and the radiation fluxes;
**no monthly maximum or minimum temperature**. Parameters are requested by numeric
id and every returned message is checked: a short name can resolve to another field
(`mx2t24` came back as `avg_snswrfcs`, clear-sky short-wave radiation).

Facts about the service (endpoints, years, parameter ids, transfer size) are read from
`climatedt_gen2.json`, which records when they were measured; the code holds none.

Sphere -> WGS84: never by matching ids (the same id is ~0.1 deg of latitude away at
mid-latitudes). Default `bilinear_conservative` (see `healpix_connector.resampling`);
`nearest` reproduces a spherical-cell lookup of the nearest centre. MareNostrum 5
drops long transfers, so a year is fetched as one request per parameter and
half-year.

## `load_service`

```python
load_service(path: Path | None=None) -> dict
```

The measured facts about the service, from `climatedt_gen2.json` or `path`.

## `request`

```python
request(year: int, param: str, months, *, model: str, resolution: str='high', service: dict | None=None) -> dict
```

The Polytope request for `param` (a key of the service's `params`) over `months` of `year`.

## `check_message`

```python
check_message(meta: dict, *, param: str, year: int, depth: int, service: dict | None=None) -> int
```

Validate one GRIB message's metadata; return its month. Raises on any mismatch.

## `to_monthly_units`

```python
to_monthly_units(param: str, values: np.ndarray, year: int, month: int, service: dict | None=None) -> tuple[np.ndarray, str]
```

degC for temperatures; mm per month for the precipitation rate.

## `YearOfMonths`

Twelve monthly means of each parameter for one year, on WGS84 cells.

**Fields**

- `year`: `int`
- `cell_ids`: `np.ndarray`
- `values`: `dict`
- `units`: `dict`
- `valid_share`: `dict`
- `method`: `str`
- `depth`: `int`
- `requests`: `list`

### `YearOfMonths.to_dataset`

```python
YearOfMonths.to_dataset()
```

This year as a DGGS dataset with 12 monthly CF time steps.

Each parameter comes with `<param>_valid_share`. Join years with
`dggs_zarr.concat_time`; sample with `sample.from_dataset`.

## `MonthlyStreamSampler`

Monthly means of Climate DT generation 2 over fixed WGS84 cells, one year at a time.

`cell_ids` are WGS84 NESTED cells at the stream's depth (10 for `high`).
The source samples used are the spherical cells covering those cells plus a
one-cell ring, so the resampler sees every neighbour it needs.

### `MonthlyStreamSampler.year`

```python
MonthlyStreamSampler.year(year: int) -> YearOfMonths
```

Fetch, check and resample the twelve monthly means of `year`.
