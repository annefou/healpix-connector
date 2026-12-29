# `healpix_connector.traits`

TRY plant trait exports on the HEALPix grid.

TRY (https://www.try-db.org, Max Planck Institute for Biogeochemistry, Jena) has
no API. Access is: register, choose trait ids, submit a request through the
portal, receive a request id, and download a file once it is approved. So this is
a **reader**, not a connector: whoever holds the request reads their own export
and nothing is mirrored here, the same arrangement the restricted ICES products
would use. The data is CC-BY-4.0, and every trait record carries its own
`Reference` that the licence obliges you to cite; `read` keeps it.

An export is a long table, and it is mostly *not* traits. Measured on `rtry`'s
two bundled requests: 150 trait rows in 1,782 (request 15160) and 107 in 4,627
(request 15161). The rest is ancillary data, which is where the coordinates live.
A trait measurement and its latitude, longitude, altitude and biome are separate
rows sharing an `ObservationID`, so the reader's real work is to gather each
observation back together. Somewhat over half of the trait rows can then be
placed on a cell (87 of 150 and 62 of 107); the rest have no usable coordinate and
are returned with `cell` set to None rather than dropped, because a trait value
without a location is still a trait value.

`ErrorRisk` is passed through and never filtered. It is TRY's own outlier
indicator, the distance to the trait mean in standard deviations, and it is not a
rare flag: 13 of 150 and 15 of 107 trait values in those two requests exceed three
standard deviations, which is 9 and 14 per cent. Filtering silently would discard
real measurements; not surfacing it at all would let them pass unnoticed. The
caller decides, as with OBIS's flags.

## `TraitTable`

Trait measurements from one TRY request, each with its ancillary context.

`records` is one dict per trait measurement. `unplaced` counts those with
no usable coordinate pair; they are present in `records` with `cell` None.

**Fields**

- `request_id`: `str | None`
- `depth`: `int | None`
- `records`: `list[dict]`
- `traits`: `dict`
- `n_ancillary_rows`: `int`

### `TraitTable.unplaced`

*Property*, `int`

Number of measurements without a cell.

### `TraitTable.cells`

```python
TraitTable.cells() -> np.ndarray
```

The distinct cells the placed measurements fall in, sorted.

## `read`

```python
read(path, *, depth: int | None=None, request_id: str | None=None) -> TraitTable
```

Read a TRY export, gathering each observation's ancillary rows onto it.

`depth` places every measurement that has a coordinate pair, on the WGS84
ellipsoid in NESTED order. Without it no cell is computed and `cell` is
None throughout.

## `by_cell`

```python
by_cell(table: TraitTable, trait_id: str | None=None) -> dict
```

Per-cell mean, count and outlier count for one trait.

The mean is unweighted: every measurement in a cell counts once, which is
what an equal-area cell makes meaningful. `n_outliers` counts measurements
whose `ErrorRisk` exceeds three standard deviations; they are *included*
in the mean, and reported so the caller can decide.
