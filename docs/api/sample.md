# `healpix_connector.sample`

Attach environmental values to cells and records, with their support,
valid time and uncertainty components.

A value is never returned bare. Every sample states:

- **support**: the depth it was taken at, and whether it was aggregated from a
  finer dataset or inherited from a coarser one (and, for a source coarser than
  its cells, the width of the source box, `support_m`);
- **valid time**: whether the record's date falls inside the dataset's period
  (a climatology's reference period) or, for a source with a time axis, which
  time step it falls in;
- **uncertainty**, kept as separate components: the spread the source itself
  reports inside the cell, and the spread across the cells the record's
  positional uncertainty covers.

Every source is a GRID4EARTH DGGS-Zarr dataset: one written to disk
(`open_source`) or one built in memory by a live source's `to_dataset`
(`from_dataset`). A time axis follows CF: a `time` coordinate whose
`bounds` attribute names a `(time, 2)` variable of start and (exclusive) end.

## `Source`

A converted dataset: its grid, its period and what its numbers mean.

**Fields**

- `dataset`: `object`
- `depth`: `int`
- `variable`: `str`
- `title`: `str`
- `doi`: `str | None`
- `license`: `str | None`
- `valid_time`: `str | None`
- `period`: `tuple[str, str] | None`
- `resampling_method`: `str | None`
- `support_m`: `float | None`
- `time_bounds`: `np.ndarray | None`

### `Source.has_time`

*Property*, `bool`

Whether the source has a time axis, rather than one period.

### `Source.cell_ids`

*Property*, `np.ndarray`

The source's cells, sorted.

### `Source.lookup`

```python
Source.lookup(name: str, cells, steps=None) -> np.ndarray
```

Values of `name` at `cells` (NaN where the source has no such cell).

For a source with a time axis, `steps` gives the time-step index of each
cell (one int, or one per cell); -1 means no step and yields NaN.

## `from_dataset`

```python
from_dataset(ds, variable: str | None=None, *, label: str | None=None) -> Source
```

A `Source` from a DGGS-Zarr dataset already open (or built in memory).

## `open_source`

```python
open_source(path, variable: str | None=None) -> Source
```

Open a DGGS-Zarr dataset and read the metadata a sample must carry.

## `sample_cells`

```python
sample_cells(src: Source, cells, depth: int, steps=None) -> dict
```

Sample a source at `cells` given at `depth`.

Depths are reconciled explicitly: a coarser source is **inherited** (the
parent's value, no new information), a finer source is **aggregated** (the
mean of the children present). Both are reported in `support`.

For a source with a time axis, `steps` is the time-step index of each cell
(see `time_step`).

## `date_interval`

```python
date_interval(date) -> tuple[np.datetime64, np.datetime64] | None
```

A Darwin Core `eventDate` (or a year) as [start, end) seconds; None if unknown.

Accepts `2019`, `2019-05`, `2019-05-01`, a timestamp (read to the day),
and ranges `2019-05-01/2019-05-09`, `2019-05-01/09` or, within one day,
`2019-05-01T10:00/12:00`. Raises ValueError on anything else, including a
range that ends before it starts.

## `time_step`

```python
time_step(date, src: Source) -> tuple[int, str]
```

For a source with a time axis: the step that contains the record's whole date.

Returns `(index, status)`; index -1 when there is none, because the date is
unknown, outside the source's steps, or spans several of them (a year against
monthly means). No step is chosen for a date that does not fit inside one.

## `time_status`

```python
time_status(date: str | int | None, src: Source) -> str
```

Where a record's date sits relative to the source's period (or its time steps).

The whole date counts: one that is only partly in the period, such as a range
that starts before it, is reported as `partly outside`. A date that cannot be
read is reported as such rather than raised, so one bad record does not stop
the rest.

## `sample_records`

```python
sample_records(records: list[dict], src: Source, depth: int) -> list[dict]
```

Attach a source's values to records that already carry cells.

Records must come from a connector's `to_cells`: each needs `cell` and,
for the positional component, `footprint_cells` and `footprint_known`.
For a source with a time axis, each record is sampled at the time step that
contains its `eventDate` (else its `year`); the step is reported as
`time_step`, and a record whose date fits no single step gets NaN.

## `provenance`

```python
provenance(src: Source, depth: int) -> dict
```

What a result must carry to be citable and reproducible.
