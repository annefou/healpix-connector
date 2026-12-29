# `healpix_connector.cells`

Records to HEALPix cells, with positional-uncertainty footprints.

## `assign_cells`

```python
assign_cells(lon, lat, depth: int) -> np.ndarray
```

WGS84 NESTED cell of each point (NaN coordinates are not allowed).

## `footprint_cells`

```python
footprint_cells(lon: float, lat: float, radius_m: float | None, depth: int) -> tuple[np.ndarray, bool]
```

Cells covered by a record's uncertainty disc.

Returns `(cells, known)`. With no stated uncertainty the footprint is the
record's own cell and `known` is False, so callers can flag it rather than
silently treating the point as exact.
