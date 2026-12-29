# `healpix_connector.sources.gridded`

A coarse regular grid sampled onto HEALPix cells.

When the source grid box is comparable to or larger than the target cell
(ERA5's 0.25 degrees against a depth-8 cell, say), binning is meaningless: a
cell contains no source pixels at all. The honest operation is to take the
value of the source box containing the cell's centre and to declare the
support as *the source box*, not the cell. `support_m` says so, and callers
carry it into the result rather than implying the value describes the cell.

## `CoarseSample`

Values taken at cell centres from a grid coarser than the cells.

**Fields**

- `cell_ids`: `np.ndarray`
- `value`: `np.ndarray`
- `support_m`: `float`
- `cell_width_m`: `float`
- `method`: `str`

### `CoarseSample.to_dataset`

```python
CoarseSample.to_dataset(depth: int, name: str, *, units: str, long_name: str | None=None, title: str | None=None, source_doi: str | None=None, license: str | None=None, period: tuple[str, str] | None=None, valid_time: str | None=None)
```

This sample as a DGGS dataset, ready for `sample.from_dataset`.

`support_m` travels with it, so every value sampled from it says that it
describes the source box rather than the cell.

## `sample_cells_from_grid`

```python
sample_cells_from_grid(values: np.ndarray, lon: np.ndarray, lat: np.ndarray, cell_ids: np.ndarray, depth: int, res_deg: float) -> CoarseSample
```

Value of the source box containing each cell's centre.

`values` has shape (len(lat), len(lon)) on a regular lon/lat grid.
