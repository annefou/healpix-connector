# `healpix_connector.resampling`

Conservative bilinear resampling onto a fixed set of WGS84 cells.

healpix-resample's `BilinearResampler` in `conservative=True` mode spreads each
source sample over its four nearest target cells with weights that sum to one per
sample, so a field's integral is preserved exactly. For an *intensive* field
(temperature, a rate, a reflectance) the conservative result is a sum of
`value x area`; the cell mean is that sum divided by the same operator applied to
the valid samples' areas. Missing samples (NaN: land, cloud, a gap) are excluded
from both, so the mean is over the valid samples only, and the valid share is
reported per cell.

Why this one: when source and target cells are about the same size (Climate DT at
depth 7 or 10 onto WGS84 cells of the same depth, a 0.05 deg grid onto depth 10),
binning by sample centre (`ConservativeResampler`, `GroupByResampler`) leaves
some cells with two samples and others with none, and `nearest` copies one
sample. PSF is a deconvolution and rings below zero on non-negative fields. Tested
against an exact polygon overlap (2026-10-23, Anatolia, depth 10): mean absolute
difference 0.07 degC for Climate DT 2 m temperature (sphere -> WGS84), 0.09 degC and
0.05 mm for WorldClim bio9 and bio14, regional means preserved, every cell filled;
taking the Climate DT value of the cell with the same id instead (no correction)
gives 0.80 degC on average and 6.7 degC at the 99th percentile.

## `take_by_cell`

```python
take_by_cell(values, have, want) -> np.ndarray
```

`values` (..., len(have)) placed onto the cells `want`, NaN where absent.

A join **by cell id**, not by position. A resampler is free to return a set of
cells that is not the `out_cell_ids` it was given: ordered differently, or
short of the cells its kernel could not compute. A bare `searchsorted` would
then hand back the neighbouring cell's value, which is wrong and silent,
whereas a cell that is genuinely absent must read NaN.

## `BilinearConservative`

Operator from fixed source samples (geodetic lon/lat) onto fixed WGS84 cells.

`area` is each sample's footprint (1 for equal-area cells such as a HEALPix
source; `cos(lat)` for a regular lon/lat grid). Build once, apply to many
fields: `mean, valid_share = op(values)`; `values` may be `(N,)` or
`(B, N)`.
