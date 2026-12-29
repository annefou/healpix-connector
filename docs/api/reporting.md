# `healpix_connector.reporting`

HEALPix cells onto a projected reporting grid (the EEA reference grid, and the like).

Reporting is asked for on fixed, projected, square grids - the EEA reference
grid at 1 km, 10 km and 100 km, national grids, and so on - while the store here
is ellipsoidal HEALPix. This module turns one into the other.

The point of doing it this way is that the mapping is **static**: a reporting
grid's squares never move, so the operator from cells to squares is built once
per `(depth, grid)`, cached, and then reused for every variable, every time
step and every scenario. Only the cheap part, a grouped sum, is paid per
request. That is what makes one stored cube able to serve many reporting grids
instead of one stored product per grid.

Both grids are equal-area - HEALPix by construction, the EEA grid because
ETRS89-LAEA (EPSG:3035) is a Lambert azimuthal equal-area projection - so a
uniform lattice of sample points in projected coordinates is also a uniform
sample *by area*. The mean over those samples is therefore an unbiased estimate
of the area-weighted mean of the field over the square, with no latitude
weighting anywhere. Accuracy is set by `samples_per_axis`: only squares cut by
a cell boundary are affected, and their error falls as the lattice is refined
(`tests/test_reporting.py` measures that convergence; the accuracy actually
reached against a direct per-grid conversion is measured in
`examples/eea_reporting_grid.py`).

A square whose cells are missing from the store reads NaN, and `coverage`
says what fraction of it was answered - never a neighbouring square's value.

## `ReportingGrid`

An axis-aligned square grid in a projected CRS.

`east_min`/`north_min` are the lower-left corner of square (0, 0), and
squares are numbered row-major from there: `index = row * n_east + col`,
with `row` counted northwards.

**Fields**

- `crs`: `str`
- `resolution_m`: `float`
- `east_min`: `float`
- `north_min`: `float`
- `n_east`: `int`
- `n_north`: `int`

### `ReportingGrid.n_squares`

*Property*, `int`

Number of squares in the grid.

### `ReportingGrid.eea`

```python
ReportingGrid.eea(resolution_m: float, bbox: tuple[float, float, float, float], densify: int=50) -> 'ReportingGrid'
```

The EEA reference grid squares covering a lon/lat `bbox`.

Only the three published EEA resolutions are accepted, because a square
that is not on that ladder has no EEA cell code and reporting against it
would be a different grid wearing the same name.

### `ReportingGrid.from_bounds`

```python
ReportingGrid.from_bounds(crs: str, resolution_m: float, bbox: tuple[float, float, float, float], densify: int=50) -> 'ReportingGrid'
```

Square grid in `crs` covering a lon/lat `bbox`, aligned to the CRS origin.

`bbox` is (lon_min, lat_min, lon_max, lat_max). The projected bounds are
taken from a densified outline of the box, not just its corners, because a
lon/lat box does not map to a rectangle in a projected CRS; they are then
snapped outwards onto whole multiples of `resolution_m`, which is the
alignment the EEA reference grid uses and the one that makes a square's
corner reconstructible from its index alone.

`crs` should be equal-area or very nearly so over the box: the operator
samples each square on a uniform lattice in projected coordinates and
averages, which estimates the area-weighted mean only if equal projected
area means equal true area. That holds for ETRS89-LAEA by construction and
for UTM to within its ~0.04% scale distortion inside a zone; it does not
hold for Web Mercator, where it would weight high latitudes wrongly.

### `ReportingGrid.square_centres`

```python
ReportingGrid.square_centres() -> tuple[np.ndarray, np.ndarray]
```

Easting and northing of every square's centre, row-major.

### `ReportingGrid.cell_codes`

```python
ReportingGrid.cell_codes() -> np.ndarray
```

EEA grid cell codes, row-major, e.g. `10kmE400N300`.

### `ReportingGrid.index_of_projected`

```python
ReportingGrid.index_of_projected(easting: np.ndarray, northing: np.ndarray) -> np.ndarray
```

Square index of each projected point; -1 for points outside the grid.

## `utm_crs_for`

```python
utm_crs_for(lon: float, lat: float) -> str
```

EPSG code of the UTM zone containing `(lon, lat)`.

32600 + zone north of the equator, 32700 + zone south of it. Equal-area is
not exact in UTM, but its scale error inside a zone is about 0.04%, which is
far below the sampling error of any reporting aggregation.

## `CellToGrid`

A built operator mapping HEALPix cells at `depth` onto `grid`'s squares.

Build it once and keep it: it depends only on the geometry, not on any data,
so the same operator serves every variable and every time step. `apply` is
then a grouped sum over `sample_cells`.

**Fields**

- `depth`: `int`
- `grid`: `ReportingGrid`
- `samples_per_axis`: `int`
- `sample_square`: `np.ndarray`
- `sample_cells`: `np.ndarray`

### `CellToGrid.samples_per_square`

*Property*, `int`

Number of points sampled in each square.

### `CellToGrid.apply`

```python
CellToGrid.apply(values: np.ndarray, cell_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]
```

Area-weighted mean of `values` over each square.

`values` is one number per cell, aligned on `cell_ids` (any order).
Returns `(mean, coverage)`, both of length `grid.n_squares`:
`coverage` is the fraction of each square's sample points that found a
cell in `cell_ids` and a finite value there. A square with no coverage
reads NaN rather than borrowing from its neighbours.

## `build_operator`

```python
build_operator(grid: ReportingGrid, depth: int, samples_per_axis: int=10) -> CellToGrid
```

Build the static cells-to-squares operator for `grid` at `depth`.

Each square is sampled on a `samples_per_axis` x `samples_per_axis`
lattice of sub-square centres. Because the grid's CRS is equal-area, that
lattice samples the square uniformly by area, so averaging the cell values
found at those points estimates the area-weighted mean over the square
without any latitude weighting.

Cost is `n_squares * samples_per_axis**2` coordinate transforms and cell
lookups, paid once.
