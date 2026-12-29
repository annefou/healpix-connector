# `healpix_connector.binning`

Area-weighted binning of a fine lon/lat grid into HEALPix cells.

Each source pixel is assigned to the WGS84 HEALPix cell that contains its
centre, and per-cell statistics are computed with the pixel's area as weight.
This is accurate when source pixels are much smaller than the target cells:
the only error is at cell edges, where a pixel is counted wholly in one cell.
`MIN_CELL_TO_PIXEL_RATIO` enforces that; below it, either raise
`oversample` or use the exact overlap method, healpix-resample's
`OverlapConservativeResampler(..., ellipsoid="WGS84")`. That resampler was
sphere-only until healpix-resample 2026.12.0, which is why this module once
told you to hand-correct its latitude bounds; since PR #133 it transforms
geodetic to authalic latitudes itself, so its cells match healpix-geo's WGS84
cells natively. `test_oversampled_binning_converges_to_exact_wgs84_overlap`
checks the two agree, and that refining `oversample` closes the gap.

Two reasons this module still bins rather than delegating. The resampler
returns a mean per cell and nothing else, so the spread below would be lost
(GRID4EARTH/healpix-resample#63 asks for `std`/`var`, still open); and it
pulls in torch, which the core path here deliberately does not require. If you
only need the mean and already have torch, prefer the resampler: it is exact.

One trap if you do. Its default `normalization="destination"` divides by the
whole cell area, so a cell a regional source only partly covers comes back
scaled down by its covered fraction rather than averaged over it. Pass
`normalization="covered"` for a regional extract.

Unlike a conservative mean alone, binning also yields the spread of the source
field inside each cell: the part of the signal that one number per cell hides.

## `CellStats`

Per-cell statistics, all arrays aligned on `cell_ids` (sorted).

**Fields**

- `depth`: `int`
- `cell_ids`: `np.ndarray`
- `mean`: `np.ndarray`
- `std`: `np.ndarray`
- `minimum`: `np.ndarray`
- `maximum`: `np.ndarray`
- `pixel_count`: `np.ndarray`
- `coverage`: `np.ndarray`
- `oversample`: `int`

## `pixel_size_m`

```python
pixel_size_m(res_deg: float, lat: float=0.0) -> float
```

Equivalent square width (sqrt of area) of a `res_deg` pixel at `lat`, in metres.

## `check_binning_valid`

```python
check_binning_valid(depth: int, res_deg: float, lat: float=0.0, oversample: int=1) -> None
```

Raise if `depth` cells are too small for the source's sample spacing.

`oversample` divides the spacing: an s-fold lattice inside each pixel puts
s**2 samples in it, so cells s times smaller are resolved just as well.

## `needed_oversample`

```python
needed_oversample(depth: int, res_deg: float, lat: float=0.0) -> int
```

The smallest `oversample` that `check_binning_valid` will accept.

Ask for it rather than guessing: the guard refuses a depth whose cells are
under ten source samples wide, and a caller that hard-codes a factor will
either waste work or trip the guard when the resolution or the latitude
changes.

## `bin_to_cells`

```python
bin_to_cells(values: np.ndarray, lon: np.ndarray, lat: np.ndarray, depth: int, res_deg: float, oversample: int=1) -> CellStats
```

Bin a regular lon/lat grid into HEALPix cells at `depth`.

`values` has shape (len(lat), len(lon)); `lon`/`lat` are pixel-centre
coordinates in degrees; `res_deg` is the pixel size. NaN pixels are
ignored and reduce `coverage`.

`oversample` s > 1 represents each pixel by an s x s lattice of points
carrying the pixel's value and a share of its area, instead of by its centre
alone. The source raster is piecewise constant, so as s grows this converges
on the exact overlap of pixel rectangles with cells; it is what lets cells
near or below the pixel size be filled at all, at a cost of s**2 in time and
memory. It is an approximation of an overlap-conservative remap, not a
substitute for one: healpix-resample's `OverlapConservativeResampler` is
the real thing but is sphere-only (healpix-resample #64).

## `coarsen`

```python
coarsen(stats: CellStats, depth: int) -> CellStats
```

Aggregate `stats` to a coarser `depth` by NESTED parentage.

`parent = cell >> 2 * (stats.depth - depth)`, which needs no coordinates, no
reprojection and no spatial join: the cell id *is* the position, and the
parentage is a bit shift.

The result is exact, not an approximation. Each cell's weight is the source
area that fell in it, recovered as `coverage * cell_area` - constant per
depth - and a weighted mean is associative, so regrouping the same samples
under their parents gives the same answer as binning them to `depth`
directly, to floating point. The variance is pooled the same way, which is
why `std` survives the aggregation rather than having to be recomputed:

    var_p = sum_i w_i (var_i + (mean_i - mean_p)^2) / sum_i w_i

This holds because HEALPix cells of one depth partition their parent exactly
and all have equal area. It does not hold for a lon/lat grid without carrying
a cos(lat) weight, and there is no parentage at all across UTM zones.

## `CategoryStats`

Per-cell composition of a categorical field, as area fractions.

A class code is a label, so it is never averaged, interpolated or compared
for size. What a cell gets is the *share of its area* each class covers,
which is the only reduction of a categorical field that keeps the
information and survives aggregation.

Sparse by construction: a cell carries only the classes present in it, as
`(cell_index, class_index, fraction)` triples aligned with one another,
indexing `cell_ids` and `classes`. A dense table would be
`len(cell_ids) x len(classes)`, which for a European habitat map is
hundreds of classes over millions of cells.

`fraction` is a share of the cell's *valid* source area and sums to 1 per
cell; multiply by `coverage` for a share of the whole cell.

**Fields**

- `depth`: `int`
- `cell_ids`: `np.ndarray`
- `classes`: `np.ndarray`
- `cell_index`: `np.ndarray`
- `class_index`: `np.ndarray`
- `fraction`: `np.ndarray`
- `coverage`: `np.ndarray`
- `oversample`: `int`

### `CategoryStats.n_cells`

*Property*, `int`

Number of cells that received a value.

### `CategoryStats.richness`

*Property*, `np.ndarray`

How many distinct classes each cell holds.

### `CategoryStats.dominant`

```python
CategoryStats.dominant() -> tuple[np.ndarray, np.ndarray]
```

The largest class in each cell, and its fraction.

Ties go to the larger class code, so the answer is deterministic rather
than dependent on input order.

### `CategoryStats.fraction_of`

```python
CategoryStats.fraction_of(code) -> np.ndarray
```

Dense per-cell share of one class, 0 where the class is absent.

## `bin_categories_to_cells`

```python
bin_categories_to_cells(codes: np.ndarray, lon: np.ndarray, lat: np.ndarray, depth: int, res_deg: float, *, oversample: int=1, nodata=None) -> CategoryStats
```

Bin a categorical lon/lat raster into per-cell class fractions.

`codes` has shape (len(lat), len(lon)) and holds class labels - habitat
types, land cover, a legend's integer keys. They are grouped, never
averaged: taking the mean of two class codes, or interpolating between them,
would invent a class that is not in the legend.

Fractional cover rather than a majority vote, for three reasons: a vote
discards everything but the winner, a vote cannot be rolled up the hierarchy
(the majority of four majorities is not the majority of the whole), and a
fraction is what habitat-suitability and reporting work actually asks for.
The dominant class is still available, from the fractions, through
`CategoryStats.dominant`.

`nodata` is excluded, as are NaN entries of a floating-point array; both
reduce `coverage` rather than becoming a class of their own.

## `coarsen_categories`

```python
coarsen_categories(stats: CategoryStats, depth: int) -> CategoryStats
```

Aggregate class fractions to a coarser `depth`, exactly.

Same parentage and same weights as `coarsen`: a parent's share of a
class is its children's shares averaged by the source area each child
carried. Because that is a weighted mean, it is associative, so this equals
binning the source to `depth` directly.

Note what this does *not* do: it does not take a majority of the children's
dominant classes. That would be a different, wrong answer - a class can be
the largest in no child and still the largest in the parent. The dominant
class of the result is recomputed from the rolled-up fractions.
