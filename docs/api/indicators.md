# `healpix_connector.indicators`

Area-based indicators: the share of one area that lies in another.

The Kunming-Montreal Global Biodiversity Framework, the EU Nature Restoration
Regulation and OSPAR/MSFD assessment all report the same arithmetic: **a ratio of
two areas**. What share of an ecosystem is protected, what share of a country is
under restoration measures, what share of a habitat is in good condition.

That ratio is what an unequal-area grid gets wrong, and the error is not small.
Measured in this package: ICES statistical rectangles vary from 0.19 to 1.68 times
the area of the median one, and counting fishing effort per rectangle rather than
per equal-area cell understates the Barents Sea by 85 per cent. On equal-area
cells a ratio of cell counts *is* a ratio of areas, with no weighting step to get
wrong.

**What the bounds bound.** A share has two separate uncertainties and they are not
interchangeable:

- The *subset* boundary. A cell on the edge of a protected area is partly in and
  partly out. `share_bounds` holds the region fixed and varies the subset
  between the cells certainly inside it and every cell it touches.
- The *region* boundary, which moves the denominator. That is reported
  separately as `region_area_bounds_km2` rather than folded in, because
  dividing the smallest possible numerator by the largest possible denominator
  gives an interval so wide it says nothing useful, and policy reporting needs a
  figure somebody can defend rather than one nobody can contradict.

Both narrow as depth rises, because a boundary's ambiguity is the cells it
crosses and those get smaller.

**This module says nothing about sampling bias.** Equal-area cells make *area*
statistics unbiased. They do nothing about where people looked, so an indicator
built on occurrence records inherits that bias undiminished.

## `AreaShare`

The share of `region` that lies in `subset`, with bounds.

Counts are cells, so every area is an exact multiple of the cell area at
`depth`. `share` is the best estimate; `share_bounds` is the interval
the subset's own boundary allows.

**Fields**

- `region`: `str`
- `subset`: `str`
- `depth`: `int`
- `basis`: `str`
- `n_region`: `int`
- `n_in`: `int`
- `n_in_lower`: `int`
- `n_in_upper`: `int`
- `n_region_interior`: `int`
- `n_region_covering`: `int`

### `AreaShare.cell_area_km2`

*Property*, `float`

Area of one cell at `depth`, in km2.

### `AreaShare.region_area_km2`

*Property*, `float`

Area of the region on the chosen basis: the denominator of the share.

### `AreaShare.region_area_bounds_km2`

*Property*, `tuple[float, float]`

The denominator's own uncertainty, reported rather than folded in.

### `AreaShare.area_km2`

*Property*, `float`

Best estimate of the area of the region that lies in the subset.

### `AreaShare.area_bounds_km2`

*Property*, `tuple[float, float]`

That area for the subset's certain cells, and for every cell it touches.

### `AreaShare.share`

*Property*, `float`

Best estimate of the share, from 0 to 1; NaN for an empty region.

### `AreaShare.share_bounds`

*Property*, `tuple[float, float]`

Varying the subset's boundary, with the region held fixed.

Clamped to [0, 1]: the upper count cannot exceed the region, since the
numerator is an intersection *with* it, but clamping is kept so the
property cannot return something outside the unit interval whatever the
inputs.

### `AreaShare.percent`

*Property*, `float`

`share` as a percentage.

### `AreaShare.percent_bounds`

*Property*, `tuple[float, float]`

`share_bounds` as percentages.

### `AreaShare.as_dict`

```python
AreaShare.as_dict() -> dict
```

A flat record, for writing a result file or a report row.

## `area_share`

```python
area_share(region, subset, *, depth: int | None=None, basis: str='centre', region_name: str='region', subset_name: str='subset') -> AreaShare
```

What share of `region` lies in `subset`.

Each argument is a `sites.Site`, a list of them, or a plain array of cell
ids. `depth` is required only when both are plain arrays, which carry none.

## `to_depth`

```python
to_depth(cell_ids, from_depth: int, to_depth_: int) -> np.ndarray
```

The same area at a coarser depth, by bit shift.

`parent = cell >> 2 * (from_depth - to_depth)` in NESTED order, which needs
no coordinates and no lookup. Coarsening a *set* is not lossless: a parent
appears if any one of its children does, so the coarse set covers at least
the fine one. Refining is refused, because the children a coarse cell would
gain were never in the set.

## `Change`

What changed between two states of the same area, in cells and km2.

**Fields**

- `depth`: `int`
- `before_name`: `str`
- `after_name`: `str`
- `gained`: `np.ndarray`
- `lost`: `np.ndarray`
- `retained`: `np.ndarray`

### `Change.cell_area_km2`

*Property*, `float`

Area of one cell at `depth`, in km2.

### `Change.net_cells`

*Property*, `int`

Cells gained minus cells lost.

### `Change.net_km2`

*Property*, `float`

Area gained minus area lost, in km2, at this depth.

### `Change.as_dict`

```python
Change.as_dict() -> dict
```

A flat record of counts and areas, for a result file or a report row.

### `Change.at_depth`

```python
Change.at_depth(depth: int) -> 'Change'
```

The same change reported at a coarser depth.

Each of the three sets is coarsened independently, so a parent can appear
in more than one of them: a cell gained and a neighbouring cell lost roll
up into the same parent, which is then both gained and lost. That is the
truthful answer -- something changed in both directions inside that
parent -- and it is why `net_km2` at a coarse depth is not the net at a
fine one. Report the depth alongside the number.

## `change`

```python
change(before, after, *, depth: int | None=None, basis: str='centre', before_name: str='before', after_name: str='after') -> Change
```

Cells gained, lost and retained between two states of the same area.

Both arguments are a `Site`, a list of them, or a plain array, as for
`area_share`. The comparison is on the chosen `basis` only: a cell is
in a state or it is not, so nothing is partly gained.
