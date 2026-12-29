# `healpix_connector.ices`

ICES statistical rectangles: the reporting unit for North Atlantic fisheries.

Catch and effort in the Northeast Atlantic are reported per *statistical
rectangle*, a unit of 1 degree of longitude by 0.5 degree of latitude labelled
like `39F1`. Fisheries data therefore arrives keyed by that name rather than by
coordinates, so the join this module provides is name to cells and back.

The scheme is decodable, so nothing here needs the network or a lookup table:

* **rows** are numbered from 01 at 36N upward in 0.5 degree steps, so `39` is
  55.0N to 55.5N;
* **columns** run from 44W in 1 degree steps, lettered with a digit: `A0` to
  `A3` cover 44W to 40W, then each later letter takes ten, `B0` to `B9`
  covering 40W to 30W, and so on to `M8` at 68E.

**The letter I is skipped.** That is easy to miss and silently shifts every
column east of 30E by ten degrees. It was confirmed against ICES's own service
rather than assumed: with I included, `M8` would be 78E; ICES puts it at 68E.

Because a rectangle is fixed in degrees, its area falls with latitude, and ICES
publishes that area per rectangle in its reference layer. Ours agrees with theirs
to the integer precision they publish, which makes their field an independent
check on `healpix_connector.conventions.cell_area_m2`'s authalic basis.

The spread is the reason this module exists. Over the ICES area, 36N to 85N, a
rectangle runs from 4,987 km2 to 571 km2, a factor of 8.7. So a catch or an
effort reported *per rectangle* is not comparable between the Bay of Biscay and
the Barents Sea without an area weight, and nothing in the rectangle name says
so. Equal-area cells remove the correction rather than requiring it.

Reference layer, CC-BY-4.0:
`gis.ices.dk/gis/rest/services/ICES_reference_layers/ICES_Statrec_complete`

## `rectangle_name`

```python
rectangle_name(lon: float, lat: float) -> str
```

The rectangle containing `(lon, lat)`, as ICES names it.

The west and south edges belong to the rectangle, the east and north edges to
the next one, which is the usual half-open convention and matches ICES's own
WEST/SOUTH/EAST/NORTH fields.

`lon` is accepted in either `[-180, 180)` or `[0, 360)`, because
`healpix_geo`'s `healpix_to_lonlat` and `vertices` return the latter and
this grid is specified in the former. Without that, every cell west of
Greenwich raised here while `cells_to_rectangles`, which wraps its own
input, answered correctly for the same point: 352.517 is -7.5, which is 29E2.

## `rectangle_bounds`

```python
rectangle_bounds(name: str) -> tuple[float, float, float, float]
```

`(west, south, east, north)` of a named rectangle, in degrees.

## `rectangle_area_km2`

```python
rectangle_area_km2(name: str) -> float
```

True area of a named rectangle on WGS84, in square kilometres.

ICES publishes this per rectangle as `AREA_KM2`. Ours agrees to the integer
precision they publish, which makes their field an independent check on the
authalic basis of `healpix_connector.conventions.cell_area_m2`.

## `rectangle_cells`

```python
rectangle_cells(name: str, depth: int) -> tuple[np.ndarray, np.ndarray]
```

`(covering, interior)` HEALPix cells of a named rectangle.

`covering` is every cell the rectangle touches, `interior` the subset that
lies wholly inside it, so the rectangle's area is bracketed the same way a
site's is in `healpix_connector.sites`. The exact area is already known
from `rectangle_area_km2`; the bracket is here to show how much of the
rectangle a given depth can actually resolve.

## `cells_to_rectangles`

```python
cells_to_rectangles(cell_ids: np.ndarray, depth: int) -> np.ndarray
```

The rectangle each cell's centre falls in, as an array of names.

This is the join fisheries data needs: catch and effort arrive keyed by
rectangle name, not by coordinates, so a cell-indexed store meets them here.
A cell whose centre lies outside the grid gets an empty string rather than
raising, because a region of interest usually overruns the ICES area at its
edges.

## `aggregate`

```python
aggregate(stats, names: list[str] | None=None)
```

Serve a HEALPix store onto ICES rectangles.

Returns `(names, mean, coverage)`: for each rectangle, the area-weighted
mean of the cells whose centres fall in it, and the share of the rectangle
those cells' valid area accounts for. With `names` given, those rectangles
in that order; otherwise every rectangle the store touches, sorted.

The weighting is by each cell's valid area, so cells only partly covered by
valid source data count proportionally. Cells are equal area, so no latitude
correction enters: that is the point of doing it this way rather than
aggregating degree boxes.

## `units_touching`

```python
units_touching(cell_ids, depth: int, kind_of_unit: str, *, boundary_depth: int=10) -> list[list[str]]
```

Every unit whose boundary covers each cell, so shared boundaries are visible.

A cell on the boundary between two areas belongs to both. `cells_to_areas`
has to pick one; this does not.

## `cells_to_areas`

```python
cells_to_areas(cell_ids: np.ndarray, depth: int, *, boundary_depth: int=10) -> np.ndarray
```

The ICES area (`27.3.d.27`) each cell falls in, `""` where none does.

Areas, not rectangles, are the unit fisheries advice is given in: a stock
assessment is for `27.3.d.27`. Use `parent_area` to roll up.

`depth` is the cells' own depth; `boundary_depth` is the depth the
boundaries are stored at, and the finest the answer can be.

## `cells_to_ecoregions`

```python
cells_to_ecoregions(cell_ids: np.ndarray, depth: int, *, boundary_depth: int=10) -> np.ndarray
```

The ICES ecoregion each cell falls in, `""` where none does.

`depth` is the cells' own depth; `boundary_depth` is the depth the
boundaries are stored at, and the finest the answer can be.

## `parent_area`

```python
parent_area(code: str, parts: int) -> str
```

`27.3.d.27` to `27.3.d` (`parts=3`), `27.3` (2), `27` (1).

The hierarchy is in the code, so rolling up is a string operation and needs no
second boundary set. That is only true because the shipped areas are leaves.
