# `healpix_connector.sites`

Protected sites and other named areas, as sets of HEALPix cells.

A site - a Natura 2000 SAC or SPA, a marine protected area, a biogeographical
region - arrives as a polygon. Once it is a set of cell ids it stops being
geometry: "which records are in this site" becomes an integer set test,
"these two sites together" a union, "the part of this site in that one" an
intersection. None of it needs a projection, and all of it composes.

Area is *bounded*, not guessed. `polygon_coverage` reports which of the
covering cells lie entirely inside the boundary, so a site's true area is known
to be between the interior cells' area and all the covering cells' area. The gap
is the boundary, and it narrows with depth. That is an honest answer where a
single number would not be, and because HEALPix cells are equal area the bounds
are directly comparable from Iberia to Lapland with no projection anywhere.

Holes are handled as a set difference, which is what they are: a cell belongs to
the site if an outer ring touches it and no inner ring contains it.

Readers: `from_geojson` needs nothing beyond the standard library, so it works
on anything that can emit GeoJSON. `from_vector` reads GeoPackage, Shapefile,
FlatGeobuf or GeoParquet through pyogrio, which is an optional dependency.

## `Site`

One named area and the cells it covers at `depth`.

**Fields**

- `site_id`: `str`
- `name`: `str`
- `depth`: `int`
- `cell_ids`: `np.ndarray`
- `interior`: `np.ndarray`
- `centre`: `np.ndarray`
- `properties`: `dict`

### `Site.n_cells`

*Property*, `int`

Number of cells the site covers, boundary cells included.

### `Site.area_bounds_km2`

```python
Site.area_bounds_km2() -> tuple[float, float]
```

(lower, upper) bounds on the site's true area, in km2.

Lower: the cells wholly inside the boundary. Upper: every cell the
boundary touches. The true area lies between them; the width of the
interval is the boundary's own extent and shrinks as `depth` rises.

### `Site.area_km2`

*Property*, `float`

One number for the area: the cells whose centre is inside.

Better than the midpoint of `area_bounds_km2`, and measured rather
than assumed. Against the areas ICES publishes for its 66 statistical
areas, counting centre-inside cells is off by 0.59% on average and 3.04%
at worst, where the midpoint is off by 0.95% and 6.33%; it is the closer
of the two for 43 of the 66. Centre-counting is also the estimator that
does not depend on how ragged the boundary is, since each cell is in or
out rather than partly counted.

Use `area_bounds_km2` when a bound matters rather than an estimate:
this number can be either side of the truth, the bounds cannot.

### `Site.region`

```python
Site.region() -> Region
```

The site's covering cells as a `Region`, to query a connector with.

### `Site.contains_cells`

```python
Site.contains_cells(cells, *, interior_only: bool=False) -> np.ndarray
```

Boolean mask of which `cells` belong to this site: an integer set test.

## `from_geojson`

```python
from_geojson(source, depth: int, *, id_field: str | None=None, name_field: str | None=None) -> list[Site]
```

Sites from GeoJSON: a FeatureCollection, a Feature, or a path to either.

Coordinates are taken as lon/lat in WGS84, which is what GeoJSON requires.
`id_field` and `name_field` default to the first of `ID_FIELDS` and
`NAME_FIELDS` the feature actually carries, so Natura 2000's SITECODE
and the WDPA's WDPAID are both picked up without being told.

## `from_vector`

```python
from_vector(path, depth: int, *, layer=None, bbox=None, where=None, id_field=None, name_field=None) -> list[Site]
```

Sites from GeoPackage, Shapefile, FlatGeobuf or GeoParquet, via pyogrio.

`bbox` is (lon_min, lat_min, lon_max, lat_max) and is pushed down to the
driver, so a single site can be pulled from a Europe-wide file without
reading it all. The geometry is reprojected to WGS84 if it is not already.

## `cells_of`

```python
cells_of(sites) -> np.ndarray
```

The union of several sites' cells: one sorted, unique integer set.

## `tag_records`

```python
tag_records(records: list[dict], sites, *, key: str='sites') -> list[dict]
```

Add to each record the ids of the sites whose cells contain it.

Records must carry `cell`, as a connector's `to_cells` leaves them. The
test is an integer set membership, so a record is in a site or it is not;
there is no distance threshold and nothing is snapped.
