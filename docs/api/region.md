# `healpix_connector.region`

Regions: a bounding box, a polygon, or a set of HEALPix cells.

Repositories such as GBIF and OBIS know nothing about HEALPix. A region is
therefore turned into a (slightly padded) query polygon for the repository, and
the returned records are then filtered exactly with `contains`.

## `Region`

An area to query: a bounding box, a polygon or a set of cells.

Build one with `from_bbox`, `from_polygon` or `from_cells`.

**Fields**

- `kind`: `str`
- `bbox`: `tuple[float, float, float, float] | None`
- `polygon`: `tuple[tuple[float, float], ...] | None`
- `depth`: `int | None`
- `cells`: `np.ndarray | None`

### `Region.from_bbox`

```python
Region.from_bbox(lon_min, lat_min, lon_max, lat_max) -> 'Region'
```

A lon/lat box in degrees. It cannot cross the antimeridian.

### `Region.from_polygon`

```python
Region.from_polygon(vertices) -> 'Region'
```

One ring of (lon, lat) vertices in degrees, closed or not, without holes.

For holes or several parts, use `sites.from_geojson`.

### `Region.from_cells`

```python
Region.from_cells(cell_ids, depth: int) -> 'Region'
```

A set of NESTED WGS84 cell ids, all at `depth`.

### `Region.query_bounds`

```python
Region.query_bounds(pad_deg: float=0.0) -> tuple[float, float, float, float]
```

Lon/lat bounds enclosing the region, padded by `pad_deg`.

### `Region.query_wkt`

```python
Region.query_wkt(pad_deg: float=0.0) -> str
```

Counter-clockwise WKT polygon for repository queries (GBIF requires CCW).

### `Region.contains`

```python
Region.contains(lon, lat) -> np.ndarray
```

Boolean mask of the points that lie inside the region (degrees, WGS84).
