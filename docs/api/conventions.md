# `healpix_connector.conventions`

GRID4EARTH conventions, stated once so no module can drift from them.

- NESTED ordering only: the multi-resolution join relies on `parent = cell >> 2`.
- WGS84 always, passed explicitly: healpix-geo defaults to `"sphere"`.
- Resolution is called *depth* here. healpix-resample calls it `level` and the
  zarr-conventions/dggs metadata calls it `refinement_level`; all three are
  the same number (nside = 2**depth).

## `authalic_sin`

```python
authalic_sin(lat_deg: float) -> float
```

`sin` of the authalic latitude: the area coordinate of the ellipsoid.

Area on the ellipsoid is proportional to `dlon * d(authalic_sin(lat))`, the
same way it is proportional to `dlon * d(sin(lat))` on a sphere. This is
what makes `box_area_m2` exact rather than approximate.

## `box_area_m2`

```python
box_area_m2(west: float, south: float, east: float, north: float) -> float
```

True area of a lon/lat box on WGS84, in square metres.

Exact, not a mid-latitude approximation: the authalic latitude turns the
integral into a difference. A box fixed in degrees shrinks towards the poles,
which is the whole reason a degree grid is not a reporting grid.

## `cell_size_m`

```python
cell_size_m(depth: int) -> float
```

Equal-area HEALPix cell width at `depth`, in metres.

Same formula as `healpix_resample.cell_size_m`: the square root of one
cell's solid angle, times the Earth radius.

## `cell_area_m2`

```python
cell_area_m2(depth: int) -> float
```

True area of one HEALPix cell at `depth`, in square metres.

Every cell at a depth has this area, exactly: 12 * 4**depth cells partition
the ellipsoid. That is what lets a per-cell count be read as a density with
no latitude correction, and what makes the hierarchy exact.
