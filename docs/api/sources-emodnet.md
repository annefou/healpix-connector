# `healpix_connector.sources.emodnet`

EMODnet Human Activities fishing intensity, as HEALPix cells.

ICES produces these layers yearly from VMS and logbook data; Cogea harmonises
them into EMODnet's schema. The raw VMS is restricted to data calls, but the
derived product is not, exactly as the ICES data policy says it should be:

    No limitations on public access
    Creative Commons CC-BY 4.0

so a derivative may be redistributed with attribution. The required wording is
in `ATTRIBUTION`.

**The reason to convert them.** The product is published on *c-squares*, boxes of
0.05 degree, and the quantity is `mw_fshn`: average MW fishing hours **per
c-square**. A c-square is not a unit of area, so over the ICES area a published
intensity is latitude-biased by roughly the same factor as the statistical
rectangles. Dividing by each box's true area turns a per-cell figure into a
density, and binning that density onto equal-area cells keeps it one.

Each feature already carries `stat_rc` and `ecoregn`, so the comparison
across c-square, ICES statistical rectangle and ICES ecoregion needs no geometry
work: the three keys arrive together on every row.

Service: `ows.emodnet-humanactivities.eu/wfs`, WFS 2.0, GeoJSON, no token.

## `Intensity`

Fishing intensity read from one layer, one year.

`value` is the published per-c-square figure and `density` the same
divided by each box's true area, which is the figure that can be compared
between latitudes. Both are kept so the difference can be measured rather
than asserted.

**Fields**

- `gear`: `str`
- `year`: `str`
- `averaged_over`: `str`
- `lon`: `np.ndarray`
- `lat`: `np.ndarray`
- `value`: `np.ndarray`
- `density`: `np.ndarray`
- `box_area_km2`: `np.ndarray`
- `rectangle`: `np.ndarray`
- `ecoregion`: `np.ndarray`

### `Intensity.n`

*Property*, `int`

Number of c-squares read.

## `read`

```python
read(gear: str, bbox: tuple[float, float, float, float], *, year: str | None=None, document: dict | None=None) -> Intensity
```

Fishing intensity for one gear over `bbox`, for a single year.

A layer holds several `fo_year` values, each averaging a different window
of input years, so mixing them would average incomparable things. With no
`year` the most recent present is taken, and the window it averages is
reported as `averaged_over`.

`document` takes an already-fetched GeoJSON document instead of calling the
service, which is what the tests use.

## `to_cells`

```python
to_cells(intensity: Intensity, depth: int, *, oversample: int | None=None)
```

Bin the *density* onto HEALPix cells at `depth`.

The density, not the published per-c-square value: an area-weighted mean of
densities is a density, whereas an area-weighted mean of per-cell figures is
not a quantity at all.
