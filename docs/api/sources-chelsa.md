# `healpix_connector.sources.chelsa`

CHELSA v2.1 bioclimatic climatologies (1981-2010, ~1 km) on HEALPix.

Source: Karger et al., CHELSA v2.1, EnviDat, doi:10.16904/envidat.228, CC0-1.0.
Only variables whose physical meaning is verified are listed in `BIO`.

## `url`

```python
url(n: int) -> str
```

Address of the CHELSA GeoTIFF for bioclimatic variable `n`.

## `to_dataset`

```python
to_dataset(stats: CellStats, n: int)
```

Build a DGGS-Zarr-conformant xarray Dataset from per-cell statistics.

## `convert`

```python
convert(n: int, bbox: tuple[float, float, float, float], depth: int, pad_deg: float=1.0, oversample: int=1)
```

Read bio`n` over `bbox` (+pad) and bin it to HEALPix `depth`.

`oversample` is passed to `healpix_connector.binning.bin_to_cells`;
depths finer than about 9 need it for this ~1 km source, and the error the
binner raises names the factor required.

## `stac_item`

```python
stac_item(ds, zarr_href: str, bbox: tuple[float, float, float, float]) -> dict
```

A minimal STAC 1.0 item describing a converted dataset.

The asset declares `raster:bands`, derived from the dataset's own variable
attributes, so the unit of every band is discoverable from the catalogue and
cannot drift from the store.

## `write`

```python
write(ds, out_dir: Path, bbox) -> Path
```

Write `ds` as Zarr v3 plus a STAC item next to it; return the Zarr path.
