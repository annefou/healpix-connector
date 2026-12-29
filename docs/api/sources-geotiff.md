# `healpix_connector.sources.geotiff`

Windowed reads of cloud-hosted GeoTIFFs (EPSG:4326), with scale/offset applied.

## `Window`

A rectangular part of a GeoTIFF, in physical units, with its pixel centres.

**Fields**

- `values`: `np.ndarray`
- `lon`: `np.ndarray`
- `lat`: `np.ndarray`
- `res_deg`: `float`
- `url`: `str`

## `read_window`

```python
read_window(url: str, bbox: tuple[float, float, float, float], pad_deg: float=0.0) -> Window
```

Read `bbox` = (lon_min, lat_min, lon_max, lat_max), padded by `pad_deg`.

Only the byte ranges covering the window are fetched (GDAL `/vsicurl/`).
The file's scale and offset are applied, and its nodata value (if any)
becomes NaN.
