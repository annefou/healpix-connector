"""How much does a global climate layer change when it moves to another grid?

    pixi run -e climatedt python examples/grid_compromise.py [CHELSA_bio01.tif]

CHELSA's mean annual temperature (30 arc-seconds) is read at the centre of cells of
other grids, by linear interpolation. Then, at random positions spread evenly over
the Earth, the value of the cell is compared with the value of the CHELSA pixel.
All grids get cells of the same area, so none has an advantage. HEALPix is also
tested with cells four times smaller and larger.

The second part takes plain averages, with no weights, on longitude and latitude
and on HEALPix, and compares them with the average weighted by area.

What it does not test: other methods of conversion, other variables, or whether a
model trained on one of the grids is better. CHELSA also has values over the sea,
which are smooth, so the errors on land are larger than these.
"""

import json
import math
import pathlib
import sys

import numpy as np
import rasterio
from healpix_geo import nested
from pyproj import Transformer

from healpix_connector.conventions import cell_area_m2
from healpix_connector.sources import chelsa

POINTS, DEPTH, SEED = 4_000_000, 13, 1
EUROPE = (-25.0, 34.0, 45.0, 72.0)


class Layer:
    """The CHELSA file in memory, read at any position."""

    def __init__(self, path):
        with rasterio.open(path) as src:
            self.raw, t, self.nodata = src.read(1), src.transform, src.nodata
            self.scale, self.offset = src.scales[0], src.offsets[0]
        self.west, self.north, self.res = t.c, t.f, abs(t.a)
        self.rows, self.cols = self.raw.shape

    def values(self, raw, missing):
        return np.where(missing, np.nan, raw * self.scale + self.offset)

    def pixel(self, lon, lat):
        i = np.clip(((self.north - lat) / self.res).astype(np.int64), 0, self.rows - 1)
        j = ((lon - self.west) / self.res).astype(np.int64) % self.cols
        return self.values(self.raw[i, j], self.raw[i, j] == self.nodata)

    def linear(self, lon, lat):
        y = np.clip((self.north - lat) / self.res - 0.5, 0, self.rows - 1.001)
        x = ((lon - self.west) / self.res - 0.5) % self.cols
        i, j = y.astype(np.int64), x.astype(np.int64)
        k, fy, fx = (j + 1) % self.cols, y - i, x - j
        q = [self.raw[i, j], self.raw[i, k], self.raw[i + 1, j], self.raw[i + 1, k]]
        mixed = (q[0] * (1 - fx) + q[1] * fx) * (1 - fy) + (q[2] * (1 - fx) + q[3] * fx) * fy
        return self.values(mixed, np.any([v == self.nodata for v in q], axis=0))


def centres(cells, depth):
    lon, lat = nested.healpix_to_lonlat(cells.astype(np.uint64), np.uint8(depth), ellipsoid="WGS84")
    return (np.asarray(lon) + 180) % 360 - 180, np.asarray(lat)


def healpix(depth):
    """Position -> centre of its cell."""
    return lambda lon, lat: centres(
        np.asarray(nested.lonlat_to_healpix(lon, lat, np.uint8(depth), ellipsoid="WGS84")), depth)


def squares(crs, size_m):
    to, back = (Transformer.from_crs(a, b, always_xy=True) for a, b in ((4326, crs), (crs, 4326)))

    def centre(lon, lat):
        x, y = to.transform(lon, lat)
        return back.transform((np.floor(x / size_m) + 0.5) * size_m, (np.floor(y / size_m) + 0.5) * size_m)
    return centre


def differences(layer, lon, lat, truth, grids):
    """Errors of each grid, at the positions where all of them have a value."""
    err = {name: layer.linear(*centre(lon, lat)) - truth for name, centre in grids.items()}
    both = np.all([np.isfinite(e) for e in err.values()], axis=0)
    out = {name: {"rmse_degC": round(float(np.sqrt((e[both] ** 2).mean())), 3),
                  "mean_degC": round(float(e[both].mean()), 4),
                  "p95_abs_degC": round(float(np.quantile(np.abs(e[both]), 0.95)), 3)} for name, e in err.items()}
    return {"positions": int(both.sum()), "grids": out}


def averages(layer):
    """Plain averages of all cells, and the average weighted by area."""
    lat = layer.north - (np.arange(layer.rows) + 0.5) * layer.res
    s, e2 = np.sin(np.radians(lat)), 6.69437999014e-3
    area = np.cos(np.radians(lat)) / (1 - e2 * s**2) ** 2  # of one pixel, up to a constant
    lon10, lat10 = centres(np.arange(12 * 4**10), 10)
    on_healpix = layer.pixel(lon10, lat10)
    out = {}
    for name, (w, b, e, n) in {"world": (-180, -90, 180, layer.north), "europe": EUROPE}.items():
        i = np.flatnonzero((lat > b) & (lat < n))
        cols = slice(max(0, round((w - layer.west) / layer.res)), min(layer.cols, round((e - layer.west) / layer.res)))
        total, count = np.zeros(i.size), np.zeros(i.size)
        for k, row in enumerate(i):
            v = layer.raw[row, cols]
            v = v[v != layer.nodata]
            total[k], count[k] = v.sum(dtype=np.int64) * layer.scale + layer.offset * v.size, v.size
        a, box = area[i], (lon10 > w) & (lon10 < e) & (lat10 > b) & (lat10 < n)
        out[name] = {"lonlat_plain_degC": round(total.sum() / count.sum(), 2),
                     "weighted_by_area_degC": round((total * a).sum() / (count * a).sum(), 2),
                     "healpix_plain_degC": round(float(np.nanmean(on_healpix[box])), 2)}
    return out


def main(path=None):
    layer = Layer(path or "/vsicurl/" + chelsa.url(1))
    lon, lat = centres(np.random.default_rng(SEED).integers(0, 12 * 4**29, POINTS, dtype=np.uint64), 29)
    keep = (lat > -60) & (lat < 83.9)
    lon, lat = lon[keep], lat[keep]
    truth = layer.pixel(lon, lat)
    size = math.sqrt(cell_area_m2(DEPTH))
    world = {f"healpix_{d}": healpix(d) for d in (DEPTH, DEPTH + 1, DEPTH - 1)}
    world["global_equal_area_6933"] = squares(6933, size)
    regions = {"world_60S_84N": (np.ones(lon.size, dtype=bool), world), "north_of_55N": (lat > 55, world),
               "europe": ((lon > EUROPE[0]) & (lat > EUROPE[1]) & (lon < EUROPE[2]) & (lat < EUROPE[3]),
                          {**world, "eea_3035": squares(3035, size)})}
    out = {"layer": chelsa.BIO[1][2], "url": chelsa.url(1), "stored_step_degC": layer.scale,
           "cell_area_km2": round(cell_area_m2(DEPTH) / 1e6, 3),
           "difference_from_chelsa": {n: differences(layer, lon[m], lat[m], truth[m], g) for n, (m, g) in regions.items()},
           "averages": averages(layer)}
    target = pathlib.Path(__file__).parent / "results" / "grid_compromise.json"
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(target.read_text())


if __name__ == "__main__":
    main(*sys.argv[1:2])
