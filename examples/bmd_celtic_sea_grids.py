"""BMD's Celtic Sea map, rebuilt on HEALPix WGS84 and served onto several grids.

Biodiversity Meets Data publishes a public map, "Mers Celtiques CHELSA example",
showing CHELSA's *Max. Temperature of the Warmest Month* (bio5) over the Celtic
Sea, and publishes CHELSA itself as two separate Zarr cubes: a global one on a
0.0833 degree lon/lat grid and a European one on the EEA 10 km grid, because
neither can answer the other's question.

This builds the same field **once** on ellipsoidal HEALPix and then derives every
reporting grid from that one store:

  * the EEA reference grid at 10 km and at 1 km (ETRS89-LAEA, EPSG:3035);
  * a UTM grid at 1 km in the zone containing the area (EPSG:32629 here).

Each is written as a GeoTIFF a user can download, next to the DGGS-Zarr store and
its STAC item. Three things are then checked, because the claim is only worth as
much as its arithmetic:

  1. each derived grid reproduces a direct aggregation of the source pixels;
  2. the grids agree with each other over their common area, which they must if
     the stored field - not the target grid - is what carries the values;
  3. the unit is declared, which BMD's own STAC items do not do for any of the
     nineteen bio bands (see examples/results/chelsa_scaling_check.json for why
     that matters most for bio4).

Run: pixi run -e test python examples/bmd_celtic_sea_grids.py
     pixi run -e test python examples/bmd_celtic_sea_grids.py --depths

``--depths`` additionally sweeps the store's depth against the 1 km grid, which
is how to read the worst-case figures below: the residual is a *sampling* error,
not a storage one, and it is set by how many stored cells fall in a target
square. It is a different budget from a lossy codec's, which healpix-compress
bounds per value at ``1 / (2 * quantification_value)`` - half a storage step,
0.05 degC for CHELSA's scale of 0.1, not half a degree.
"""

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from healpix_connector.binning import MIN_CELL_TO_PIXEL_RATIO, pixel_size_m
from healpix_connector.conventions import cell_size_m
from healpix_connector.reporting import ReportingGrid, build_operator, utm_crs_for
from healpix_connector.sources import chelsa
from healpix_connector.sources.geotiff import read_window

# The Celtic Sea, as BMD's map frames it: Cornwall and Brittany to southern Ireland.
BBOX = (-11.0, 48.0, -5.0, 52.0)
BIO = 5  # Max. Temperature of the Warmest Month, the variable their map shows
DEPTH = 13  # 796 m: the depth at which no 1 km square exceeds 0.5 degC (see --depths)
SAMPLES = 10
OUT = Path(__file__).parent / "results"
TIFF_DIR = OUT / "celtic_sea_grids"


def needed_oversample(depth, res_deg, lat):
    ratio = cell_size_m(depth) / pixel_size_m(res_deg, lat)
    return max(1, math.ceil(MIN_CELL_TO_PIXEL_RATIO / ratio))


def direct_reference(win, grid, subpixel=4):
    """Source pixels straight onto ``grid``, area-weighted: the yardstick."""
    from healpix_connector.reporting import _to_projected

    LON, LAT = np.meshgrid(win.lon, win.lat)
    ok = np.isfinite(win.values)
    v, lo, la = win.values[ok], LON[ok], LAT[ok]
    d = (np.arange(subpixel) + 0.5) / subpixel - 0.5
    dlon, dlat = (a.ravel() * win.res_deg for a in np.meshgrid(d, d))
    v = np.repeat(v, dlon.size)
    lo = (lo[:, None] + dlon[None, :]).ravel()
    la = (la[:, None] + dlat[None, :]).ravel()
    x, y = _to_projected(grid.crs, lo, la)
    idx = grid.index_of_projected(x, y)
    inside = idx >= 0
    idx, v, la = idx[inside], v[inside], la[inside]
    w = np.cos(np.radians(la))
    n = grid.n_squares
    wsum = np.bincount(idx, weights=w, minlength=n)
    acc = np.bincount(idx, weights=w * v, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wsum > 0, acc / wsum, np.nan)


def write_geotiff(path, grid, values, *, units, long_name):
    """One square per pixel, north-up, with the unit in the band description."""
    import rasterio
    from rasterio.transform import Affine

    r = grid.resolution_m
    north_max = grid.north_min + grid.n_north * r
    # Our rows run south to north; a GeoTIFF runs north to south.
    arr = np.asarray(values, dtype="float32").reshape(grid.n_north, grid.n_east)[::-1, :]
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path, "w", driver="GTiff", height=grid.n_north, width=grid.n_east, count=1,
        dtype="float32", crs=grid.crs, nodata=float("nan"),
        transform=Affine(r, 0.0, grid.east_min, 0.0, -r, north_max),
        compress="deflate", tiled=True,
    ) as dst:
        dst.write(arr, 1)
        dst.update_tags(1, units=units, long_name=long_name)
        dst.set_band_description(1, f"{long_name} [{units}]")
    return path


def agree(a, b):
    """Difference statistics over squares both arrays answered.

    The exceedance counts matter more than the maximum: a single worst square
    out of two hundred thousand says little about the product.
    """
    both = np.isfinite(a) & np.isfinite(b)
    if not both.any():
        return {"squares_compared": 0}
    d = np.abs(a[both] - b[both])
    return {"squares_compared": int(both.sum()),
            "mean_abs_diff_degC": round(float(d.mean()), 4),
            "p99_abs_diff_degC": round(float(np.percentile(d, 99)), 4),
            "max_abs_diff_degC": round(float(d.max()), 4),
            "pct_above_0.1_degC": round(100 * float((d > 0.1).mean()), 3),
            "pct_above_0.5_degC": round(100 * float((d > 0.5).mean()), 4)}


def store_depth_sweep(win, resolution_m=1_000.0, depths=(11, 12, 13, 14)):
    """How deep must the store be to serve a grid of ``resolution_m``?

    The same target grid, the same reference, the store rebuilt at each depth.
    Each depth halves the cell edge, so it quadruples the stored cells falling
    in a square and should roughly halve the sampling error.
    """
    grid = ReportingGrid.eea(resolution_m, BBOX)
    ref = direct_reference(win, grid)
    swept = {}
    for depth in depths:
        s = needed_oversample(depth, win.res_deg, (BBOX[1] + BBOX[3]) / 2)
        ds, _ = chelsa.convert(BIO, BBOX, depth, pad_deg=0.0, oversample=s)
        op = build_operator(grid, depth, samples_per_axis=SAMPLES)
        values, _ = op.apply(ds[f"bio{BIO}"].values, ds["cell_ids"].values)
        swept[depth] = {
            "cell_size_m": round(cell_size_m(depth)), "cells": int(ds["cell_ids"].size),
            "oversample": s,
            "store_cells_per_square": round((resolution_m / cell_size_m(depth)) ** 2, 2),
            **agree(ref, values),
        }
        r = swept[depth]
        print(f"  depth {depth} ({r['cell_size_m']:5d} m, {r['cells']:8d} cells, "
              f"{r['store_cells_per_square']:5.2f} cells/square): "
              f"mean {r['mean_abs_diff_degC']:.4f}  p99 {r['p99_abs_diff_degC']:.4f}  "
              f"max {r['max_abs_diff_degC']:.4f}  >0.1 {r['pct_above_0.1_degC']:6.3f}%  "
              f">0.5 {r['pct_above_0.5_degC']:.4f}%")
    return {"grid": f"EEA {resolution_m/1000:.0f} km", "squares": grid.n_squares,
            "by_depth": swept}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    mid_lon, mid_lat = (BBOX[0] + BBOX[2]) / 2, (BBOX[1] + BBOX[3]) / 2
    std_name, units, long_name = chelsa.BIO[BIO]

    t0 = time.perf_counter()
    win = read_window(chelsa.url(BIO), BBOX)
    print(f"CHELSA bio{BIO} {win.values.shape} at {win.res_deg*3600:.0f} arcsec, "
          f"{np.nanmin(win.values):.2f}..{np.nanmax(win.values):.2f} {units}, "
          f"read in {time.perf_counter()-t0:.1f} s")

    # --- converted once -----------------------------------------------------
    s = needed_oversample(DEPTH, win.res_deg, mid_lat)
    t0 = time.perf_counter()
    ds, _ = chelsa.convert(BIO, BBOX, DEPTH, pad_deg=0.0, oversample=s)
    store_s = time.perf_counter() - t0
    zarr_path = chelsa.write(ds, OUT / "celtic_sea_store", BBOX)
    cells, means = ds["cell_ids"].values, ds[f"bio{BIO}"].values
    print(f"one store: depth {DEPTH} ({cell_size_m(DEPTH):.0f} m), oversample {s}, "
          f"{cells.size} cells, built in {store_s:.1f} s -> {zarr_path.name}")

    # --- derived onto each reporting grid -----------------------------------
    targets = {
        "eea_10km": ReportingGrid.eea(10_000.0, BBOX),
        "eea_1km": ReportingGrid.eea(1_000.0, BBOX),
        "utm_1km": ReportingGrid.from_bounds(utm_crs_for(mid_lon, mid_lat), 1_000.0, BBOX),
    }
    report = {
        "rebuilds": "BMD's 'Mers Celtiques CHELSA example' (bio5) from one HEALPix store",
        "source": {"dataset": f"CHELSA v2.1 bio{BIO}", "doi": chelsa.SOURCE["doi"],
                   "url": chelsa.url(BIO), "units": units, "standard_name": std_name,
                   "long_name": long_name, "bbox": list(BBOX)},
        "store": {"depth": DEPTH, "cell_size_m": round(cell_size_m(DEPTH)),
                  "cells": int(cells.size), "oversample": s,
                  "build_s": round(store_s, 2), "zarr": zarr_path.name},
        "grids": {},
    }
    derived = {}
    for name, grid in targets.items():
        t0 = time.perf_counter()
        op = build_operator(grid, DEPTH, samples_per_axis=SAMPLES)
        build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        values, coverage = op.apply(means, cells)
        apply_s = time.perf_counter() - t0
        derived[name] = values

        tif = write_geotiff(TIFF_DIR / f"bio{BIO}_{name}.tif", grid, values,
                            units=units, long_name=long_name)
        report["grids"][name] = {
            "crs": grid.crs, "resolution_m": grid.resolution_m,
            "squares": grid.n_squares, "squares_answered": int(np.isfinite(values).sum()),
            "operator_build_s": round(build_s, 2), "apply_s": round(apply_s, 4),
            "geotiff": str(tif.relative_to(OUT)),
            "vs_direct_source_aggregation": agree(direct_reference(win, grid), values),
        }
        g = report["grids"][name]
        print(f"  {name:9s} {grid.crs:11s} {grid.n_east:4d}x{grid.n_north:<4d} "
              f"operator {build_s:5.1f} s, apply {apply_s*1000:6.1f} ms | "
              f"vs direct: mean |diff| {g['vs_direct_source_aggregation']['mean_abs_diff_degC']:.4f} "
              f"{units}, max {g['vs_direct_source_aggregation']['max_abs_diff_degC']:.4f}")

    # --- do the grids agree with each other? --------------------------------
    def area_mean(name):
        v = derived[name]
        return float(np.nanmean(v[np.isfinite(v)]))

    report["cross_grid_area_mean_degC"] = {k: round(area_mean(k), 4) for k in derived}
    spread = max(report["cross_grid_area_mean_degC"].values()) - min(report["cross_grid_area_mean_degC"].values())
    report["cross_grid_spread_degC"] = round(spread, 4)
    print("\narea mean per grid (degC):", report["cross_grid_area_mean_degC"],
          f"-> spread {spread:.4f}")

    if "--depths" in sys.argv:
        print(f"\nstore depth needed to serve EEA 1 km "
              f"(source is ~{pixel_size_m(win.res_deg, mid_lat):.0f} m here):")
        report["store_depth_sweep"] = store_depth_sweep(win)

    path = OUT / "bmd_celtic_sea_grids.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"wrote {path}")
    print(f"GeoTIFFs in {TIFF_DIR}")


if __name__ == "__main__":
    main()
