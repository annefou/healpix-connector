"""Serving the EEA 10 km reporting grid from one HEALPix store, instead of storing it.

The question this answers: if an environmental field is stored once on ellipsoidal
HEALPix, can the EEA reference grid (and others) be derived from it on request,
accurately enough and cheaply enough to avoid storing a separate product per grid?

Three paths to the same answer, for CHELSA v2.1 bio1 over a window in Iberia:

  reference   source pixels -> EEA 10 km squares, area-weighted, sub-pixel sampled.
              This is what a direct per-grid converter produces, and it is the
              yardstick: it never passes through a DGGS at all.
  via DGGS    source pixels -> HEALPix depth d -> EEA 10 km squares, through the
              static operator in ``healpix_connector.reporting``.
  reuse       the *same* depth-d store, served onto EEA 100 km as well, to show
              that the second grid costs only another operator, not another store.
  point       healpix-resample's ``HealpixToUTM`` onto the same squares, for
              contrast (--compare-utm). It interpolates the field *at each
              square's centre*, which is the right question for a raster or a
              picture and the wrong one for a reporting grid, where the square's
              number is meant to stand for the whole square.

What is measured: the difference from the reference in degC, the one-off cost of
building the store and the operator, and the per-request cost of applying it.

Run: pixi run -e test python examples/eea_reporting_grid.py
     pixi run -e test python examples/eea_reporting_grid.py --europe
         (adds the full-Europe EEA 10 km operator build, ~28 M sample points)
     pixi run -e climatedt python examples/eea_reporting_grid.py --compare-utm
         (adds the HealpixToUTM contrast; needs healpix-resample, which is in
         the climatedt environment, not test)
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from healpix_connector.binning import MIN_CELL_TO_PIXEL_RATIO, bin_to_cells, pixel_size_m
from healpix_connector.conventions import cell_size_m
from healpix_connector.reporting import ReportingGrid, build_operator, _to_projected
from healpix_connector.sources import chelsa
from healpix_connector.sources.geotiff import read_window

BBOX = (-6.0, 38.0, -3.0, 41.0)  # central Iberia, 3 x 3 degrees
EUROPE = (-25.0, 34.0, 45.0, 72.0)
DEPTHS = (9, 10, 11, 12)
REFERENCE_SUBPIXEL = 4  # sub-pixel lattice for the direct reference path
OUT = Path(__file__).parent / "results"


def needed_oversample(depth, res_deg, lat):
    """Smallest lattice factor that satisfies the binner's own accuracy guard."""
    ratio = cell_size_m(depth) / pixel_size_m(res_deg, lat)
    return max(1, math.ceil(MIN_CELL_TO_PIXEL_RATIO / ratio))


def direct_to_squares(win, grid, subpixel=REFERENCE_SUBPIXEL):
    """Source pixels straight onto ``grid``'s squares, area-weighted. The yardstick."""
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

    w = np.cos(np.radians(la))  # equal-area target, but source pixels still vary
    n = grid.n_squares
    wsum = np.bincount(idx, weights=w, minlength=n)
    acc = np.bincount(idx, weights=w * v, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(wsum > 0, acc / wsum, np.nan), wsum


def compare(a, b):
    """Difference statistics over squares both paths answered."""
    both = np.isfinite(a) & np.isfinite(b)
    if not both.any():
        return {"squares_compared": 0}
    d = np.abs(a[both] - b[both])
    return {
        "squares_compared": int(both.sum()),
        "mean_abs_diff_degC": round(float(d.mean()), 4),
        "p99_abs_diff_degC": round(float(np.percentile(d, 99)), 4),
        "max_abs_diff_degC": round(float(d.max()), 4),
        "squares_over_0p1_degC_pct": round(float((d > 0.1).mean() * 100), 2),
    }


def point_methods(grid, depth, win, reference):
    """healpix-resample's HealpixToUTM on the same squares, for contrast.

    ``HealpixToUTM`` interpolates a HEALPix field at given points, so on a
    reporting grid it returns the value at each square's *centre*. That is the
    right answer to a different question: a square's reported number should
    stand for the whole square, not for its midpoint.
    """
    from healpix_resample import HealpixToUTM, UTMGrid

    s = needed_oversample(depth, win.res_deg, (BBOX[1] + BBOX[3]) / 2)
    stats = bin_to_cells(win.values, win.lon, win.lat, depth, win.res_deg, oversample=s)
    r = grid.resolution_m
    x = grid.east_min + (np.arange(grid.n_east) + 0.5) * r
    y = grid.north_min + (np.arange(grid.n_north) + 0.5) * r
    ug = UTMGrid(crs=grid.crs, x=x, y=y[::-1])  # UTMGrid wants north-up rows

    out = {}
    for method in ("nearest", "bilinear"):
        t0 = time.perf_counter()
        op = HealpixToUTM(ug, level=depth, method=method, ellipsoid="WGS84")
        build_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        raster = np.asarray(op.resample(stats.mean, cell_ids=stats.cell_ids), dtype=float)
        apply_s = time.perf_counter() - t0
        got = raster.reshape(ug.shape)[::-1, :].ravel()  # back to our row order
        out[method] = {"depth": depth, "cells_read": int(np.asarray(op.cell_ids).size),
                       "operator_build_s": round(build_s, 2), "apply_s": round(apply_s, 4),
                       "vs_reference": compare(reference, got)}
        c = out[method]["vs_reference"]
        print(f"  HealpixToUTM({method:>8}): reads {out[method]['cells_read']:6d} cells | "
              f"mean |diff| {c['mean_abs_diff_degC']:.3f} degC, p99 {c['p99_abs_diff_degC']:.3f}, "
              f"{c['squares_over_0p1_degC_pct']:.0f}% of squares over 0.1 degC")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--europe", action="store_true",
                    help="also time the full-Europe EEA 10 km operator build")
    ap.add_argument("--compare-utm", action="store_true",
                    help="also contrast healpix-resample's HealpixToUTM (point value "
                         "at each square centre) on the same squares")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    mid_lat = (BBOX[1] + BBOX[3]) / 2

    t0 = time.perf_counter()
    win = read_window(chelsa.url(1), BBOX)
    read_s = time.perf_counter() - t0
    print(f"CHELSA bio1 {win.values.shape} at {win.res_deg*3600:.0f} arcsec, "
          f"{np.nanmin(win.values):.2f}..{np.nanmax(win.values):.2f} degC, read in {read_s:.1f} s")

    grid10 = ReportingGrid.eea(10_000.0, BBOX)
    grid100 = ReportingGrid.eea(100_000.0, BBOX)
    print(f"EEA 10 km grid: {grid10.n_east} x {grid10.n_north} = {grid10.n_squares} squares")

    t0 = time.perf_counter()
    reference, ref_w = direct_to_squares(win, grid10)
    direct_s = time.perf_counter() - t0
    answered = int(np.isfinite(reference).sum())
    print(f"reference path (pixels -> EEA 10 km, {REFERENCE_SUBPIXEL}x sub-pixel): "
          f"{answered} squares answered in {direct_s:.1f} s\n")

    report = {
        "question": "can one HEALPix store serve the EEA reporting grid on request",
        "source": {"dataset": "CHELSA v2.1 bio1", "doi": chelsa.SOURCE["doi"],
                   "url": chelsa.url(1), "resolution_arcsec": round(win.res_deg * 3600, 2),
                   "window_bbox": list(BBOX), "window_shape": list(win.values.shape)},
        "reporting_grid": {"crs": grid10.crs, "resolution_m": grid10.resolution_m,
                           "squares": grid10.n_squares, "squares_answered": answered,
                           "reference_subpixel": REFERENCE_SUBPIXEL,
                           "reference_build_s": round(direct_s, 2)},
        "depths": {},
    }

    for depth in DEPTHS:
        s = needed_oversample(depth, win.res_deg, mid_lat)
        cells_per_square = (10_000.0 ** 2) / (cell_size_m(depth) ** 2)

        t0 = time.perf_counter()
        stats = bin_to_cells(win.values, win.lon, win.lat, depth, win.res_deg, oversample=s)
        store_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        op = build_operator(grid10, depth, samples_per_axis=10)
        op_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        got, coverage = op.apply(stats.mean, stats.cell_ids)
        apply_s = time.perf_counter() - t0

        # The same store, a second grid: only another operator, no new store.
        t0 = time.perf_counter()
        op100 = build_operator(grid100, depth, samples_per_axis=10)
        got100, _ = op100.apply(stats.mean, stats.cell_ids)
        reuse_s = time.perf_counter() - t0

        entry = {
            "cell_size_m": round(cell_size_m(depth)),
            "oversample_used": s,
            "cells_in_store": int(stats.cell_ids.size),
            "cells_per_10km_square": round(cells_per_square, 1),
            "predicted_centre_noise_pct_of_sd": round(100 / math.sqrt(cells_per_square), 1),
            "store_build_s": round(store_s, 2),
            "operator_build_s": round(op_s, 2),
            "apply_s": round(apply_s, 4),
            "second_grid_s": round(reuse_s, 2),
            "squares_100km": int(np.isfinite(got100).sum()),
            "vs_reference": compare(reference, got),
            "mean_coverage": round(float(coverage[np.isfinite(got)].mean()), 3),
        }
        report["depths"][f"depth{depth}"] = entry
        c = entry["vs_reference"]
        print(f"depth {depth:2d} ({entry['cell_size_m']:5d} m, oversample {s:2d}): "
              f"{entry['cells_in_store']:7d} cells | "
              f"store {store_s:5.1f} s, operator {op_s:4.1f} s, apply {apply_s*1000:6.1f} ms | "
              f"mean |diff| {c.get('mean_abs_diff_degC', float('nan')):.3f} degC, "
              f"p99 {c.get('p99_abs_diff_degC', float('nan')):.3f}, "
              f"max {c.get('max_abs_diff_degC', float('nan')):.3f}")

    if args.compare_utm:
        print("\ncontrast: healpix-resample HealpixToUTM on the same squares and store")
        report["point_methods"] = point_methods(grid10, DEPTHS[-1], win, reference)

    if args.europe:
        print("\nfull-Europe EEA 10 km operator (one-off, cached thereafter)...")
        geu = ReportingGrid.eea(10_000.0, EUROPE)
        t0 = time.perf_counter()
        opeu = build_operator(geu, 12, samples_per_axis=10)
        eu_s = time.perf_counter() - t0
        report["europe"] = {
            "bbox": list(EUROPE), "squares": geu.n_squares,
            "sample_points": int(opeu.sample_square.size),
            "operator_build_s": round(eu_s, 1),
            "operator_memory_mb": round(opeu.sample_square.nbytes / 1e6
                                        + opeu.sample_cells.nbytes / 1e6, 1),
        }
        print(f"  {geu.n_squares:,} squares, {opeu.sample_square.size:,} sample points, "
              f"built in {eu_s:.1f} s, {report['europe']['operator_memory_mb']} MB")

    path = OUT / "eea_reporting_grid.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
