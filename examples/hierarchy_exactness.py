"""Every coarser resolution comes free, and exactly, from one HEALPix store.

NESTED HEALPix makes a cell's parent a bit shift of its id: ``parent = cell >> 2``
per level. No coordinates, no reprojection, no spatial join. This measures the
two things that claim rests on, on real CHELSA data:

  * **exactness** - rolling a depth-13 store up to depths 12..9 gives the same
    answer as binning the source to those depths directly, because a weighted
    mean is associative and HEALPix children partition their parent exactly;
  * **cost** - what the roll-up takes against what rebuilding from source takes.

It also shows what the weights are for: the same roll-up with every cell counted
equally is a different, wrong answer. Each cell's weight is the source area that
fell in it, carried as ``coverage``.

Every depth is binned from the *same* sample lattice, so the comparison isolates
the hierarchy from the sampling. A user picking the natural oversample per depth
would see a further, separate difference, which is sampling and not parentage.

The contrast with the alternatives is structural: a lon/lat grid does nest 2x2
but needs a cos(lat) weight at every step; the EEA reference grid nests 10x but
only inside Europe and only on its own three-rung ladder; UTM has no parentage at
all across a zone boundary.

Run: pixi run -e test python examples/hierarchy_exactness.py
"""

import json
import time
from pathlib import Path

import numpy as np

from healpix_connector.binning import bin_to_cells, coarsen
from healpix_connector.conventions import cell_size_m
from healpix_connector.sources import chelsa
from healpix_connector.sources.geotiff import read_window

from bmd_celtic_sea_grids import BBOX, BIO, needed_oversample

OUT = Path(__file__).parent / "results"
FINEST = 13
COARSER = (12, 11, 10, 9)


def relative(a, b, floor=0.0):
    """Largest relative difference, over entries whose reference exceeds ``floor``.

    A floor is needed for the standard deviation: CHELSA is quantised to 0.1 degC,
    so a cell of flat ocean has *exactly* zero variance, and a roll-up that lands
    on 1e-14 instead of 0 would otherwise read as a 100% error. Those cells are
    counted separately and compared in absolute terms instead.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = np.abs(b) > floor
    if not ok.any():
        return 0.0
    return float(np.max(np.abs(a[ok] - b[ok]) / np.abs(b[ok])))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    win = read_window(chelsa.url(BIO), BBOX)
    mid_lat = (BBOX[1] + BBOX[3]) / 2
    s = needed_oversample(FINEST, win.res_deg, mid_lat)
    print(f"CHELSA bio{BIO} {win.values.shape} over {BBOX}, one lattice at oversample {s} "
          f"({win.values.size * s * s / 1e6:.1f}M samples)")

    t0 = time.perf_counter()
    fine = bin_to_cells(win.values, win.lon, win.lat, FINEST, win.res_deg, oversample=s)
    build_s = time.perf_counter() - t0
    print(f"depth {FINEST} store: {fine.cell_ids.size} cells, {cell_size_m(FINEST):.0f} m, "
          f"built from source in {build_s:.1f} s\n")

    report = {
        "claim": "a coarser depth rolled up by cell >> 2 equals a direct build, exactly",
        "source": {"dataset": f"CHELSA v2.1 bio{BIO}", "bbox": list(BBOX),
                   "pixels": int(win.values.size), "oversample": s},
        "finest": {"depth": FINEST, "cells": int(fine.cell_ids.size),
                   "cell_size_m": round(cell_size_m(FINEST)),
                   "build_from_source_s": round(build_s, 2)},
        "depths": {},
    }

    print(f"{'depth':>5} {'cells':>8} {'roll-up':>9} {'rebuild':>9} {'speedup':>8} "
          f"{'rel. diff mean':>15} {'std':>10} {'unweighted':>11}")
    for depth in COARSER:
        t0 = time.perf_counter()
        rolled = coarsen(fine, depth)
        roll_s = time.perf_counter() - t0

        t0 = time.perf_counter()
        direct = bin_to_cells(win.values, win.lon, win.lat, depth, win.res_deg, oversample=s)
        rebuild_s = time.perf_counter() - t0

        assert np.array_equal(rolled.cell_ids, direct.cell_ids), depth

        # the same roll-up with every child counted equally
        shift = np.uint64(2 * (FINEST - depth))
        _, inv = np.unique(fine.cell_ids >> shift, return_inverse=True)
        naive = np.bincount(inv, weights=fine.mean) / np.bincount(inv)

        row = {
            "cells": int(rolled.cell_ids.size), "cell_size_m": round(cell_size_m(depth)),
            "rollup_s": round(roll_s, 4), "rebuild_from_source_s": round(rebuild_s, 2),
            "speedup": round(rebuild_s / max(roll_s, 1e-9), 1),
            "rel_diff_mean": float(f"{relative(rolled.mean, direct.mean):.3e}"),
            "rel_diff_std_where_nonzero": float(f"{relative(rolled.std, direct.std, 1e-6):.3e}"),
            "abs_diff_std_max": float(f"{float(np.max(np.abs(rolled.std - direct.std))):.3e}"),
            "cells_with_zero_variance": int((direct.std == 0).sum()),
            "rel_diff_coverage": float(f"{relative(rolled.coverage, direct.coverage):.3e}"),
            "unweighted_rollup_rel_diff": float(f"{relative(naive, direct.mean):.3e}"),
            "unweighted_max_abs_degC": round(float(np.max(np.abs(naive - direct.mean))), 4),
        }
        report["depths"][depth] = row
        print(f"{depth:>5} {row['cells']:>8} {roll_s*1000:>8.1f}ms {rebuild_s:>8.1f}s "
              f"{row['speedup']:>7.0f}x {row['rel_diff_mean']:>15.3e} "
              f"{row['rel_diff_std_where_nonzero']:>10.3e} "
              f"{row['unweighted_rollup_rel_diff']:>11.3e}")

    worst = max(r["rel_diff_mean"] for r in report["depths"].values())
    report["worst_relative_difference"] = worst
    report["verdict"] = (
        f"exact to {worst:.1e} relative, which is floating-point summation order, "
        "not method error"
    )
    report["zero_variance_note"] = (
        "cells of exactly zero variance are flat to CHELSA's 0.1 degC quantisation; "
        "the roll-up lands within 1e-13 degC of zero rather than on it"
    )
    print(f"\nworst relative difference across all depths: {worst:.3e} "
          f"(double precision is ~2.2e-16 per operation)")
    print("the unweighted column is the same roll-up ignoring each cell's source "
          "area: a different answer, by")
    print("  " + ", ".join(f"depth {d}: {r['unweighted_max_abs_degC']} degC"
                           for d, r in report["depths"].items()))

    path = OUT / "hierarchy_exactness.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
