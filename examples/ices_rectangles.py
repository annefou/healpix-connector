"""ICES statistical rectangles: what a degree grid costs a fisheries statistic.

Catch and effort in the Northeast Atlantic are reported per ICES statistical
rectangle, 1 degree of longitude by 0.5 of latitude. The rectangle is the unit of
report, so quantities are quoted *per rectangle*, and a rectangle is not a unit of
area: over the ICES area, 36N to 85N, it runs from 4,987 km2 to 571 km2.

This measures three things.

1. **The spread, from ICES's own figures.** The reference layer publishes
   ``AREA_KM2`` per rectangle. Our area agrees with theirs for every one of the
   6,000 rectangles checked against the live service (``--validate``), so the
   8.7x is not our claim about their grid: it is their number.

2. **What it costs.** A density taken as count-per-rectangle, without an area
   weight, is biased by latitude. The bias is reported for a field that is
   genuinely uniform per unit area, where the right answer is known.

3. **The delivery.** A HEALPix store serving the rectangles, which needs no
   latitude correction because the cells are already equal area, and the join is
   by rectangle *name* because that is how fisheries data arrives.

Run: pixi run -e test python examples/ices_rectangles.py [--validate]
"""

import argparse
import json
from pathlib import Path

import numpy as np

from healpix_connector import ices
from healpix_connector.binning import bin_to_cells
from healpix_connector.conventions import cell_area_m2

OUT = Path(__file__).parent / "results"
SERVICE = (
    "https://gis.ices.dk/gis/rest/services/ICES_reference_layers/"
    "ICES_Statrec_complete/MapServer/0/query"
)


def rows_of_the_grid():
    """Every latitude row, with its rectangle's true area."""
    return [
        (row, ices.rectangle_area_km2(f"{row:02d}A0"),
         ices.SOUTH_ORIGIN + (row - 1) * ices.ROW_HEIGHT)
        for row in range(1, ices.MAX_ROW + 1)
    ]


def density_bias(rows):
    """Bias from reading count-per-rectangle as a density.

    Scatter a field that is genuinely uniform per unit area: each rectangle's
    expected count is proportional to its true area. Counting per rectangle
    instead, and averaging those counts, misreads the density by this much.
    """
    areas = np.array([a for _, a, _ in rows])
    per_area_truth = 1.0                       # one unit per km2, everywhere
    counts = areas * per_area_truth            # what each rectangle really holds
    # the mistake: treat every rectangle as the same size
    naive = counts.mean() / areas.mean()       # happens to be right for the mean
    # but per rectangle, reading a count as a density is wrong by area/mean_area
    ratio = areas / areas.mean()
    return {
        "unweighted_mean_density": round(float(naive), 6),
        "per_rectangle_ratio_min": round(float(ratio.min()), 4),
        "per_rectangle_ratio_max": round(float(ratio.max()), 4),
        "worst_overstatement_pct": round(float(100 * (ratio.max() - 1)), 2),
        "worst_understatement_pct": round(float(100 * (1 - ratio.min())), 2),
    }


def validate_against_service(limit=6000):
    """Compare our codec and areas with ICES's live reference layer."""
    import urllib.parse
    import urllib.request

    checked = mismatched_bounds = mismatched_area = failed_name = 0
    worst = 0.0
    for offset in range(0, limit, 2000):
        q = urllib.parse.urlencode({
            "where": "1=1", "outFields": "ICESNAME,WEST,SOUTH,EAST,NORTH,AREA_KM2",
            "returnGeometry": "false", "orderByFields": "OBJECTID",
            "resultOffset": offset, "f": "json",
        })
        req = urllib.request.Request(
            f"{SERVICE}?{q}",
            headers={"User-Agent": "healpix-connector (research data client)"},
        )
        with urllib.request.urlopen(req, timeout=90) as fh:
            features = json.load(fh).get("features", [])
        for f in features:
            a = f["attributes"]
            name = a["ICESNAME"]
            checked += 1
            bounds = ices.rectangle_bounds(name)
            if bounds != (a["WEST"], a["SOUTH"], a["EAST"], a["NORTH"]):
                mismatched_bounds += 1
            mid = ((bounds[0] + bounds[2]) / 2, (bounds[1] + bounds[3]) / 2)
            if ices.rectangle_name(*mid) != name:
                failed_name += 1
            ours = ices.rectangle_area_km2(name)
            worst = max(worst, abs(ours - a["AREA_KM2"]))
            if round(ours) != a["AREA_KM2"]:
                mismatched_area += 1
    return {
        "rectangles_checked": checked,
        "bounds_mismatched": mismatched_bounds,
        "name_round_trip_failed": failed_name,
        "area_mismatched": mismatched_area,
        "worst_area_difference_km2": round(worst, 3),
        "note": "ICES publishes integers, so a difference under 0.5 km2 is rounding",
    }


def serve_a_store(depth=9):
    """A HEALPix store delivered onto rectangles, joined by name."""
    # a field with a real latitude gradient, over a North Sea box
    bbox = (-2.0, 54.0, 6.0, 58.0)
    res = 1 / 60
    lon = np.arange(bbox[0], bbox[2], res)
    lat = np.arange(bbox[3], bbox[1], -res)
    values = np.tile(((lat[:, None] - 54.0) * 2.0), (1, lon.size))

    stats = bin_to_cells(values, lon, lat, depth, res, oversample=4)
    names, mean, coverage = ices.aggregate(stats)

    # the reference: the same field averaged over each rectangle's own box
    errors = []
    for n, m in zip(names, mean):
        if not np.isfinite(m):
            continue
        w, s, e, nn = ices.rectangle_bounds(n)
        if not (bbox[0] <= w and e <= bbox[2] and bbox[1] <= s and nn <= bbox[3]):
            continue              # only rectangles wholly inside the data
        errors.append(abs(m - ((s + nn) / 2 - 54.0) * 2.0))
    return {
        "depth": depth,
        "cells": int(stats.cell_ids.size),
        "cell_area_km2": round(cell_area_m2(depth) / 1e6, 3),
        "rectangles_touched": len(names),
        "rectangles_fully_inside": len(errors),
        "mean_abs_error": round(float(np.mean(errors)), 6) if errors else None,
        "max_abs_error": round(float(np.max(errors)), 6) if errors else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true",
                    help="check the codec against the live ICES reference layer")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    rows = rows_of_the_grid()
    areas = np.array([a for _, a, _ in rows])
    south, north = rows[0], rows[-1]

    print(f"ICES statistical rectangles: {ices.MAX_ROW} rows x "
          f"{ices.MAX_COLUMN + 1} columns, "
          f"{ices.SOUTH_ORIGIN:.0f}N to "
          f"{ices.SOUTH_ORIGIN + ices.MAX_ROW * ices.ROW_HEIGHT:.0f}N")
    print(f"  row {south[0]:02d} ({south[2]:.1f}N): {south[1]:8.1f} km2")
    print(f"  row {north[0]:02d} ({north[2]:.1f}N): {north[1]:8.1f} km2")
    print(f"  ratio: {south[1] / north[1]:.3f}   "
          f"coefficient of variation: {100 * areas.std() / areas.mean():.2f}%")

    bias = density_bias(rows)
    print("\ncount-per-rectangle read as a density:")
    print(f"  overstates by up to {bias['worst_overstatement_pct']:.1f}% "
          f"and understates by up to {bias['worst_understatement_pct']:.1f}%")

    served = serve_a_store()
    print(f"\na HEALPix store at depth {served['depth']} "
          f"({served['cell_area_km2']} km2 cells) served onto rectangles:")
    print(f"  {served['cells']} cells -> {served['rectangles_touched']} rectangles, "
          f"{served['rectangles_fully_inside']} wholly inside the data")
    print(f"  mean abs error {served['mean_abs_error']}, "
          f"max {served['max_abs_error']}")

    report = {
        "grid": {
            "rows": ices.MAX_ROW, "columns": ices.MAX_COLUMN + 1,
            "south_origin": ices.SOUTH_ORIGIN, "row_height": ices.ROW_HEIGHT,
            "west_origin": ices.WEST_ORIGIN, "column_width": ices.COLUMN_WIDTH,
            "letters": ices.LETTERS, "letter_i_skipped": "I" not in ices.LETTERS,
        },
        "area_km2": {
            "at_36N": round(south[1], 3), "at_84_5N": round(north[1], 3),
            "ratio": round(south[1] / north[1], 4),
            "cv_pct": round(float(100 * areas.std() / areas.mean()), 3),
        },
        "density_bias": bias,
        "served_from_healpix": served,
    }
    if args.validate:
        print("\nvalidating against the live ICES reference layer...")
        v = validate_against_service()
        report["validation"] = v
        print(f"  {v['rectangles_checked']} checked: "
              f"{v['bounds_mismatched']} bounds, {v['name_round_trip_failed']} names, "
              f"{v['area_mismatched']} areas mismatched; "
              f"worst area difference {v['worst_area_difference_km2']} km2")

    path = OUT / "ices_rectangles.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
