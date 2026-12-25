"""Habitat composition of a protected site: a set intersection and a fraction sum.

This is the product CCN-WP3-18 asks for - what habitats a Natura 2000 site is
made of, and how much of each - built the way a DGGS lets you build it:

  * the site's polygon becomes a set of cell ids, so "inside the site" is an
    integer test with no projection and no distance threshold;
  * the habitat raster becomes per-cell class *fractions*, never a majority vote;
  * the site's composition is then the area-weighted sum of its cells' fractions,
    which is arithmetic on equal-area cells rather than a geometric overlay.

It also shows the two things that make the answer honest rather than merely
available: the site's area is *bounded* (interior cells to covering cells, a
bracket that narrows with depth) instead of asserted, and the class fractions
roll up the hierarchy exactly, so a composition at depth 10 and the same
composition rolled from depth 12 agree.

**On the data.** Every public route to Natura 2000 geometry and to the EUNIS
habitat raster was unreachable when this was written, on 25 December 2026:

    sdi.eea.europa.eu (bulk download and catalogue)   503 / 403
    bio.discomap.eea.europa.eu (ArcGIS REST, WMS)     403, any User-Agent
    api.protectedplanet.net                           401, needs a token
    BMD's own GeoParquet and COG copies               403, private S3 bucket

So the geometry and the habitat classes here are synthetic, and the script takes
``--sites <geojson>`` and ``--habitat <geotiff>`` to run on the real thing the
moment either is reachable. What is demonstrated is the method and the library
path, both of which are tested offline; the numbers below are about a made-up
site and mean nothing ecologically.

Run: pixi run -e test python examples/site_habitat_composition.py
"""

import argparse
import json
from pathlib import Path

import numpy as np

from healpix_connector import sites
from healpix_connector.binning import (
    bin_categories_to_cells,
    coarsen_categories,
)
from healpix_connector.conventions import cell_area_m2

from bmd_celtic_sea_grids import needed_oversample

OUT = Path(__file__).parent / "results"
RES = 1 / 120            # the EUNIS COG is ~100 m; 30 arcsec keeps this quick
DEPTH = 10
FINER = 12

# A stand-in legend, shaped like EUNIS's: a code and a name per class.
LEGEND = {11: "Marine benthic", 22: "Coastal dune", 33: "Woodland",
          44: "Grassland", 55: "Wetland"}
BOX = (-4.0, 40.0, -3.0, 41.0)


def synthetic_habitat(box, res_deg):
    """Blocky habitat classes with a coastal gradient, so cells straddle classes."""
    lon = np.arange(box[0], box[2], res_deg)
    lat = np.arange(box[3], box[1], -res_deg)
    LON, LAT = np.meshgrid(lon, lat)
    codes = np.full(LON.shape, 33, dtype=np.int32)
    codes[LAT > 40.75] = 44
    codes[LON < -3.75] = 11
    codes[(LON >= -3.75) & (LON < -3.6)] = 22
    codes[(LAT > 40.3) & (LAT < 40.45) & (LON > -3.5)] = 55
    return codes, lon, lat


def synthetic_site(box):
    x0, y0, x1, y1 = box
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    return {"type": "FeatureCollection", "features": [{
        "type": "Feature",
        "properties": {"SITECODE": "XX0000001", "SITENAME": "Synthetic coastal site"},
        "geometry": {"type": "Polygon", "coordinates": [
            [[x0 + 0.1, y0 + 0.1], [mx + 0.2, y0 + 0.05], [x1 - 0.1, my],
             [mx, y1 - 0.15], [x0 + 0.15, my + 0.1], [x0 + 0.1, y0 + 0.1]],
            # a hole, to exercise the set difference
            [[mx - 0.15, my - 0.15], [mx + 0.05, my - 0.15],
             [mx + 0.05, my + 0.05], [mx - 0.15, my + 0.05], [mx - 0.15, my - 0.15]],
        ]}}]}


def composition(stats, cells, legend):
    """Area shares of each class over ``cells``, weighted by each cell's coverage."""
    keep = np.isin(stats.cell_ids, cells)
    idx = np.flatnonzero(keep)
    pick = np.isin(stats.cell_index, idx)
    w = stats.coverage[stats.cell_index[pick]]
    share = {}
    for k in np.unique(stats.class_index[pick]):
        m = stats.class_index[pick] == k
        share[int(stats.classes[k])] = float((stats.fraction[pick][m] * w[m]).sum())
    total = sum(share.values()) or 1.0
    # unrounded: the roll-up comparison below would otherwise read as exactly zero
    # because of the rounding rather than because the two agree
    return {legend.get(c, str(c)): v / total for c, v in
            sorted(share.items(), key=lambda kv: -kv[1])}, int(keep.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sites", help="GeoJSON of real site polygons")
    ap.add_argument("--habitat", help="a categorical GeoTIFF in EPSG:4326")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    if args.habitat:
        from healpix_connector.sources.geotiff import read_window
        win = read_window(args.habitat, BOX)
        codes, lon, lat, legend = win.values.astype(np.int32), win.lon, win.lat, {}
    else:
        codes, lon, lat = synthetic_habitat(BOX, RES)
        legend = LEGEND
    src = args.habitat or "synthetic"

    site_doc = json.loads(Path(args.sites).read_text()) if args.sites else synthetic_site(BOX)
    found = sites.from_geojson(site_doc, DEPTH)
    print(f"{len(found)} site(s) from {args.sites or 'a synthetic polygon with a hole'}")

    report = {"data": {"habitat": src, "sites": args.sites or "synthetic",
                       "blocked": None if args.sites else
                       "every public route to Natura 2000 and EUNIS was unreachable; "
                       "see this script's docstring"},
              "depth": DEPTH, "cell_area_km2": round(cell_area_m2(DEPTH) / 1e6, 4),
              "sites": {}}

    # the binner refuses a depth whose cells are under ten samples wide and names
    # the factor it needs, so take it from there rather than guessing
    s_fine = needed_oversample(FINER, RES, (BOX[1] + BOX[3]) / 2)
    fine = bin_categories_to_cells(codes, lon, lat, FINER, RES, oversample=s_fine)
    at_depth = bin_categories_to_cells(codes, lon, lat, DEPTH, RES, oversample=s_fine)
    rolled = coarsen_categories(fine, DEPTH)
    print(f"habitat: {at_depth.classes.size} classes, {at_depth.n_cells} cells at depth {DEPTH}; "
          f"also built at depth {FINER} ({fine.n_cells} cells, oversample {s_fine}) and rolled up")

    for s in found:
        lo, hi = s.area_bounds_km2()
        direct, n = composition(at_depth, s.cell_ids, legend)
        via_rollup, _ = composition(rolled, s.cell_ids, legend)
        agree = max(abs(direct[k] - via_rollup.get(k, 0.0)) for k in direct)

        print(f"\n  {s.site_id}  {s.name}")
        print(f"    cells {s.n_cells} covering, {s.interior.size} wholly inside")
        print(f"    area between {lo:.2f} and {hi:.2f} km2 (bracket {hi-lo:.2f})")
        print(f"    habitat composition over {n} cells:")
        for name, frac in direct.items():
            print(f"      {name:18s} {100*frac:6.2f}%")
        print(f"    rolled up from depth {FINER} instead: agrees to {agree:.2e}")

        bounds_by_depth = {}
        for d in (DEPTH - 2, DEPTH, DEPTH + 2):
            (sd,) = sites.from_geojson(site_doc, d)[:1] or (None,)
            a, b = sd.area_bounds_km2()
            bounds_by_depth[d] = {"lower_km2": round(a, 3), "upper_km2": round(b, 3),
                                  "bracket_km2": round(b - a, 3), "cells": sd.n_cells}
        print(f"    area bracket by depth: "
              + ", ".join(f"d{d}: {v['bracket_km2']:.2f} km2" for d, v in bounds_by_depth.items()))

        report["sites"][s.site_id] = {
            "name": s.name, "cells_covering": s.n_cells, "cells_interior": int(s.interior.size),
            "area_lower_km2": round(lo, 3), "area_upper_km2": round(hi, 3),
            "composition_fraction": {k: round(v, 6) for k, v in direct.items()},
            "composition_from_rollup_max_abs_diff": float(f"{agree:.3e}"),
            "area_bracket_by_depth": bounds_by_depth,
        }

    path = OUT / "site_habitat_composition.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
