"""Three sources, three native geometries, one integer index.

The interoperability claim behind a DGGS, made concrete over the Celtic Sea - the
area of BMD's own public CHELSA map:

  * **CHELSA bio5**, a 30 arcsec lon/lat GeoTIFF, binned onto cells by
    area-weighted overlap;
  * **OBIS occurrences**, points with a *declared* positional uncertainty, each
    placed on the cell it falls in and on the cells its uncertainty disc covers;
  * the **EEA reference grid**, EPSG:3035, as the delivery target.

None of them is reprojected into another's frame. The raster never becomes
points, the points never become a raster, and neither is warped into EPSG:3035.
They meet because a cell id *is* a position, so the join is an exact integer
match - no nearest neighbour, no distance tolerance, no interpolation.

The climate store is built once at depth 13 and rolled up to the working depth by
``binning.coarsen``, i.e. by bit shift, so the predictor and the occurrences are
on the same cells by construction rather than by a reprojection that happens to
agree.

Two things this reports that a cube cannot:

  * how many records **state** their positional uncertainty, against how many do
    not. GBIF's own occurrence-cube SQL writes
    ``COALESCE(coordinateUncertaintyInMeters, 1000)``, substituting 1 km for a
    missing value; here an unstated uncertainty stays unstated and the record is
    flagged, so a user can exclude it rather than inherit an invented footprint.
  * OBIS's own quality flags, passed through rather than silently filtered. Note
    that OBIS omits a requested field from a record that has no value for it - a
    50-record probe asking for ``flags`` and ``coordinateUncertaintyInMeters``
    came back carrying only ``id`` - so an empty flag list means unflagged, not
    unasked; that the request works is shown by the records that do return an
    uncertainty.

Counts per cell are a density without correction, because the cells are equal
area - 40.536 km2 at depth 10, everywhere. On a lon/lat grid the same count means
a different thing at every latitude (see examples/grid_area_errors.py).

Caveat, stated rather than buried: bio5 is *mean daily maximum air temperature*,
a downscaled terrestrial product extended over water. It is the variable BMD's
Celtic Sea map displays, which is why it is used here, but it is not a meaningful
driver for marine taxa. The join is the demonstration; the predictor is not.

Run: pixi run -e test python examples/celtic_sea_cross_source.py
"""

import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from healpix_connector.binning import bin_to_cells, coarsen
from healpix_connector.connectors import obis
from healpix_connector.conventions import cell_area_m2, cell_size_m
from healpix_connector.region import Region
from healpix_connector.reporting import ReportingGrid, build_operator
from healpix_connector.sample import from_dataset, provenance, sample_records
from healpix_connector.sources import chelsa
from healpix_connector.sources.geotiff import read_window

from bmd_celtic_sea_grids import BBOX, BIO, needed_oversample
from hierarchy_exactness import FINEST

DEPTH = 11                      # 3.2 km cells: a sensible unit for occurrence density
YEAR = {"startdate": "2020-01-01", "enddate": "2020-12-31"}
OUT = Path(__file__).parent / "results"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    region = Region.from_bbox(*BBOX)
    report = {"question": "do three sources with three geometries meet on one index?",
              "region": {"bbox": list(BBOX), "depth": DEPTH,
                         "cell_size_m": round(cell_size_m(DEPTH)),
                         "cell_area_km2": round(cell_area_m2(DEPTH) / 1e6, 4)}}

    # ---------------------------------------------------- 1. the occurrences
    counts = obis.statistics(region, filters=YEAR)
    print(f"OBIS {YEAR['startdate'][:4]}: {counts['records']:,} records, "
          f"{counts['species']} species, {counts['datasets']} datasets")
    t0 = time.perf_counter()
    res = obis.search(region, filters=YEAR)
    rows = obis.to_cells(res.records, DEPTH)
    print(f"  {len(rows):,} kept in the region in {time.perf_counter()-t0:.0f} s, "
          f"on {len({r['cell'] for r in rows}):,} cells")

    stated = sum(1 for r in rows if r["footprint_known"])
    flagged = sum(1 for r in rows if r["flags"])
    report["occurrences"] = {
        "statistics": counts, "kept_in_region": len(rows),
        "cells_occupied": len({r["cell"] for r in rows}),
        "state_their_uncertainty": stated,
        "state_their_uncertainty_pct": round(100 * stated / max(len(rows), 1), 2),
        "carry_obis_flags": flagged,
        "flags_seen": sorted({f for r in rows for f in r["flags"]}),
        "datasets": len(res.provenance["datasets"]),
        "taxonomy": res.provenance["backbone"],
        "retrieved_at": res.provenance["retrieved_at"],
        "note": ("an unstated uncertainty stays unstated; GBIF's cube SQL would "
                 "substitute 1000 m here"),
    }
    print(f"  {stated:,} of {len(rows):,} ({100*stated/max(len(rows),1):.1f}%) state their "
          f"positional uncertainty; {flagged:,} carry OBIS flags")

    # ------------------------------------------------------- 2. the predictor
    win = read_window(chelsa.url(BIO), BBOX)
    s = needed_oversample(FINEST, win.res_deg, (BBOX[1] + BBOX[3]) / 2)
    fine = bin_to_cells(win.values, win.lon, win.lat, FINEST, win.res_deg, oversample=s)
    stats = coarsen(fine, DEPTH)
    ds = chelsa.to_dataset(stats, BIO)
    src = from_dataset(ds, f"bio{BIO}")
    print(f"CHELSA bio{BIO}: depth {FINEST} store ({fine.cell_ids.size:,} cells) rolled up "
          f"to depth {DEPTH} ({stats.cell_ids.size:,} cells)")
    report["predictor"] = {"dataset": f"CHELSA v2.1 bio{BIO}", "units": chelsa.BIO[BIO][1],
                           "long_name": chelsa.BIO[BIO][2],
                           "built_at_depth": FINEST, "rolled_up_to_depth": DEPTH,
                           "provenance": provenance(src, DEPTH)}

    # ------------------------------------------- 3. the join, by integer cell id
    t0 = time.perf_counter()
    joined = sample_records(rows, src, DEPTH)
    join_s = time.perf_counter() - t0
    got = [r for r in joined if r.get("value") is not None and np.isfinite(r["value"])]
    print(f"joined {len(joined):,} records to the predictor in {join_s:.1f} s: "
          f"{len(got):,} landed on a cell the predictor covers")
    report["join"] = {"records": len(joined), "with_a_predictor_value": len(got),
                      "seconds": round(join_s, 2),
                      "how": "exact integer match on cell id; no nearest neighbour"}

    # ------------------------------------------------ 4. a per-cell EBV-style table
    per_cell = defaultdict(lambda: {"records": 0, "species": set(), "value": np.nan})
    for r in joined:
        c = per_cell[r["cell"]]
        c["records"] += 1
        if r.get("taxon_name"):
            c["species"].add(r["taxon_name"])
        if r.get("value") is not None and np.isfinite(r["value"]):
            c["value"] = r["value"]
    cells = np.array(sorted(per_cell), dtype=np.uint64)
    n_rec = np.array([per_cell[int(c)]["records"] for c in cells], dtype=float)
    richness = np.array([len(per_cell[int(c)]["species"]) for c in cells], dtype=float)
    predictor = np.array([per_cell[int(c)]["value"] for c in cells], dtype=float)
    area_km2 = cell_area_m2(DEPTH) / 1e6
    density = n_rec / area_km2

    ok = np.isfinite(predictor) & (richness > 0)
    if ok.sum() > 2:
        a = np.argsort(np.argsort(richness[ok]))
        b = np.argsort(np.argsort(predictor[ok]))
        rho = float(np.corrcoef(a, b)[0, 1])
    else:
        rho = float("nan")
    report["per_cell"] = {
        "cells": int(cells.size),
        "records_per_cell": {"min": int(n_rec.min()), "max": int(n_rec.max()),
                             "median": float(np.median(n_rec))},
        "species_richness": {"min": int(richness.min()), "max": int(richness.max()),
                             "median": float(np.median(richness))},
        "density_per_km2": {"max": round(float(density.max()), 4)},
        "spearman_richness_vs_predictor": round(rho, 4),
        "spearman_caveat": "bio5 is a terrestrial air-temperature layer; this number "
                           "demonstrates an analysable table, not an ecological result",
    }
    print(f"per cell: {cells.size:,} occupied, median {np.median(n_rec):.0f} records and "
          f"{np.median(richness):.0f} species, richest cell {int(richness.max())} species")
    print(f"  Spearman richness vs bio{BIO}: {rho:+.3f}  (plumbing, not ecology)")

    # ------------------------------------------------ 5. delivered on the EEA grid
    grid = ReportingGrid.eea(10_000.0, BBOX)
    op = build_operator(grid, DEPTH, samples_per_axis=10)
    out = {}
    for name, values in (("richness", richness), ("density_per_km2", density)):
        mean, coverage = op.apply(values, cells)
        answered = int(np.isfinite(mean).sum())
        out[name] = {"squares": grid.n_squares, "squares_answered": answered,
                     "max": round(float(np.nanmax(mean)), 4)}
        print(f"  EEA 10 km {name:16s}: {answered:,} of {grid.n_squares:,} squares, "
              f"max {np.nanmax(mean):.3f}")
    report["delivered_on_eea_10km"] = {"crs": grid.crs, **out}

    path = OUT / "celtic_sea_cross_source.json"
    path.write_text(json.dumps(report, indent=2, default=str))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
