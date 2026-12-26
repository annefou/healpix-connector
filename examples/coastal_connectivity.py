"""Flows across the land-sea interface: the sea as a graph, and what that is good for.

The third comparison criterion of Lewin et al. (2021), "Discrete Global Grid Systems
as scalable geospatial frameworks for characterizing coastal environments"
(doi:10.1016/j.envsoft.2021.105210), is the ability to "connect flows across the
land-sea interface". That criterion needs operations the other two do not: a cell has
to behave as a *node in a graph*, not only as a container of area.

GRID4EARTH already implements them, in ``healpix_analyse.obstacles``:

  open_fraction_from_polygons   share of each cell that is sea, error bounded at
                                2**-refine, with a floor so a channel narrower than a
                                sub-cell still counts as open rather than vanishing
  passages_from_polygons        the graph's edges: two cells are joined only when sea
                                meets their *shared edge*, so a headland blocks and two
                                bays touching at a vertex on land join nothing
  reachable_leaves              connected components, keeping the basin that holds a
                                given point; lakes and isolated water fall out

So this writes no graph code. It chains those with `healpix-connector` and asks a
question a marine biodiversity infrastructure actually has:

    **Which occurrence records are in water a marine organism could occupy?**

Connectivity answers it structurally -- is the record's cell in the sea's connected
component? -- rather than by a distance threshold to a coastline. The same chain then
delivers the result onto ICES statistical rectangles, the unit this region is
reported in.

What it does *not* answer is whether an off-sea record is wrong. The run below is
emphatic about this: of 87 records on dry cells, 53 are *Larus fuscus* and most of
the rest are other birds. OBIS holds marine-associated birds, and a gull on a beach
is a correct record, not a coordinate error. **An automated "on land, therefore
discard" filter would throw away valid seabird records.** Connectivity is triage: it
selects the records a taxonomist should look at, and the looking still needs
taxonomy. The run therefore also compares its verdict against OBIS's own ON_LAND
flag -- and finds that OBIS sets no flag at all on any of the 21,321 records,
including the 87 on dry land. `obis.FIELDS` does request `flags`, so that is OBIS
being silent rather than disagreeing, and its ON_LAND flag cannot serve as a control
in this region. A geometric test therefore adds information OBIS does not supply,
which is the practical argument for doing it.

A note on the grid, since `grid_adjacency.py` measured it: HEALPix adjacency is
anisotropic by about 1.4 in the polar caps, so this region (48-52N) is affected. It
does not bias *this* result, because reachability is a question about the graph's
connectivity and not about path length. It would bias a least-cost path, which is why
such a path must weight its edges by true geodesic distance.

Data: Natural Earth 10m ocean (public domain) and OBIS. Neither needs a token.

Run: pixi run -e connectivity python examples/coastal_connectivity.py
     pixi run -e connectivity python examples/coastal_connectivity.py --cache <dir>
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import numpy as np
from shapely.geometry import box, shape
from shapely.ops import unary_union

import healpix_geo.nested as hn
from healpix_analyse.obstacles import (
    open_fraction_from_polygons,
    passages_from_polygons,
    reachable_leaves,
)
from healpix_connector import ices
from healpix_connector.connectors import obis
from healpix_connector.conventions import ELLIPSOID, cell_area_m2
from healpix_connector.region import Region

# The Celtic Sea with the Bristol Channel, chosen because the channel narrows to
# below one cell: a grid that loses narrow water would disconnect it. Extended to
# 53N so Lough Derg is inside, which gives reachability something to exclude:
# the lake is open water, but not water reached from the sea.
BBOX = (-11.0, 48.0, -4.0, 53.0)
DEPTH = 10
SEED = (-7.5, 50.0)              # open Celtic Sea: the basin to keep
NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/"
# Ocean *and* lakes: both are open water for `open_fraction`, and telling them apart
# is reachability's job, not the mask's.
LAYERS = ("ne_10m_ocean.geojson", "ne_10m_lakes.geojson")


def open_water_polygons(cache: Path) -> list:
    """Natural Earth 10m ocean and lakes, clipped to the region. Public domain."""
    region = box(*BBOX)
    parts = []
    for layer in LAYERS:
        path = cache / layer
        if not path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(NE + layer, timeout=300) as r, path.open("wb") as fh:
                fh.write(r.read())
        with path.open() as fh:
            gj = json.load(fh)
        for f in gj["features"]:
            g = shape(f["geometry"])
            if g.intersects(region):
                parts.append(g.intersection(region))
    merged = unary_union(parts)
    return list(getattr(merged, "geoms", [merged]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=None, help="where to keep the Natural Earth download")
    args = ap.parse_args()
    cache = Path(args.cache) if args.cache else Path(__file__).parent / "results" / "cache"

    report: dict = {"bbox": BBOX, "depth": DEPTH, "seed": SEED, "ellipsoid": ELLIPSOID}

    # ---------------------------------------------------------------- the sea
    polys = open_water_polygons(cache)
    west, south, east, north = BBOX
    ring = np.array([[west, south], [east, south], [east, north], [west, north]])
    cells, _, _ = hn.polygon_coverage(ring, np.uint8(DEPTH), ellipsoid=ELLIPSOID, flat=True)
    cells = np.asarray(cells, dtype="uint64")
    levels = np.full(cells.size, DEPTH, dtype="uint8")
    cell_km2 = cell_area_m2(DEPTH) / 1e6

    t = time.perf_counter()
    frac = open_fraction_from_polygons(
        levels, cells, open_polygons=polys, refine=4, ellipsoid=ELLIPSOID
    )
    t_open = time.perf_counter() - t

    wet = frac > 0
    coastal = (frac > 0) & (frac < 1.0)
    print(f"Region {BBOX}, depth {DEPTH}, {cells.size} cells of {cell_km2:.3f} km2\n")
    print(f"open fraction      {t_open:6.2f} s")
    print(f"  all sea          {int((frac >= 1.0).sum()):>6}")
    print(f"  part sea (coast) {int(coastal.sum()):>6}")
    print(f"  no sea (land)    {int((frac == 0).sum()):>6}")
    print(f"  sea area         {float((frac * cell_km2).sum()):>10.1f} km2")

    # --------------------------------------------------------- the sea as a graph
    w_cells, w_frac, w_levels = cells[wet], frac[wet], levels[wet]
    t = time.perf_counter()
    first, second = passages_from_polygons(
        w_levels, w_cells, open_polygons=polys, ellipsoid=ELLIPSOID
    )
    t_pass = time.perf_counter() - t
    degree = np.bincount(np.concatenate([first, second]), minlength=w_cells.size)
    print(f"\npassages           {t_pass:6.2f} s")
    print(f"  edges            {first.size:>6} over {w_cells.size} wet cells")
    print(f"  mean degree      {degree.mean():>6.2f}  (4 is the most an edge-connected cell has)")
    print(f"  dead ends (deg 1){int((degree == 1).sum()):>6}")
    print(f"  isolated (deg 0) {int((degree == 0).sum()):>6}")

    t = time.perf_counter()
    reach = np.asarray(
        reachable_leaves(
            w_levels, w_cells, open_fraction=w_frac,
            passages=(first, second), containing=SEED, ellipsoid=ELLIPSOID,
        ),
        dtype=bool,
    )
    t_reach = time.perf_counter() - t
    print(f"\nreachable basin    {t_reach:6.2f} s")
    print(f"  in the basin     {int(reach.sum()):>6}")
    print(f"  wet but cut off  {int((~reach).sum()):>6}  (lakes, estuaries behind a closed edge)")

    report["cells"] = {
        "total": int(cells.size),
        "all_sea": int((frac >= 1.0).sum()),
        "coastal": int(coastal.sum()),
        "land": int((frac == 0).sum()),
        "sea_area_km2": round(float((frac * cell_km2).sum()), 1),
        "wet": int(wet.sum()),
        "reachable": int(reach.sum()),
        "wet_but_unreachable": int((~reach).sum()),
    }
    report["graph"] = {
        "edges": int(first.size),
        "mean_degree": round(float(degree.mean()), 4),
        "dead_ends": int((degree == 1).sum()),
        "isolated": int((degree == 0).sum()),
    }
    report["timings_s"] = {
        "open_fraction": round(t_open, 3),
        "passages": round(t_pass, 3),
        "reachable": round(t_reach, 3),
    }

    # ------------------------------------------- what the graph is good for: OBIS
    print("\n--- OBIS records against the reachable sea ---")
    region = Region.from_bbox(*BBOX)
    res = obis.search(region, filters={"startdate": "2020-01-01", "enddate": "2020-06-30"})
    rows = obis.to_cells(res.records, DEPTH)
    print(f"{len(rows)} records in {BBOX}, first half of 2020")

    # Index every record's cell against the three classes.
    by_cell = {int(c): i for i, c in enumerate(cells)}
    reach_of_wet = dict(zip((int(c) for c in w_cells), reach.tolist()))
    classes = {"reachable_sea": 0, "wet_but_unreachable": 0, "on_land": 0, "outside_grid": 0}
    land_species: dict[str, int] = {}
    for r in rows:
        cid = int(r["cell"])
        i = by_cell.get(cid)
        if i is None:
            classes["outside_grid"] += 1
        elif frac[i] == 0:
            classes["on_land"] += 1
            name = r.get("taxon_name") or f"AphiaID {r.get('taxon_id')}"
            land_species[name] = land_species.get(name, 0) + 1
        elif reach_of_wet.get(cid, False):
            classes["reachable_sea"] += 1
        else:
            classes["wet_but_unreachable"] += 1

    # OBIS sets its own ON_LAND flag, which `obis.FIELDS` requests. Two independent
    # methods for the same question, so report the confusion between them rather than
    # trusting either alone -- but count how many records carry *any* flag first.
    # Without that control, "OBIS did not flag it" cannot be told apart from "OBIS
    # said nothing", and the second is not evidence of disagreement.
    with_any_flag = sum(1 for r in rows if r.get("flags"))
    agree = {"both": 0, "ours_only": 0, "obis_only": 0, "neither": 0}
    for r in rows:
        i = by_cell.get(int(r["cell"]))
        ours = i is not None and frac[i] == 0
        theirs = "ON_LAND" in (r.get("flags") or [])
        key = "both" if (ours and theirs) else "ours_only" if ours else "obis_only" if theirs else "neither"
        agree[key] += 1

    total = max(sum(classes.values()), 1)
    for k, v in classes.items():
        print(f"  {k:<22}{v:>7}  {100*v/total:5.2f}%")
    if land_species:
        worst = sorted(land_species.items(), key=lambda kv: -kv[1])[:5]
        print("  most frequent on land:", ", ".join(f"{n} ({c})" for n, c in worst))

    print(f"  against OBIS's own ON_LAND flag ({with_any_flag} of {len(rows)} records "
          f"carry any flag at all):")
    for k, v in agree.items():
        print(f"    {k:<12}{v:>7}")
    if with_any_flag == 0:
        print("    -> OBIS asserts nothing here, so this is silence and not disagreement.")
        print("       Its ON_LAND flag cannot serve as a control in this region.")

    report["obis_2020_h1"] = {
        "vs_obis_on_land_flag": agree,
        "records_with_any_obis_flag": with_any_flag,
        "records": len(rows),
        "classes": classes,
        "on_land_species": dict(sorted(land_species.items(), key=lambda kv: -kv[1])[:10]),
        "provenance": res.provenance,
    }

    # ---------------------------------------- deliver the basin to ICES rectangles
    names = ices.cells_to_rectangles(w_cells[reach], DEPTH)
    inside = names[names != ""]
    uniq, counts = np.unique(inside, return_counts=True)
    print(f"\nreachable basin spans {uniq.size} ICES statistical rectangles")
    order = np.argsort(-counts)[:5]
    print("  largest:", ", ".join(f"{uniq[i]} ({counts[i]} cells)" for i in order))
    report["ices_rectangles"] = {
        "count": int(uniq.size),
        "largest": {str(uniq[i]): int(counts[i]) for i in order},
    }

    out = Path(__file__).parent / "results" / "coastal_connectivity.json"
    out.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
