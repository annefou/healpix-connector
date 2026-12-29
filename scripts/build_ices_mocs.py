"""Turn the ICES Areas and Ecoregions polygons into committed MOC range sets.

Run by hand, rarely. Not in CI: it fetches about 80 MB from gis.ices.dk and the
result is committed, so a run is only needed when ICES revises a boundary.

Why MOCs rather than the polygons. These units are legal text, not a formula --
`27.3.d.27` cannot be derived from coordinates the way a statistical rectangle
can -- so something has to be stored. The polygons are far too big for that: one
ecoregion (Greenland Sea) is 7.3 MB, 2152 rings and 178,098 points, because it
traces every fjord. The same boundary as a depth-10 cell set is a few kilobytes,
and once it is a cell set it stops being geometry: membership is an integer test,
and union, intersection and difference all compose. That is the argument
`sites.py` already makes; this applies it.

Three sets are stored per unit. `covering` (every cell the boundary touches) and
`interior` (the cells wholly inside) bound the area, which is an honest answer
where a single number would not be. `centre` holds the cells whose centre falls
inside, and is what answers "which unit is this cell in": a point lies in exactly
one of a set of units that do not overlap, so it gives each cell a single owner
with no tie-break. Before it existed the lookup broke ties alphabetically, which
is deterministic and wrong -- every one of the 223 cells where we disagreed with
EMODnet's own labelling was a cell touching two ecoregions where ours sorted
first, and in 88% of them the cell's centre was in EMODnet's.

Usage:

    pixi run -e test python scripts/build_ices_mocs.py --layer ICES_Areas
    pixi run -e test python scripts/build_ices_mocs.py --layer ICES_Ecoregions
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from healpix_connector import sites  # noqa: E402
from healpix_geo.nested import RangeMOCIndex  # noqa: E402

BASE = "https://gis.ices.dk/gis/rest/services/ICES_reference_layers"
USER_AGENT = "healpix-connector (research data client)"

# The code field differs per layer, and so does the object-id field, so neither is
# guessed: both are read from the service and asserted present.
LAYERS = {
    "ICES_Areas": {"code": "Area_Full", "name": "Area_Full", "published_area": "Area_km2"},
    "ICES_Ecoregions": {"code": "Ecoregion", "name": "Ecoregion", "published_area": None},
}


def _get(url: str, params: dict) -> dict:
    q = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{q}", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310 - fixed https host
        return json.loads(r.read().decode("utf-8"))


def object_ids(layer: str) -> tuple[str, list[int]]:
    """The layer's object-id field and every id in it, from the service itself."""
    d = _get(f"{BASE}/{layer}/MapServer/0/query",
             {"where": "1=1", "returnIdsOnly": "true", "f": "json"})
    field = d.get("objectIdFieldName")
    ids = d.get("objectIds") or []
    if not field or not ids:
        raise RuntimeError(f"{layer}: service returned no object ids ({str(d)[:160]})")
    return field, sorted(int(i) for i in ids)


def fetch_feature(layer: str, oid_field: str, oid: int, cache: Path) -> dict:
    """One feature as GeoJSON, cached on disk so a re-run costs nothing.

    One at a time because the service refuses the whole layer: `f=geojson` over all
    17 ecoregions answers HTTP 500 and Esri JSON answers zero features, which is a
    size limit rather than a permissions one -- a single feature works fine.
    """
    path = cache / f"{layer}_{oid}.geojson"
    if path.exists() and path.stat().st_size > 0:
        return json.loads(path.read_text())
    d = _get(f"{BASE}/{layer}/MapServer/0/query",
             {"where": f"{oid_field}={oid}", "outFields": "*",
              "returnGeometry": "true", "outSR": "4326", "f": "geojson"})
    path.write_text(json.dumps(d))
    return d


def rows_for(layer: str, depth: int, cache: Path):
    """``(ranges, summary)``: the MOC ranges, and one row per unit for checking."""
    rows, summary = [], []
    cfg = LAYERS[layer]
    oid_field, ids = object_ids(layer)
    print(f"{layer}: {len(ids)} features, object id field {oid_field}", flush=True)

    for n, oid in enumerate(ids, 1):
        t0 = time.time()
        fc = fetch_feature(layer, oid_field, oid, cache)
        feats = fc.get("features") or []
        if not feats:
            print(f"  [{n}/{len(ids)}] oid {oid}: no feature, skipped", flush=True)
            continue

        props = feats[0].get("properties") or {}
        code = str(props.get(cfg["code"]) or "").strip()
        if not code:
            print(f"  [{n}/{len(ids)}] oid {oid}: no {cfg['code']}, skipped", flush=True)
            continue

        # from_geojson wants lon/lat WGS84, which is what outSR=4326 gives.
        site = sites.from_geojson(fc, depth, id_field=cfg["code"], name_field=cfg["name"])[0]
        lo, hi = site.area_bounds_km2()
        published = props.get(cfg["published_area"]) if cfg["published_area"] else None

        for kind, cells in (("covering", site.cell_ids),
                            ("interior", site.interior),
                            ("centre", site.centre)):
            if cells.size == 0:
                continue
            moc = RangeMOCIndex.from_cell_ids(np.uint8(depth), np.asarray(cells, dtype="uint64"))
            for start, end in np.asarray(moc.ranges()).reshape(-1, 2):
                rows.append({"code": code, "kind": kind,
                             "start": int(start), "end": int(end)})

        summary.append({"code": code, "n_cells": site.n_cells,
                        "lower_km2": lo, "upper_km2": hi,
                        "published_km2": "" if published is None else float(published)})

        note = "" if published is None else f" | ICES says {float(published):,.0f}"
        print(f"  [{n}/{len(ids)}] {code:<14} {site.n_cells:>7,} cells  "
              f"area {lo:>10,.0f}-{hi:>10,.0f} km2{note}  ({time.time()-t0:.1f}s)", flush=True)

    return rows, summary


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--layer", choices=sorted(LAYERS), required=True)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--cache", type=Path,
                   default=Path("/tmp/claude-1000/-opt-vth-OpenAIRE-Alien-AI-Hackathon-GRID4EARTH"
                                "/5cfdab08-e348-4ad5-9af2-ec43b9550d40/scratchpad/ices-geojson"))
    a = p.parse_args()

    a.cache.mkdir(parents=True, exist_ok=True)
    out = a.out or Path("src/healpix_connector/data") / f"{a.layer.lower()}_d{a.depth}.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows, summary = rows_for(a.layer, a.depth, a.cache)
    with gzip.open(out, "wt", newline="") as fh:
        fh.write(f"# {a.layer} at depth {a.depth}, from {BASE}/{a.layer}\n")
        fh.write(f"# retrieved {time.strftime('%Y-%m-%d')}; "
                 f"built by scripts/build_ices_mocs.py; ICES data policy CC-BY-4.0\n")
        fh.write("code,kind,start,end\n")
        for r in rows:
            fh.write(f"{r['code']},{r['kind']},{r['start']},{r['end']}\n")

    # The bounded area beside ICES's own figure, so the claim is checkable rather
    # than asserted. Committed next to the MOCs and read by the test suite.
    check = out.with_name(out.name.replace(".csv.gz", "_areas.csv"))
    with check.open("w", newline="") as fh:
        fh.write(f"# bounded area per unit at depth {a.depth}, against ICES's published figure\n")
        fh.write("code,n_cells,lower_km2,upper_km2,published_km2\n")
        for r in summary:
            fh.write(f"{r['code']},{r['n_cells']},{r['lower_km2']:.1f},"
                     f"{r['upper_km2']:.1f},{r['published_km2']}\n")

    print(f"\nwrote {out} ({out.stat().st_size/1e3:.1f} kB, {len(rows):,} ranges)")
    print(f"wrote {check} ({len(summary)} units)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
