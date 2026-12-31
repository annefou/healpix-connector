"""A species cube on the fly: whales, dolphins and porpoises in the Celtic Sea.

Reads the OBIS records, builds one cube at the finest HEALPix level, and computes
two other grids from it: 6.4 km HEALPix cells and the 10 km and 1 km EEA grids. The
EEA counts are checked against counting the records on that grid directly.

    pixi run -e test python examples/celtic_sea_cetacean_cube.py

Needs the network. Writes ``results/celtic_sea_cetacean_cube.json``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from healpix_connector import cube
from healpix_connector.connectors import obis
from healpix_connector.region import Region
from healpix_connector.reporting import EEA_CRS, ReportingGrid, _to_projected

BBOX = (-11.0, 48.0, -5.0, 52.0)
CETACEA = 2688  # WoRMS AphiaID
OUT = Path(__file__).parent / "results" / "celtic_sea_cetacean_cube.json"


def timed(f, *args, **kwargs):
    start = time.perf_counter()
    result = f(*args, **kwargs)
    return result, round(time.perf_counter() - start, 2)


def main() -> None:
    found, t_read = timed(obis.search, Region.from_bbox(*BBOX), aphia_id=CETACEA)
    c, t_build = timed(cube.build, found.records, provenance=found.provenance)
    print(f"{len(found.records):,} records read in {t_read} s; cube of {len(c.table):,} rows "
          f"and {c.n_records:,} records in {t_build} s; left out: {c.left_out}")
    report = {"bbox": BBOX, "taxon": "Cetacea (AphiaID 2688)", "retrieved_at": found.provenance["retrieved_at"],
              "records_read": len(found.records), "records_kept": c.n_records, "left_out": c.left_out,
              "rows_stored": len(c.table), "seconds": {"read": t_read, "build": t_build}, "grids": {}}

    # the same records, counted on the EEA grid without going through HEALPix
    in_cube = {id(r) for r in found.records if cube._year(r)[1] is None}
    kept = [r for r in found.records if id(r) in in_cube]
    x, y = _to_projected(EEA_CRS, np.array([r["decimalLongitude"] for r in kept]),
                         np.array([r["decimalLatitude"] for r in kept]))

    grids = {"HEALPix level 10": lambda: c.at_level(10)}
    eea = {f"EEA {m // 1000} km": ReportingGrid.eea(float(m), BBOX) for m in (10_000, 1_000)}
    for name, grid in eea.items():
        # the 1 km range would list millions of squares for the vaguest records
        grids[name] = lambda g=grid: c.on_grid(g, uncertainty=g.resolution_m > 1_000)
    for name, compute in grids.items():
        t, seconds = timed(compute)
        row = {"rows": len(t), "records": int(t["n"].sum()), "seconds": seconds}
        if "n_certain" in t:
            row.update(certain=int(t["n_certain"].sum()), unknown=int(t["n_unknown"].sum()),
                       rows_only_possible=int((t["n"] == 0).sum()))
        if name in eea:
            direct = np.bincount(eea[name].index_of_projected(x, y), minlength=eea[name].n_squares)
            stored = np.bincount(t["square"], weights=t["n"], minlength=eea[name].n_squares)
            row["records_in_the_wrong_square"] = int(np.abs(direct - stored).sum() / 2)
        report["grids"][name] = row
        print(name, row)
    OUT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
