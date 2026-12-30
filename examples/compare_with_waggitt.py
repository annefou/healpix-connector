"""Do OBIS record counts show the same broad patterns as survey-based density maps?

    pixi run -e test python examples/compare_with_waggitt.py CUBE_FOLDER ASCII_ZIP

ASCII_ZIP is https://doi.org/10.5061/dryad.mw6m905sz (CC0; an open copy is Zenodo
record 4118581): modelled densities of 12 cetacean species at 10 km, per month,
from standardised surveys of 1980-2018 (Waggitt et al. 2020, 10.1111/1365-2664.13525).
Its authors recommend them for relative densities and broad-scale distribution, not
for absolute or fine-scale ones, so only ranks are compared, on 50 km blocks.

Method, written before looking at any result:

- The cube's records of 1980-2018 are counted on the paper's own grid (10 km, UTM 30N)
  with ``Cube.on_grid``, then added up in blocks of 5 x 5 squares. Density is the mean
  of the 12 months and of the block's sea squares. Subspecies count as their species;
  records known only to genus or family are not used.
- **Raw**: Spearman rank correlation of records with density, over all blocks.
- **Share** (the main result): the species' share of the records of the 12 species,
  against its share of their modelled density, in blocks with at least 20 records.
  Shares cancel much of the effort that all the species have in common.
- 95 % intervals come from resampling areas of 500 km, because neighbours are alike.
- **Right species**: each species' share of records is also correlated with the share of
  the 11 others. If records carry real information, its own map should rank first.
- Bottlenose dolphin is reported but not judged: the paper models offshore animals only.

This is not a fully independent test: some surveys behind the maps may also be in OBIS.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np

from healpix_connector import cube_files
from healpix_connector.reporting import ReportingGrid

ROOT = Path(__file__).resolve().parents[1]
YEARS, MIN_RECORDS, BLOCK, AREA = (1980, 2018), 20, 5, 10  # squares per block, blocks per area
SPECIES = {  # file name in the archive: accepted name in WoRMS
    "HarbourPorpoise": "Phocoena phocoena", "CommonDolphin": "Delphinus delphis",
    "BottlenoseDolphin": "Tursiops truncatus", "MinkeWhale": "Balaenoptera acutorostrata",
    "FinWhale": "Balaenoptera physalus", "SpermWhale": "Physeter macrocephalus",
    "StripedDolphin": "Stenella coeruleoalba", "RissosDolphin": "Grampus griseus",
    "PilotWhale": "Globicephala melas", "KillerWhale": "Orcinus orca",
    "WhitebeakedDolphin": "Lagenorhynchus albirostris", "WhitesidedDolphin": "Leucopleurus acutus"}


def density(archive: zipfile.ZipFile, name: str) -> tuple[np.ndarray, dict]:
    """Mean of the 12 monthly maps, south row first, and the grid they are on."""
    total = 0.0
    for month in range(1, 13):
        text = archive.read(f"ASCII/Fitted/MERP_EUR_{name}Fitted_{month:02d}_EUROPE_UTM30N.asc").decode()
        lines = text.splitlines()
        head = {k.lower(): float(v) for k, v in (line.split() for line in lines[:6])}
        a = np.loadtxt(io.StringIO("\n".join(lines[6:])))
        if a.shape != (head["nrows"], head["ncols"]):
            raise ValueError(f"{name}, month {month}: {a.shape} is not the size its header gives")
        a[a == head["nodata_value"]] = np.nan
        total = total + a
    return (total / 12)[::-1], head


def blocks(a: np.ndarray, how) -> np.ndarray:
    n, m = a.shape
    return how(a.reshape(n // BLOCK, BLOCK, m // BLOCK, BLOCK), axis=(1, 3))


def spearman(a, b) -> float:
    import pandas as pd

    r = np.corrcoef(pd.Series(a).rank(), pd.Series(b).rank())[0, 1]
    return float(r)


def interval(a, b, area, rng, times: int = 500) -> list[float]:
    members = [np.flatnonzero(area == k) for k in np.unique(area)]
    draws = [spearman(a[i], b[i]) for i in (np.concatenate([members[k] for k in rng.integers(0, len(members), len(members))])
                                            for _ in range(times))]
    return [round(float(v), 2) for v in np.nanpercentile(draws, [2.5, 97.5])]


def main(folder: str, archive_path: str) -> None:
    import warnings

    import pandas as pd

    archive = zipfile.ZipFile(archive_path)
    maps = {k: density(archive, k) for k in SPECIES}
    head = next(iter(maps.values()))[1]
    if any(h != head for _, h in maps.values()):
        raise ValueError("the maps are not all on one grid")
    grid = ReportingGrid("EPSG:32630", head["cellsize"], head["xllcorner"], head["yllcorner"],
                         int(head["ncols"]), int(head["nrows"]))
    cube = cube_files.read(folder)
    t = cube.on_grid(grid, uncertainty=False)
    t = t[t["year"].between(*YEARS)]

    sea = np.all([np.isfinite(d) for d, _ in maps.values()], axis=0)
    records, model = {}, {}
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice")
        for k, name in SPECIES.items():
            mine = t[t["taxon_name"].str.split().str[:2].str.join(" ") == name]
            n = np.bincount(mine["square"], weights=mine["n"], minlength=grid.n_squares).reshape(grid.n_north, grid.n_east)
            records[k] = blocks(np.where(sea, n, 0), np.sum).ravel()
            model[k] = blocks(np.where(sea, maps[k][0], np.nan), np.nanmean).ravel()
    ok = np.isfinite(model["HarbourPorpoise"])
    n_rows, n_cols = grid.n_north // BLOCK, grid.n_east // BLOCK
    row, col = np.divmod(np.arange(n_rows * n_cols), n_cols)
    area = (row // AREA) * 1000 + col // AREA
    all_records, all_model = sum(records.values()), sum(model.values())
    enough = ok & (all_records >= MIN_RECORDS)
    share = {k: records[k][enough] / all_records[enough] for k in SPECIES}
    share_model = {k: model[k][enough] / all_model[enough] for k in SPECIES}

    rng, out = np.random.default_rng(0), []
    for k, name in SPECIES.items():
        cross = {j: spearman(share[k], share_model[j]) for j in SPECIES}
        out.append({
            "species": name, "records": int(records[k][ok].sum()),
            "raw": round(spearman(records[k][ok], model[k][ok]), 2),
            "raw_95": interval(records[k][ok], model[k][ok], area[ok], rng),
            "share": round(cross[k], 2), "share_95": interval(share[k], share_model[k], area[enough], rng),
            "rank_of_own_map": 1 + sum(v > cross[k] for v in cross.values()),
            "best_map": SPECIES[max(cross, key=cross.get)]})
    result = {"cube": cube.provenance.get("cube", {}), "retrieved_at": cube.provenance.get("retrieved_at"),
              "years": YEARS, "blocks": int(ok.sum()), "blocks_with_enough_records": int(enough.sum()),
              "min_records": MIN_RECORDS, "block_km": BLOCK * 10, "species": out}
    target = ROOT / "examples" / "results" / "compare_with_waggitt.json"
    target.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(f"{result['blocks']} blocks, {result['blocks_with_enough_records']} with at least {MIN_RECORDS} records")
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__":
    main(*sys.argv[1:3])
