"""Write an example species cube as a folder ready to share.

    pixi run -e test python examples/species_cube_folder.py CUBE VERSION [WEB_ADDRESS]

CUBE is ``celtic-sea-cetaceans`` (seconds), ``european-seas-cetaceans`` (0.9 million
records, about 5 minutes to read), ``european-seas-cetaceans-since-1980`` (the same
records, without the earlier years) or ``celtic-sea-all-species`` (2.4 million, about
20 minutes). Large sets of records are kept in ``data/records/`` and used again
if present. Reads OBIS, leaves out the datasets whose licence cannot
be used, builds the cube and writes ``data/cubes/CUBE/VERSION/`` (not committed).
Nothing is uploaded; WEB_ADDRESS is where the folder will be served, for the STAC
item. Needs the network, and committed code: the crate names the commit.
"""

from __future__ import annotations

import pickle
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from healpix_connector import __version__, cube, cube_files
from healpix_connector.connectors import obis
from healpix_connector.region import Region

ROOT = Path(__file__).resolve().parents[1]
CELTIC_SEA = (-11.0, 48.0, -5.0, 52.0)
EUROPEAN_SEAS = (-30.0, 25.0, 45.0, 75.0)  # a plain box: also part of North-West Africa and of the Red Sea
WHERE = "published by OBIS in the box 11 to 5 degrees west, 48 to 52 degrees north, counted per taxon, year and HEALPix cell."
EUROPE = WHERE.replace("11 to 5 degrees west, 48 to 52", "30 degrees west to 45 degrees east, 25 to 75")
# JNCC's share of European Seabirds At Sea: nearly all of it is also in the ESAS dataset
JNCC_IN_ESAS = "8426d16e-cb66-4b6e-8d3c-d8e8b977fc79"
CUBES = {
    "celtic-sea-cetaceans": {
        "bbox": CELTIC_SEA, "aphia_id": 2688, "max_uncertainty_m": None,  # WoRMS AphiaID of Cetacea
        "title": "Whales, dolphins and porpoises in the Celtic Sea: records per species, year and cell",
        "description": f"Occurrence records of Cetacea {WHERE}"},
    "european-seas-cetaceans": {
        "bbox": EUROPEAN_SEAS, "aphia_id": 2688, "max_uncertainty_m": 50_000.0, "copies": [JNCC_IN_ESAS],
        "title": "Whales, dolphins and porpoises in European seas: records per species, year and cell",
        "description": f"Occurrence records of Cetacea {EUROPE} Records with a stated uncertainty above 50 km are left out."},
    "european-seas-cetaceans-since-1980": {
        "bbox": EUROPEAN_SEAS, "aphia_id": 2688, "max_uncertainty_m": 50_000.0, "copies": [JNCC_IN_ESAS],
        "since": 1980, "records": "european-seas-cetaceans",
        "title": "Whales, dolphins and porpoises in European seas since 1980: records per species, year and cell",
        "description": f"Occurrence records of Cetacea {EUROPE} Records with a stated uncertainty above 50 km are left out."},
    "celtic-sea-all-species": {
        # A few records are uncertain by up to 2,932 km: they could be in any cell
        "bbox": CELTIC_SEA, "aphia_id": None, "max_uncertainty_m": 10_000.0,
        "title": "All species in the Celtic Sea: records per species, year and cell",
        "description": f"Occurrence records of all taxa {WHERE} Records with a stated uncertainty above 10 km are left out."},
}


def software_version() -> str:
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True, text=True).stdout
    if git("status", "--porcelain"):
        raise SystemExit("commit your changes first: the crate must name the code that made the cube")
    return f"{__version__}+g{git('rev-parse', '--short=10', 'HEAD').strip()}"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(name: str, bbox, aphia_id: int | None):
    """The records, their provenance and when reading them started."""
    kept = ROOT / "data" / "records" / f"{name}.pkl"
    if kept.exists():
        return pickle.loads(kept.read_bytes())  # written by this script
    started = now()
    found = obis.search(Region.from_bbox(*bbox), aphia_id=aphia_id, max_records=3_500_000)
    if len(found.records) > 100_000:
        kept.parent.mkdir(parents=True, exist_ok=True)
        kept.write_bytes(pickle.dumps((found.records, found.provenance, started), protocol=5))
    return found.records, found.provenance, started


def main(name: str, version: str, base_url: str | None = None) -> None:
    software, about = software_version(), CUBES[name]
    limit = about["max_uncertainty_m"]
    records, provenance, started = read(about.get("records", name), about["bbox"], about["aphia_id"])
    with ThreadPoolExecutor(4) as pool:
        datasets = {d["dataset_id"]: d for d in pool.map(obis.dataset_metadata, {r["dataset_id"] for r in records})}
    refused = sorted((d for d in datasets.values() if not cube_files.licence_id(d["license"])), key=lambda d: d["title"])
    ids = {d["dataset_id"] for d in refused}
    n_refused = sum(r["dataset_id"] in ids for r in records)
    records = [r for r in records if r["dataset_id"] not in ids]
    description = about["description"]
    if refused:
        description += (f" {n_refused:,} records of {len(refused)} datasets are left out because their licence is "
                        f"missing, unclear or cannot be combined: {'; '.join(d['title'] for d in refused)}.")

    since = about.get("since")
    if since:  # records without a usable year stay, so that the cube counts them as left out
        n = len(records)
        records = [r for r in records if (cube._year(r)[0] or since) >= since]
        description += f" {n - len(records):,} records from before {since} are left out."

    copies = [d for d in about.get("copies", []) if d in datasets and d not in ids]
    pairs = cube.overlaps(records)
    pairs["title"], pairs["other_title"] = (pairs[k].map(lambda d: datasets[d]["title"]) for k in ("dataset_id", "other_id"))
    print(pairs.head(15)[["shared", "records", "share", "title", "other_title"]].to_string())
    if copies:
        n = sum(r["dataset_id"] in copies for r in records)
        description += (f" {n:,} records are left out because another dataset here has nearly all of the same "
                        f"sightings: {'; '.join(datasets[d]['title'] for d in copies)}.")

    c = cube.build(records, provenance=provenance, max_uncertainty_m=limit, without_datasets=copies)
    # only the datasets whose records are in the cube, not those left out entirely
    counts = Counter(r["dataset_id"] for r in records if r["dataset_id"] not in copies
                     and cube._year(r)[1] is None and not (limit and cube._uncertainty(r) > limit))
    if sum(counts.values()) != c.n_records:
        raise SystemExit("the records counted per dataset are not those in the cube")
    used = sorted(({**datasets[k], "records": n} for k, n in counts.items()), key=lambda d: -d["records"])
    folder = cube_files.write(
        c, ROOT / "data" / "cubes" / name / version, name=name, version=version,
        title=about["title"], description=description,
        recipe={"connector": "obis", "aphia_id": about["aphia_id"], "bbox": about["bbox"], "depth": c.depth,
                "max_uncertainty_m": limit, "since": since, "script": "examples/species_cube_folder.py",
                "datasets_left_out": [{"dataset_id": d["dataset_id"], "title": d["title"], "license": d["license"]}
                                      for d in refused],
                "copies_left_out": [{"dataset_id": d, "title": datasets[d]["title"]} for d in copies],
                "datasets_that_overlap": pairs[(pairs["shared"] >= 100) & (pairs["share"] >= 0.1)
                                               & ~pairs["dataset_id"].isin(copies) & ~pairs["other_id"].isin(copies)]
                .round({"share": 2}).to_dict("records")},
        datasets=used, bbox=about["bbox"], geoparquet=True, started=started, ended=now(), software_version=software,
        base_url=base_url, publisher={"name": "LifeWatch ERIC", "url": "https://ror.org/04c04g438"},
        creator={"name": "Anne Fouilloux", "orcid": "https://orcid.org/0000-0002-1784-2920"})
    print(folder, f"{c.n_records:,} records, {len(used)} datasets, left out: {c.left_out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
