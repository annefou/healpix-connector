"""Write the Celtic Sea whale, dolphin and porpoise cube as a folder ready to share.

    pixi run -e test python examples/celtic_sea_cube_folder.py VERSION [WEB_ADDRESS]

Reads OBIS, builds the cube, looks up the licence of every source dataset and
writes ``data/cubes/celtic-sea-cetaceans/VERSION/`` (not committed). Nothing is
uploaded; WEB_ADDRESS is where the folder will be served, for the STAC item. Needs the network, and committed code: the crate names the commit.
"""

from __future__ import annotations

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
NAME = "celtic-sea-cetaceans"
BBOX = (-11.0, 48.0, -5.0, 52.0)
CETACEA = 2688  # WoRMS AphiaID


def software_version() -> str:
    git = lambda *a: subprocess.run(["git", "-C", str(ROOT), *a], check=True, capture_output=True, text=True).stdout
    if git("status", "--porcelain"):
        raise SystemExit("commit your changes first: the crate must name the code that made the cube")
    return f"{__version__}+g{git('rev-parse', '--short=10', 'HEAD').strip()}"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main(version: str, base_url: str | None = None) -> None:
    software = software_version()
    started = now()
    found = obis.search(Region.from_bbox(*BBOX), aphia_id=CETACEA)
    c = cube.build(found.records, provenance=found.provenance)
    # only the datasets whose records are in the cube, not those left out entirely
    counts = Counter(r["dataset_id"] for r in found.records if cube._year(r)[1] is None)
    if sum(counts.values()) != c.n_records:
        raise SystemExit("the records counted per dataset are not those in the cube")
    with ThreadPoolExecutor(4) as pool:
        datasets = list(pool.map(obis.dataset_metadata, counts))
    ended = now()
    datasets = sorted(({**d, "records": counts[d["dataset_id"]]} for d in datasets), key=lambda d: -d["records"])
    folder = cube_files.write(
        c, ROOT / "data" / "cubes" / NAME / version, name=NAME, version=version,
        title="Whales, dolphins and porpoises in the Celtic Sea: records per species, year and cell",
        description="Occurrence records of Cetacea published by OBIS in the box 11 to 5 degrees west, "
                    "48 to 52 degrees north, counted per taxon, year and HEALPix cell.",
        recipe={"connector": "obis", "aphia_id": CETACEA, "bbox": BBOX, "depth": c.depth,
                "max_uncertainty_m": None, "script": "examples/celtic_sea_cube_folder.py"},
        datasets=datasets, bbox=BBOX, geoparquet=True, started=started, ended=ended, software_version=software,
        base_url=base_url, publisher={"name": "LifeWatch ERIC", "url": "https://ror.org/04c04g438"},
        creator={"name": "Anne Fouilloux", "orcid": "https://orcid.org/0000-0002-1784-2920"})
    print(folder, f"{c.n_records:,} records, {len(datasets)} datasets")


if __name__ == "__main__":
    main(*sys.argv[1:3])
