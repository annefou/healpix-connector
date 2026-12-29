"""Write a species cube as a folder that others can use, cite and check.

The folder holds the counts themselves and everything needed to understand them:

- ``counts.csv.gz``: the stored cube, one row per taxon, year, cell and stated
  uncertainty. :func:`read` gives the :class:`~healpix_connector.cube.Cube` back.
- ``map.zarr``: totals per cell at a coarser depth, as DGGS-Zarr, for viewers.
- ``recipe.json``: what was asked, so the cube can be built again.
- ``datasets.csv``: the source datasets, with their licence and citation.
- ``item.json``: a STAC item, for a catalogue.
- ``ro-crate-metadata.json``: a Process Run Crate, saying what was run, with which
  version, by whom, when, on which data and with what result.
- ``README.md``: the same, for a person.

Nothing is uploaded. A folder is never overwritten: a rebuilt cube is a new
version, because the repositories change and the counts with them.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import uuid
from pathlib import Path

import numpy as np

from healpix_connector import __version__
from healpix_connector.cube import Cube
from healpix_connector.dggs_zarr import cell_dataset, raster_bands

URL = "https://github.com/annefou/healpix-connector"
PROCESS_RUN = "https://w3id.org/ro/wfrun/process/0.6"
_TERMS = {  # used in the crate, but not in the RO-Crate 1.1 vocabulary
    "sha256": "https://w3id.org/ro/terms/workflow-run#sha256",
    "creditText": "http://schema.org/creditText",
}
_LICENCES = {  # from the least to the most restrictive
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-NC-4.0": "https://creativecommons.org/licenses/by-nc/4.0/",
}


def licence_id(text: str | None) -> str | None:
    """The SPDX id of a licence statement, or None if it is not one we can combine.

    Reads the CC0, CC-BY and CC-BY-NC statements that GBIF and OBIS datasets use,
    whether a URL, a code or a sentence. Share-alike and no-derivatives licences
    return None: they limit what a cube made from several datasets may be.
    """
    t = re.sub(r"[\s_-]+", " ", (text or "").lower())
    if re.search(r"share ?alike|no ?deriv|by( nc)? (sa|nd)\b", t):
        return None
    if re.search(r"non ?commercial|\bby nc\b", t):
        return "CC-BY-NC-4.0"
    if re.search(r"\bcc ?0\b|cc zero|public ?domain|publicdomain/zero", t):
        return "CC0-1.0"
    if re.search(r"\bcc by\b|licenses/by/|creative commons attribution", t):
        return "CC-BY-4.0"
    return None


def combined_licence(datasets: list[dict]) -> str:
    """The licence a cube must carry: the most restrictive of its datasets'.

    Raises ValueError, naming the datasets, if any licence is missing or cannot be
    combined. That is for a person to settle, not for a default.
    """
    unclear = [d.get("title") or d.get("dataset_id") for d in datasets if not licence_id(d.get("license"))]
    if unclear or not datasets:
        raise ValueError(f"no usable licence for {len(unclear)} dataset(s): {unclear[:5]}")
    order = list(_LICENCES)
    return max((licence_id(d["license"]) for d in datasets), key=order.index)


def map_dataset(cube: Cube, depth: int = 10):
    """Totals per cell over every taxon and year, as a DGGS dataset for viewers."""
    t = cube.at_depth(depth)
    seen = t[t["n"] > 0].groupby("cell")["taxon_id"].nunique()
    g = t.groupby("cell")[["n", "n_certain", "n_possible"]].sum()
    text = {"records": ("n", "records published in the cell"),
            "records_certain": ("n_certain", "records whose whole uncertainty circle is in the cell"),
            "records_possible": ("n_possible", "records that may belong in the cell")}
    variables = {name: (g[col].to_numpy(dtype=np.int32), {"long_name": label, "units": "1"})
                 for name, (col, label) in text.items()}
    variables["taxa"] = (seen.reindex(g.index, fill_value=0).to_numpy(dtype=np.int32),
                         {"long_name": "taxa with at least one record published in the cell", "units": "1"})
    return cell_dataset(g.index.to_numpy(dtype=np.uint64), depth, variables,
                        {"comment": "Counts of records, not abundance. No value means nothing was recorded."})


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, content) -> None:
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _source_url(d: dict) -> str:
    if d.get("doi"):
        return "https://doi.org/" + re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d["doi"])
    return d.get("url") or f"urn:uuid:{d['dataset_id']}"


def write(cube: Cube, folder, *, name: str, version: str, title: str, description: str,
          recipe: dict, datasets: list[dict], creator: dict, started: str, ended: str,
          bbox=None, map_depth: int = 10, base_url: str | None = None,
          software_version: str = __version__) -> Path:
    """Write ``cube`` to a new ``folder`` and return its path.

    ``datasets`` is one dict per source dataset, with ``dataset_id``, ``title``,
    ``license`` (as the source states it), ``citation``, ``url`` or ``doi``, and
    ``records``. The cube's licence is worked out from them with
    :func:`combined_licence`. ``creator`` has a ``name`` and an ``orcid`` URL.
    ``started`` and ``ended`` are ISO 8601 times with a time zone.

    ``base_url`` is where the folder will be served, if that is known; without it
    the STAC item uses relative links. ``software_version`` should say more than
    the release when the code is not a release.
    """
    import csv

    if not cube.n_records:
        raise ValueError("the cube is empty: there is nothing to publish")
    licence = combined_licence(datasets)
    folder = Path(folder)
    folder.mkdir(parents=True)  # refuses an existing folder: versions are never overwritten

    table = cube.table.copy()
    table.insert(1, "taxon_name", table["taxon_id"].map(cube.taxa))
    with open(folder / "counts.csv.gz", "wb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as z:
        z.write(table.to_csv(index=False, lineterminator="\n").encode())  # same cube, same bytes

    ds = map_dataset(cube, map_depth)
    ds.attrs.update(title=title, license=licence)
    ds.to_zarr(folder / "map.zarr", mode="w-", zarr_format=3, consolidated=True)

    _json(folder / "recipe.json", {"name": name, "version": version, "recipe": recipe,
                                   "provenance": cube.provenance})
    columns = ["dataset_id", "title", "license", "license_id", "records", "url", "citation"]
    with open(folder / "datasets.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, columns, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        for d in datasets:
            w.writerow({**d, "license_id": licence_id(d["license"]), "url": _source_url(d)})

    years = int(cube.table["year"].min()), int(cube.table["year"].max())
    if bbox is None:
        lon, lat = cube._positions()
        bbox = [float(lon.min()), float(lat.min()), float(lon.max()), float(lat.max())]
    bbox = [float(v) for v in bbox]
    _readme(folder, cube, title, description, name, version, licence, datasets, creator, ended,
            years, map_depth, software_version)
    _stac(folder, cube, ds, title, description, name, version, licence, datasets, creator, ended,
          years, bbox, base_url, software_version)
    _crate(folder, title, description, name, version, licence, datasets, creator, started, ended,
           software_version)
    return folder


def read(folder) -> Cube:
    """The :class:`~healpix_connector.cube.Cube` stored in a folder made by :func:`write`."""
    import pandas as pd

    folder = Path(folder)
    provenance = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))["provenance"]
    t = pd.read_csv(folder / "counts.csv.gz", dtype={"cell": np.uint64, "uncertainty_m": float},
                    keep_default_na=False, na_values={"uncertainty_m": [""]})
    taxa = dict(zip(t["taxon_id"], t["taxon_name"]))
    made = provenance["cube"]
    return Cube(made["depth"], t.drop(columns="taxon_name"), taxa, made["left_out"], provenance)


def _readme(folder, cube, title, description, name, version, licence, datasets, creator, ended,
            years, map_depth, software_version):
    left = ", ".join(f"{v:,} ({k})" for k, v in cube.left_out.items()) or "none"
    (folder / "README.md").write_text(f"""# {title}

{description}

- **Version:** {name}, {version}, finished {ended}
- **Content:** {cube.n_records:,} records of {len(cube.taxa)} taxa, {years[0]} to {years[1]}, in {len(cube.table):,} rows
- **Records left out:** {left}
- **Licence:** [{licence}]({_LICENCES[licence]}), the most restrictive of the {len(datasets)} source datasets
- **Made by:** [{creator['name']}]({creator['orcid']}) with [healpix-connector]({URL}) {software_version}

**Counts are not abundance.** They say how many records exist, which depends on where
people looked. No row means nothing was recorded, not that the taxon is absent.

## Files

| File | Content |
| --- | --- |
| `counts.csv.gz` | The cube |
| `map.zarr` | Totals per HEALPix cell at depth {map_depth}, for maps |
| `datasets.csv` | The source datasets. Credit them when you use the cube |
| `recipe.json` | What was asked, and when the records were read |
| `item.json` | STAC item |
| `ro-crate-metadata.json` | How the cube was made (RO-Crate, Process Run Crate) |

## Columns of `counts.csv.gz`

| Column | Meaning |
| --- | --- |
| `taxon_id`, `taxon_name` | As given by the repository ({cube.provenance['cube']['taxonomy']}) |
| `year` | Year of the event, not of publication |
| `cell` | HEALPix cell at depth {cube.depth}, NESTED, WGS84 |
| `uncertainty_m` | Stated uncertainty of the position in metres; empty if none is stated |
| `n` | Number of records |

## Use it on another grid

```python
from healpix_connector import cube_files
from healpix_connector.reporting import ReportingGrid

cube = cube_files.read(".")
cube.at_depth(10)                                              # coarser HEALPix cells
cube.on_grid(ReportingGrid.eea(10_000.0, (-11, 48, -5, 52)))   # the 10 km EEA grid
```
""", encoding="utf-8")


def _asset(folder, file, media, title, roles, base_url):
    path = folder / file
    asset = {"href": f"{base_url.rstrip('/')}/{file}" if base_url else f"./{file}",
             "type": media, "title": title, "roles": roles}
    if path.is_file():
        # a multihash: 0x12 is SHA-256, 0x20 its length in bytes
        asset.update({"file:size": path.stat().st_size, "file:checksum": "1220" + _sha256(path)})
    return asset


def _stac(folder, cube, ds, title, description, name, version, licence, datasets, creator, ended,
          years, bbox, base_url, software_version):
    w, s, e, n = bbox
    a = lambda *args: _asset(folder, *args, base_url)
    zarr = a("map.zarr", "application/vnd.zarr; version=3", "Totals per cell, for maps", ["data", "visual"])
    zarr["raster:bands"] = raster_bands(ds)
    _json(folder / "item.json", {
        "type": "Feature", "stac_version": "1.0.0",
        "stac_extensions": ["https://stac-extensions.github.io/file/v2.1.0/schema.json",
                            "https://stac-extensions.github.io/processing/v1.2.0/schema.json",
                            "https://stac-extensions.github.io/raster/v1.1.0/schema.json"],
        "id": f"{name}-{version}", "bbox": bbox,
        "geometry": {"type": "Polygon", "coordinates": [[[w, s], [e, s], [e, n], [w, n], [w, s]]]},
        "properties": {
            "title": title, "description": description, "license": licence,
            "datetime": None, "start_datetime": f"{years[0]:04d}-01-01T00:00:00Z",
            "end_datetime": f"{years[1]:04d}-12-31T23:59:59Z", "created": _utc(ended),
            "providers": [{"name": creator["name"], "url": creator["orcid"], "roles": ["processor"]},
                          {"name": cube.provenance["cube"]["repository"], "roles": ["producer"],
                           "description": "The source datasets are listed in datasets.csv"}],
            "processing:datetime": _utc(ended),
            "processing:software": {"healpix-connector": software_version},
            "processing:lineage": f"{cube.n_records} records of {len(datasets)} datasets counted per "
                                  f"taxon, year and HEALPix cell at depth {cube.depth} (NESTED, WGS84).",
        },
        "links": [{"rel": "license", "href": _LICENCES[licence], "type": "text/html"}]
                 + [{"rel": "derived_from", "href": _source_url(d), "title": d.get("title")} for d in datasets],
        "assets": {
            "counts": a("counts.csv.gz", "application/gzip", "Counts per taxon, year and cell", ["data"]),
            "map": zarr,
            "datasets": a("datasets.csv", "text/csv", "Source datasets and licences", ["metadata"]),
            "recipe": a("recipe.json", "application/json", "Recipe and provenance", ["metadata"]),
            "readme": a("README.md", "text/markdown", "Description", ["metadata"]),
            "crate": {k: v for k, v in a("ro-crate-metadata.json", "application/ld+json", "How it was made",
                                         ["metadata"]).items() if not k.startswith("file:")},
        },
    })


def _utc(when: str) -> str:
    from datetime import datetime, timezone

    t = datetime.fromisoformat(when)
    if t.tzinfo is None:
        raise ValueError(f"a time needs its time zone, got {when}")
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _crate(folder, title, description, name, version, licence, datasets, creator, started, ended,
           software_version):
    ref = lambda i: {"@id": i}
    files = {"counts.csv.gz": ("Counts per taxon, year and cell", "application/gzip"),
             "datasets.csv": ("Source datasets and their licences", "text/csv"),
             "recipe.json": ("Recipe and provenance", "application/json"),
             "item.json": ("STAC item", "application/geo+json"),
             "README.md": ("Description", "text/markdown")}
    # the same cube gives the same run id
    run = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, f'{name}/{version}/{ended}/' + _sha256(folder / 'counts.csv.gz'))}"
    tool = f"{URL}#{software_version}"
    sources = {_source_url(d): d for d in datasets}
    graph = [
        {"@id": "ro-crate-metadata.json", "@type": "CreativeWork", "about": ref("./"),
         "conformsTo": ref("https://w3id.org/ro/crate/1.1")},
        {"@id": "./", "@type": "Dataset", "name": title, "description": description, "version": version,
         "identifier": f"{name}-{version}", "datePublished": _utc(ended), "license": ref(_LICENCES[licence]),
         "author": ref(creator["orcid"]), "conformsTo": [ref(PROCESS_RUN)],
         "hasPart": [ref(f) for f in files] + [ref("map.zarr/")], "mentions": [ref(run)],
         "isBasedOn": [ref(u) for u in sources]},
        {"@id": PROCESS_RUN, "@type": "CreativeWork", "name": "Process Run Crate", "version": "0.6"},
        {"@id": _LICENCES[licence], "@type": "CreativeWork", "name": licence, "identifier": licence},
        {"@id": creator["orcid"], "@type": "Person", "name": creator["name"]},
        {"@id": tool, "@type": "SoftwareApplication", "name": "healpix-connector", "url": URL,
         "softwareVersion": software_version},
        {"@id": run, "@type": "CreateAction", "name": f"Build {title}",
         "description": "Records read from the repository, counted per taxon, year and cell. "
                        "The settings are in recipe.json.",
         "startTime": _utc(started), "endTime": _utc(ended), "instrument": ref(tool),
         "agent": ref(creator["orcid"]), "actionStatus": "http://schema.org/CompletedActionStatus",
         "object": [ref("recipe.json")] + [ref(u) for u in sources],
         "result": [ref("counts.csv.gz"), ref("map.zarr/"), ref("datasets.csv")]},
    ]
    for f, (label, media) in files.items():
        graph.append({"@id": f, "@type": "File", "name": label, "encodingFormat": media,
                      "contentSize": str((folder / f).stat().st_size), "sha256": _sha256(folder / f)})
    graph.append({"@id": "map.zarr/", "@type": "Dataset", "name": "Totals per cell, for maps",
                  "encodingFormat": "application/vnd.zarr"})
    for u, d in sources.items():
        entity = {"@id": u, "@type": "CreativeWork", "name": d.get("title") or d["dataset_id"],
                  "identifier": d["dataset_id"], "license": _LICENCES[licence_id(d["license"])]}
        if d.get("citation"):
            entity["creditText"] = d["citation"]
        graph.append(entity)
    _json(folder / "ro-crate-metadata.json",
          {"@context": ["https://w3id.org/ro/crate/1.1/context", _TERMS], "@graph": graph})
