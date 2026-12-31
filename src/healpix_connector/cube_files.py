"""Write a species cube as a folder that others can use, cite and check.

The folder holds the counts themselves and everything needed to understand them:

- ``cube.zarr``: the cube, as one Zarr v3 store with two groups. ``rows`` is the
  stored cube, one row per taxon, year, cell, stated uncertainty and type of record; :func:`read`
  gives the :class:`~healpix_connector.cube.Cube` back. ``counts/10`` is the same
  records as taxon x year x cell at a coarser level, to combine with other HEALPix
  data and to show on a map. The metadata follow the GRID4EARTH stores: CF-1.13
  with its HEALPix grid mapping, the DGGS Zarr convention on the level, and EOPF's
  ``stac_discovery`` (a STAC item) on the root.
- ``counts.parquet``: on request, the rows as GeoParquet, for QGIS or DuckDB.
- ``recipe.json``: what was asked, so the cube can be built again.
- ``datasets.csv``: the source datasets, with their licence and citation.
- ``item.json``: a STAC item, for a catalogue.
- ``ro-crate-metadata.json``: a Process Run Crate, saying what was run, with which
  version, by whom, when, on which data and with what result.
- ``README.md``: the same, for a person.
- ``checksums.txt``: the SHA-256 of every file, for ``sha256sum -c``.

Nothing is uploaded. A folder is never overwritten: a rebuilt cube is a new
version, because the repositories change and the counts with them.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from pathlib import Path

import numpy as np

from healpix_connector.conventions import _was_depth
from healpix_connector import __version__
from healpix_connector.cube import Cube
from healpix_connector.dggs_zarr import CF_CONVENTIONS, cell_dataset, cf_grid_mapping_attrs, raster_bands

URL = "https://github.com/annefou/healpix-connector"
PROCESS_RUN = "https://w3id.org/ro/wfrun/process/0.6"
_SHARD_BYTES = 256 * 2**20  # uncompressed: what is held in memory to write one file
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


def _chunks(v):
    """Shuffled Zstandard: a standard Zarr v3 codec, so that every reader has it."""
    from zarr.codecs import BloscCodec

    return BloscCodec(cname="zstd", clevel=9, shuffle="shuffle", typesize=v.dtype.itemsize)


@_was_depth
def write_zarr(cube: Cube, path, *, level: int = 10, attrs: dict | None = None,
               root_attrs: dict | None = None):
    """The cube as one Zarr v3 store, and the DGGS dataset written in ``counts/<level>``.

    ``rows`` holds one array per column, sorted by cell. Taxa are numbered, because
    repositories use both numbers and text as identifiers. The ids and names are
    attributes of ``taxon``, and CF's taxon name and identifier are coordinates. ``counts/<level>`` holds ``records``,
    ``records_certain`` and ``records_possible`` per taxon, year and cell, one chunk
    per taxon, their totals per cell, and ``records_all_years`` per taxon and cell. Zero, or no value in the totals, means that nothing
    was recorded.
    ``attrs`` go on the root and the level, ``root_attrs`` on the root only.
    """
    import warnings

    import xarray as xr
    import zarr
    from zarr.codecs import ZstdCodec  # for the mostly empty arrays: twice as fast there, and smaller

    ids = sorted(cube.taxa)
    number = {k: i for i, k in enumerate(ids)}
    names = {"long_name": "taxon, numbered", "taxon_ids": [k.item() if hasattr(k, "item") else k for k in ids],
             "taxon_names": [cube.taxa[k] for k in ids]}
    # CF section 6.1.2; an LSID only where the taxonomy issues one
    taxa = {"taxon_name": ("taxon", np.array([cube.taxa[k] or "" for k in ids], dtype=object),
                           {"standard_name": "biological_taxon_name"})}
    if cube.provenance["cube"]["taxonomy"] == "WoRMS":
        taxa["taxon_lsid"] = ("taxon", np.array([f"urn:lsid:marinespecies.org:taxname:{k}" for k in ids], dtype=object),
                              {"standard_name": "biological_taxon_lsid"})

    order = np.argsort(cube.table["cell"].to_numpy(), kind="stable")
    t = cube.table.iloc[order]
    columns = {
        "taxon": (t["taxon_id"].map(number).to_numpy(dtype=np.int32), names),
        "year": (t["year"].to_numpy(dtype=np.int32), {"long_name": "year of the event"}),
        "cell_ids": (t["cell"].to_numpy(dtype=np.uint64), {"standard_name": "healpix_index", "units": "1"}),
        "uncertainty_m": (t["uncertainty_m"].to_numpy(dtype=np.float64),
                          {"long_name": "stated uncertainty of the position; NaN if none is stated", "units": "m"}),
        "n": (t["n"].to_numpy(dtype=np.int32), {"long_name": "number of records", "units": "1"}),
    }
    if "record_type" in t:
        kinds = list(cube.record_types())
        columns["record_type"] = (
            t["record_type"].map({k: i for i, k in enumerate(kinds)}).to_numpy(dtype=np.int16),
            # CF section 3.5: numbers with a meaning each
            {"long_name": "type of the records (Darwin Core basisOfRecord)",
             "flag_values": np.arange(len(kinds), dtype=np.int16), "flag_meanings": " ".join(kinds)})
    rows = xr.Dataset({k: (("rows",), v, {**a, "grid_mapping": "crs"} if k in ("n", "uncertainty_m") else a)
                       for k, (v, a) in columns.items()})
    # no ``dggs`` declaration here: that convention is for one value per cell
    rows["crs"] = ((), np.int8(0), cf_grid_mapping_attrs(cube.level))

    d = cube.at_level(level)
    total = d.groupby("cell")[["n", "n_certain", "n_possible"]].sum()
    seen = d[d["n"] > 0].groupby("cell")["taxon_id"].nunique().reindex(total.index, fill_value=0)
    text = {"records": ("n", "records published in the cell"),
            "records_certain": ("n_certain", "records whose whole uncertainty circle is in the cell"),
            "records_possible": ("n_possible", "records that may belong in the cell")}
    blank = lambda v: np.where(v > 0, v, np.nan).astype(np.float32)  # empty on a map, not a coloured 0
    totals = {f"{k}_total": (blank(total[col].to_numpy()),
                             {"long_name": f"{label}, all taxa and years", "units": "1"})
              for k, (col, label) in text.items()}
    totals["taxa_total"] = (blank(seen.to_numpy()),
                            {"long_name": "taxa with at least one record published in the cell", "units": "1"})
    ds = cell_dataset(total.index.to_numpy(dtype=np.uint64), level, totals,
                      {"comment": "Counts of records, not abundance. Zero, or no value in the totals, "
                                  "means nothing was recorded.",
                       **(attrs or {})})
    first, last = int(cube.table["year"].min()), int(cube.table["year"].max())
    del ds.attrs["Conventions"]  # on the root only, as in healpix-convert, so that it cannot go stale
    # CF time: each year from its first day to the first day of the next, which is excluded.
    # In seconds, because nanoseconds only reach back to 1677 and there are older records.
    starts = (np.arange(first, last + 2) - 1970).astype("datetime64[Y]").astype("datetime64[s]")
    ds = ds.assign_coords(
        taxon=("taxon", np.arange(len(ids), dtype=np.int32), names), **taxa,
        time=("time", starts[:-1], {"standard_name": "time", "bounds": "time_bnds",
                                      "long_name": "year (the date shown is its first day)"}),
        year=("time", np.arange(first, last + 1, dtype=np.int32), {"long_name": "year of the event"}))
    ds["time_bnds"] = (("time", "bnds"), np.stack([starts[:-1], starts[1:]], axis=1))

    each = np.zeros((len(ids), len(total)), dtype=np.float32)
    np.add.at(each, (d["taxon_id"].map(number).to_numpy(),
                     np.searchsorted(ds["cell_ids"].values, d["cell"].to_numpy(dtype=np.uint64))), d["n"].to_numpy())
    ds["records_all_years"] = (("taxon", "cells"), blank(each),
                               {"long_name": "records published in the cell, all years", "units": "1",
                                "grid_mapping": "crs"})

    # One chunk per taxon, so that a species is read alone, and many chunks per file
    # (Zarr v3 sharding), so that thousands of species are not thousands of files.
    shape = (len(ids), last - first + 1, len(total))
    per_file = min(len(ids), max(1, _SHARD_BYTES // (4 * shape[1] * shape[2])))
    group = f"counts/{level}"
    head = {"Conventions": CF_CONVENTIONS, **(root_attrs or {}), **(attrs or {}), "cube": {"level": cube.level, "left_out": cube.left_out},
            "provenance": cube.provenance}
    xr.Dataset(attrs=head).to_zarr(path, mode="w-", zarr_format=3, consolidated=False)
    for name, part in (("rows", rows), (group, ds)):
        encoding = {k: {"compressors": [_chunks(v)],
                        **({"chunks": (1, v.shape[1]), "shards": v.shape} if k == "records_all_years"
                           else {"chunks": v.shape})}
                    for k, v in part.variables.items() if v.ndim and v.dtype != object}
        if "time" in part:
            for k in ("time", "time_bnds"):
                encoding[k].update(units="days since 1970-01-01", calendar="proleptic_gregorian", dtype="int64")
        part.to_zarr(path, group=name, mode="a", zarr_format=3, consolidated=False, encoding=encoding)

    root = zarr.open_group(path, mode="a", zarr_format=3, use_consolidated=False)
    at = (d["taxon_id"].map(number).to_numpy(), d["year"].to_numpy() - first,
          np.searchsorted(ds["cell_ids"].values, d["cell"].to_numpy(dtype=np.uint64)))
    for k, (col, label) in text.items():
        a = root[group].create_array(
            k, shape=shape, chunks=(1, *shape[1:]), shards=(per_file, *shape[1:]), dtype=np.int32, fill_value=0,
            compressors=[ZstdCodec(level=3)], dimension_names=("taxon", "time", "cells"),
            attributes={"long_name": f"{label}, in the whole year", "units": "1", "grid_mapping": "crs",
                        "coordinates": " ".join(["cell_ids", "year", *taxa])})
        values = d[col].to_numpy(dtype=np.int32)
        for i in range(0, shape[0], per_file):  # one file at a time: the whole array may not fit in memory
            mine = (at[0] >= i) & (at[0] < i + per_file)
            if values[mine].any():
                block = np.zeros((min(per_file, shape[0] - i), *shape[1:]), dtype=np.int32)
                block[at[0][mine] - i, at[1][mine], at[2][mine]] = values[mine]
                a[i:i + per_file] = block
    with warnings.catch_warnings():  # GRID4EARTH's stores use it too: without it, HTTP opens them empty
        warnings.filterwarnings("ignore", message="Consolidated metadata is currently not part")
        for part in (group, None):  # the level too, so that it opens on its own; the root last
            zarr.consolidate_metadata(root.store, path=part)
    return xr.open_zarr(path, group=group, consolidated=False,
                        decode_times=xr.coders.CFDatetimeCoder(time_unit="s"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path, content) -> None:
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _source_url(d: dict) -> str:
    if d.get("doi"):
        return "https://doi.org/" + re.sub(r"^(https?://(dx\.)?doi\.org/|doi:)", "", d["doi"])
    return d.get("url") or f"urn:uuid:{d['dataset_id']}"


@_was_depth
def write(cube: Cube, folder, *, name: str, version: str, title: str, description: str,
          recipe: dict, datasets: list[dict], creator: dict, started: str, ended: str,
          publisher: dict | None = None, bbox=None, map_level: int = 10, geoparquet: bool = False, base_url: str | None = None,
          software_version: str = __version__) -> Path:
    """Write ``cube`` to a new ``folder`` and return its path.

    ``datasets`` is one dict per source dataset, with ``dataset_id``, ``title``,
    ``license`` (as the source states it), ``citation``, ``url`` or ``doi``, and
    ``records``. The cube's licence is worked out from them with
    :func:`combined_licence`. ``creator`` has a ``name`` and an ``orcid`` URL.
    ``publisher`` is the organisation that publishes the cube and that the creator
    works for, with a ``name`` and a ``url`` (its ROR identifier, best).
    ``started`` and ``ended`` are ISO 8601 times with a time zone.

    ``geoparquet`` adds ``counts.parquet``, which needs pyarrow.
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
    item = _stac_item(cube, title, description, name, version, licence, datasets, creator, ended,
                      years, bbox, publisher, software_version)
    ds = write_zarr(cube, folder / "cube.zarr", level=map_level,
                    attrs={"title": title, "license": licence, "version": version},
                    root_attrs={"stac_discovery": {**item, "assets": {}}})
    if geoparquet:
        write_geoparquet(cube, folder / "counts.parquet")
    _readme(folder, cube, title, description, name, version, licence, datasets, creator, ended,
            years, map_level, software_version)
    _json(folder / "item.json", {**item, "assets": _assets(folder, ds, base_url)})
    _crate(folder, title, description, name, version, licence, datasets, creator, started, ended,
           publisher, software_version)
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    (folder / "checksums.txt").write_text(
        "".join(f"{_sha256(p)}  {p.relative_to(folder).as_posix()}\n" for p in files), encoding="utf-8")
    return folder


def write_geoparquet(cube: Cube, path) -> None:
    """The stored cube as one GeoParquet 1.1 file, sorted by cell.

    ``geometry`` is the centre of the cell, in longitude and latitude (WGS84). The
    ``cell`` column stays the reference: the point is only there for other tools.
    Nearby cells have nearby numbers, so a reader can skip the parts it does not need.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    lon, lat = cube._positions()
    order = np.argsort(cube.table["cell"].to_numpy(), kind="stable")
    t, lon, lat = cube.table.iloc[order], lon[order], lat[order]
    # well-known binary for a point: byte order, geometry type 1, x, y
    wkb = np.empty(len(t), dtype=[("order", "u1"), ("type", "<u4"), ("x", "<f8"), ("y", "<f8")])
    wkb["order"], wkb["type"], wkb["x"], wkb["y"] = 1, 1, lon, lat
    table = pa.table({
        "taxon_id": pa.array(t["taxon_id"].to_numpy()),
        "taxon_name": pa.array([cube.taxa.get(k) for k in t["taxon_id"]], pa.string()),
        "year": pa.array(t["year"].to_numpy(), pa.int32()),
        # every HEALPix number fits a signed integer, which more tools read exactly
        "cell": pa.array(t["cell"].to_numpy().astype(np.int64)),
        "uncertainty_m": pa.array(t["uncertainty_m"].to_numpy(dtype=float), from_pandas=True),
        **({"record_type": pa.array(t["record_type"].tolist(), pa.string())} if "record_type" in t else {}),
        "n": pa.array(t["n"].to_numpy(), pa.int32()),
        "geometry": pa.array([w.tobytes() for w in wkb], pa.binary()),
    })
    geo = {"version": "1.1.0", "primary_column": "geometry", "columns": {"geometry": {
        # without a "crs", the specification says longitude and latitude on WGS84
        "encoding": "WKB", "geometry_types": ["Point"],
        "bbox": [float(v) for v in (lon.min(), lat.min(), lon.max(), lat.max())]}}}
    healpix = {"level": cube.level, "indexing_scheme": "nested", "ellipsoid": "WGS84", "column": "cell"}
    table = table.replace_schema_metadata({"geo": json.dumps(geo), "healpix": json.dumps(healpix)})
    pq.write_table(table, path, compression="zstd", row_group_size=100_000)


def read(path) -> Cube:
    """The :class:`~healpix_connector.cube.Cube` in a folder made by :func:`write`.

    ``path`` is the folder, or the ``cube.zarr`` in it, on disk or at a web address.
    """
    import pandas as pd
    import zarr

    path = str(path).rstrip("/")
    root = zarr.open_group(path if path.endswith(".zarr") else f"{path}/cube.zarr", mode="r")
    rows, about = root["rows"], root.attrs["cube"]
    names = rows["taxon"].attrs
    ids = names["taxon_ids"]
    t = pd.DataFrame({"taxon_id": pd.Series(ids)[rows["taxon"][:]].to_numpy(), "year": rows["year"][:],
                      "cell": rows["cell_ids"][:], "uncertainty_m": rows["uncertainty_m"][:], "n": rows["n"][:]})
    order = ["taxon_id", "year", "cell", "uncertainty_m"]
    if "record_type" in rows:  # not in cubes written before 0.6
        kinds = np.array(rows["record_type"].attrs["flag_meanings"].split(), dtype=object)
        t.insert(4, "record_type", kinds[rows["record_type"][:]])
        order.append("record_type")
    t = t.sort_values(order, ignore_index=True)
    return Cube(about["level"] if "level" in about else about["depth"], t, dict(zip(ids, names["taxon_names"])), about["left_out"],
                root.attrs["provenance"])


def _readme(folder, cube, title, description, name, version, licence, datasets, creator, ended,
            years, map_level, software_version):
    parquet = ("| `counts.parquet` | The rows as GeoParquet, with a point per cell: opens in QGIS or DuckDB |\n"
               if (folder / "counts.parquet").exists() else "")
    # xarray reads times in nanoseconds unless told otherwise, which start in 1677
    old = (',\n             decode_times=xr.coders.CFDatetimeCoder(time_unit="s"))  # for years before 1678'
           if years[0] < 1678 else ")")
    kinds = ("\n- **Types of record:** " + ", ".join(f"{k} {n:,}" for k, n in cube.record_types().items())
             if "record_type" in cube.table else "")
    kind_row = ("| `record_type` | Type of the records, as a number. Its attribute `flag_meanings` lists the names in order |\n"
                if kinds else "")
    without = ('cube.select(without="MachineObservation")                      # leave out what instruments recorded\n'
               if "MachineObservation" in kinds else "")
    left = ", ".join(f"{v:,} ({k})" for k, v in cube.left_out.items()) or "none"
    (folder / "README.md").write_text(f"""# {title}

{description}

- **Version:** {name}, {version}, finished {ended}
- **Content:** {cube.n_records:,} records of {len(cube.taxa)} taxa, {years[0]} to {years[1]}, in {len(cube.table):,} rows{kinds}
- **Records left out:** {left}
- **Licence:** [{licence}]({_LICENCES[licence]}), the most restrictive of the {len(datasets)} source datasets
- **Made by:** [{creator['name']}]({creator['orcid']}) with [healpix-connector]({URL}) {software_version}

**Counts are not abundance.** They say how many records exist, which depends on where
people looked. No row means nothing was recorded, not that the taxon is absent.

## Files

| File | Content |
| --- | --- |
| `cube.zarr` | The cube, as Zarr v3 |
{parquet}| `datasets.csv` | The source datasets. Credit them when you use the cube |
| `recipe.json` | What was asked, and when the records were read |
| `item.json` | STAC item |
| `ro-crate-metadata.json` | How the cube was made (RO-Crate, Process Run Crate) |
| `checksums.txt` | SHA-256 of every file: `sha256sum -c checksums.txt` |

## Inside `cube.zarr`

The metadata follow CF-1.13, the DGGS Zarr convention and EOPF (`stac_discovery`).

`counts/{map_level}` holds the records per taxon, year and HEALPix cell at level {map_level}, to
combine with other HEALPix data. A step of `time` is a whole year: its date, 1 January,
is only the first day of that year, not the day of a record. `records` is the count as published, `records_certain` the lowest
count and `records_possible` the highest, given the stated uncertainties.
`records_all_years` adds up the years of each taxon, for maps. The variables
ending in `_total` add up all taxa and years, for maps.

`rows` holds the full cube, one value per row in each array:

| Array | Meaning |
| --- | --- |
| `taxon` | Taxon number. Its attributes `taxon_ids` and `taxon_names` give the {cube.provenance['cube']['taxonomy']} ids and names |
| `year` | Year of the event, not of publication |
| `cell_ids` | HEALPix cell at level {cube.level}, NESTED, WGS84 |
| `uncertainty_m` | Stated uncertainty of the position in metres; NaN if none is stated |
{kind_row}| `n` | Number of records |

## Use it

```python
import xarray as xr

xr.open_zarr("cube.zarr", group="counts/{map_level}"{old}          # taxon, time and cell

from healpix_connector import cube_files
from healpix_connector.reporting import ReportingGrid

cube = cube_files.read(".")
{without}cube.at_level(10)                                              # coarser HEALPix cells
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


def _assets(folder, ds, base_url):
    a = lambda *args: _asset(folder, *args, base_url)
    zarr = a("cube.zarr", "application/vnd.zarr; version=3", "Counts per taxon, year and cell", ["data"])
    level = a(f"cube.zarr/counts/{ds.attrs['dggs']['refinement_level']}", "application/vnd.zarr; version=3",
              "The same counts on coarser cells, with totals for maps", ["data", "visual"])
    level["raster:bands"] = raster_bands(ds[sorted(ds.data_vars)])  # not in the order files are listed
    extra = {}
    if (folder / "counts.parquet").exists():
        extra["geoparquet"] = a("counts.parquet", "application/vnd.apache.parquet",
                                "Counts per taxon, year and cell, as GeoParquet", ["data"])
    return {
        "cube": zarr, "map": level, **extra,
        "datasets": a("datasets.csv", "text/csv", "Source datasets and licences", ["metadata"]),
        "recipe": a("recipe.json", "application/json", "Recipe and provenance", ["metadata"]),
        "readme": a("README.md", "text/markdown", "Description", ["metadata"]),
        "crate": {k: v for k, v in a("ro-crate-metadata.json", "application/ld+json", "How it was made",
                                     ["metadata"]).items() if not k.startswith("file:")},
    }


def _stac_item(cube, title, description, name, version, licence, datasets, creator, ended,
               years, bbox, publisher, software_version):
    w, s, e, n = bbox
    return {
        "type": "Feature", "stac_version": "1.1.0",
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
                          *([{**publisher, "roles": ["processor"]}] if publisher else []),
                          {"name": cube.provenance["cube"]["repository"], "roles": ["producer"],
                           "description": "The source datasets are listed in datasets.csv"}],
            "processing:datetime": _utc(ended),
            "processing:software": {"healpix-connector": software_version},
            "processing:lineage": f"{cube.n_records} records of {len(datasets)} datasets counted per "
                                  f"taxon, year and HEALPix cell at level {cube.level} (NESTED, WGS84).",
        },
        "links": [{"rel": "license", "href": _LICENCES[licence], "type": "text/html"}]
                 + [{"rel": "derived_from", "href": _source_url(d), "title": d.get("title")} for d in datasets],
    }


def _utc(when: str) -> str:
    from datetime import datetime, timezone

    t = datetime.fromisoformat(when)
    if t.tzinfo is None:
        raise ValueError(f"a time needs its time zone, got {when}")
    return t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _crate(folder, title, description, name, version, licence, datasets, creator, started, ended,
           publisher, software_version):
    ref = lambda i: {"@id": i}
    files = {"datasets.csv": ("Source datasets and their licences", "text/csv"),
             "recipe.json": ("Recipe and provenance", "application/json"),
             "item.json": ("STAC item", "application/geo+json"),
             "README.md": ("Description", "text/markdown")}
    if (folder / "counts.parquet").exists():
        files["counts.parquet"] = ("Counts per taxon, year and cell, as GeoParquet", "application/vnd.apache.parquet")
    data = [ref("cube.zarr/")] + [ref(f) for f in files if f == "counts.parquet"]
    # the same cube gives the same run id
    run = f"urn:uuid:{uuid.uuid5(uuid.NAMESPACE_URL, f'{name}/{version}/{ended}/' + _sha256(folder / 'recipe.json'))}"
    tool = f"{URL}#{software_version}"
    sources = {_source_url(d): d for d in datasets}
    graph = [
        {"@id": "ro-crate-metadata.json", "@type": "CreativeWork", "about": ref("./"),
         "conformsTo": ref("https://w3id.org/ro/crate/1.1")},
        {"@id": "./", "@type": "Dataset", "name": title, "description": description, "version": version,
         "identifier": f"{name}-{version}", "datePublished": _utc(ended), "license": ref(_LICENCES[licence]),
         "author": ref(creator["orcid"]), "conformsTo": [ref(PROCESS_RUN)],
         "hasPart": [ref("cube.zarr/")] + [ref(f) for f in files] + [ref("checksums.txt")], "mentions": [ref(run)],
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
         "result": [*data, ref("datasets.csv")]},
    ]
    if publisher:
        graph.append({"@id": publisher["url"], "@type": "Organization", **publisher})
        graph[1]["publisher"] = graph[4]["affiliation"] = ref(publisher["url"])
    for f, (label, media) in files.items():
        graph.append({"@id": f, "@type": "File", "name": label, "encodingFormat": media,
                      "contentSize": str((folder / f).stat().st_size), "sha256": _sha256(folder / f)})
    graph.append({"@id": "cube.zarr/", "@type": "Dataset", "name": "Counts per taxon, year and cell, as Zarr v3",
                  "encodingFormat": "application/vnd.zarr; version=3"})
    # written last, because it lists this file too: so without its own size and checksum
    graph.append({"@id": "checksums.txt", "@type": "File", "name": "SHA-256 of every file",
                  "encodingFormat": "text/plain"})
    for u, d in sources.items():
        entity = {"@id": u, "@type": "CreativeWork", "name": d.get("title") or d["dataset_id"],
                  "identifier": d["dataset_id"], "license": _LICENCES[licence_id(d["license"])]}
        if d.get("citation"):
            entity["creditText"] = d["citation"]
        graph.append(entity)
    _json(folder / "ro-crate-metadata.json",
          {"@context": ["https://w3id.org/ro/crate/1.1/context", _TERMS], "@graph": graph})
