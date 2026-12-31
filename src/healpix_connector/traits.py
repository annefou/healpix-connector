"""TRY plant trait exports on the HEALPix grid.

TRY (https://www.try-db.org, Max Planck Institute for Biogeochemistry, Jena) has
no API. Access is: register, choose trait ids, submit a request through the
portal, receive a request id, and download a file once it is approved. So this is
a **reader**, not a connector: whoever holds the request reads their own export
and nothing is mirrored here, the same arrangement the restricted ICES products
would use. The data is CC-BY-4.0, and every trait record carries its own
``Reference`` that the licence obliges you to cite; ``read`` keeps it.

An export is a long table, and it is mostly *not* traits. Measured on `rtry`'s
two bundled requests: 150 trait rows in 1,782 (request 15160) and 107 in 4,627
(request 15161). The rest is ancillary data, which is where the coordinates live.
A trait measurement and its latitude, longitude, altitude and biome are separate
rows sharing an ``ObservationID``, so the reader's real work is to gather each
observation back together. Somewhat over half of the trait rows can then be
placed on a cell (87 of 150 and 62 of 107); the rest have no usable coordinate and
are returned with ``cell`` set to None rather than dropped, because a trait value
without a location is still a trait value.

``ErrorRisk`` is passed through and never filtered. It is TRY's own outlier
indicator, the distance to the trait mean in standard deviations, and it is not a
rare flag: 13 of 150 and 15 of 107 trait values in those two requests exceed three
standard deviations, which is 9 and 14 per cent. Filtering silently would discard
real measurements; not surfacing it at all would let them pass unnoticed. The
caller decides, as with OBIS's flags.
"""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from healpix_geo import nested as _nested

from .conventions import ELLIPSOID, _was_depth

#: Ancillary ``DataName`` values worth lifting onto the trait record. TRY ships
#: many more; these are the ones that place and contextualise a measurement.
ANCILLARY = {
    "Latitude": "lat",
    "Longitude": "lon",
    "Altitude": "altitude_m",
    "Vegetation type / Biome": "biome",
    "Location / Site Name": "site_name",
    "Mean annual temperature (MAT)": "mat_degC",
    "Mean sum of annual precipitation (PPT / MAP / TAP)": "map_mm",
    "Reference / source": "ancillary_reference",
}

#: Columns a TRY export is required to have for this reader to work. The export
#: has 28; these are the ones read.
REQUIRED = (
    "ObservationID", "ObsDataID", "TraitID", "TraitName", "DataName",
    "AccSpeciesID", "AccSpeciesName", "SpeciesName",
    "StdValue", "UnitName", "OrigValueStr", "OrigUnitStr",
    "ValueKindName", "UncertaintyName", "Replicates", "ErrorRisk",
    "Reference", "DatasetID", "Dataset",
)


@_was_depth
@dataclass(frozen=True)
class TraitTable:
    """Trait measurements from one TRY request, each with its ancillary context.

    ``records`` is one dict per trait measurement. ``unplaced`` counts those with
    no usable coordinate pair; they are present in ``records`` with ``cell`` None.
    """

    request_id: str | None
    level: int | None
    records: list[dict] = field(repr=False)
    traits: dict = field(default_factory=dict)
    n_ancillary_rows: int = 0

    @property
    def unplaced(self) -> int:
        """Number of measurements without a cell."""
        return sum(1 for r in self.records if r.get("cell") is None)

    def cells(self) -> np.ndarray:
        """The distinct cells the placed measurements fall in, sorted."""
        got = [r["cell"] for r in self.records if r.get("cell") is not None]
        if not got:
            return np.empty(0, dtype=np.uint64)
        return np.unique(np.array(got, dtype=np.uint64))


def _number(v):
    """A float, or None. TRY writes an empty string for a missing value."""
    if v is None:
        return None
    s = str(v).strip()
    if not s or s.upper() in ("NA", "NAN", "NULL"):
        return None
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def _text(v):
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _rows(path):
    """Yield an export's rows as dicts.

    Tab separated with **quoting disabled**. TRY values carry unbalanced quote
    characters -- a reference with an inch mark, a species name with a prime --
    and a csv reader that honours them swallows the following rows into one
    field. `rtry` reads with `quote=""` for the same reason. Encoding is
    latin-1 with a utf-8 attempt first, because exports are not consistent.
    """
    raw = Path(path).read_bytes() if not hasattr(path, "read") else path.read()
    if isinstance(raw, str):
        text = raw
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    reader = csv.DictReader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
    missing = [c for c in ("ObservationID", "TraitID", "DataName") if c not in (reader.fieldnames or [])]
    if missing:
        raise ValueError(
            f"not a TRY export: columns {missing} are absent. Expected a "
            f"tab-separated export from the TRY portal, got columns "
            f"{(reader.fieldnames or [])[:6]}"
        )
    yield from reader


@_was_depth
def read(path, *, level: int | None = None, request_id: str | None = None) -> TraitTable:
    """Read a TRY export, gathering each observation's ancillary rows onto it.

    ``level`` places every measurement that has a coordinate pair, on the WGS84
    ellipsoid in NESTED order. Without it no cell is computed and ``cell`` is
    None throughout.
    """
    trait_rows: list[dict] = []
    ancillary: dict[str, dict] = {}
    n_anc = 0

    for row in _rows(path):
        obs = _text(row.get("ObservationID"))
        if _text(row.get("TraitID")):
            trait_rows.append(row)
            continue
        n_anc += 1
        name = _text(row.get("DataName"))
        field_name = ANCILLARY.get(name)
        if field_name is None or obs is None:
            continue
        std = _number(row.get("StdValue"))
        if field_name in ("lat", "lon"):
            # Coordinates come from StdValue and nothing else. Measured on
            # request 15160: of 98 Latitude rows, 84 carry a StdValue and 14 do
            # not, and every one of those 14 holds OrigValueStr "0" with no
            # unit. A latitude of zero with no standardised value is a missing
            # value written as a number, so falling back would place 14 trait
            # measurements at null island rather than leave them unplaced.
            # OrigValueStr is not a fallback in any case: it holds the original
            # text, which for these rows is a range in degrees and minutes,
            # "38\u00b041' - 39\u00b07' N", and StdValue is TRY's standardised
            # midpoint of it.
            value = std
        else:
            value = std if std is not None else _text(row.get("OrigValueStr"))
        if value is None:
            continue
        ancillary.setdefault(obs, {})[field_name] = value

    records = []
    for row in trait_rows:
        obs = _text(row.get("ObservationID"))
        anc = ancillary.get(obs, {})
        rec = {
            "observation_id": obs,
            "obs_data_id": _text(row.get("ObsDataID")),
            "trait_id": _text(row.get("TraitID")),
            "trait_name": _text(row.get("TraitName")),
            "species_id": _text(row.get("AccSpeciesID")),
            "species": _text(row.get("AccSpeciesName")),
            "species_as_given": _text(row.get("SpeciesName")),
            "value": _number(row.get("StdValue")),
            "unit": _text(row.get("UnitName")),
            "value_as_given": _text(row.get("OrigValueStr")),
            "unit_as_given": _text(row.get("OrigUnitStr")),
            "value_kind": _text(row.get("ValueKindName")),
            "uncertainty_kind": _text(row.get("UncertaintyName")),
            "replicates": _number(row.get("Replicates")),
            "error_risk": _number(row.get("ErrorRisk")),
            "reference": _text(row.get("Reference")),
            "dataset_id": _text(row.get("DatasetID")),
            "dataset": _text(row.get("Dataset")),
            "request_id": request_id,
            # Always present, so a caller never has to guess whether the key
            # exists. A record with no coordinate carries None, not a missing
            # key: the difference decides whether `r["lat"]` raises or reads as
            # absent, and every connector in this package returns one shape.
            "lat": None,
            "lon": None,
            "cell": None,
        }
        for k, v in anc.items():
            rec[k] = v
        records.append(rec)

    if level is not None:
        _place(records, level)

    traits = {}
    for r in records:
        tid = r["trait_id"]
        if tid not in traits:
            traits[tid] = {"name": r["trait_name"], "unit": r["unit"], "n": 0}
        traits[tid]["n"] += 1

    return TraitTable(
        request_id=request_id,
        level=level,
        records=records,
        traits=traits,
        n_ancillary_rows=n_anc,
    )


def _place(records: list[dict], level: int) -> None:
    """Set ``cell`` on every record that has a usable coordinate pair."""
    idx, lons, lats = [], [], []
    for i, r in enumerate(records):
        lon, lat = r.get("lon"), r.get("lat")
        if not isinstance(lon, (int, float)) or not isinstance(lat, (int, float)):
            continue
        if not (-180.0 <= lon <= 360.0 and -90.0 <= lat <= 90.0):
            continue
        idx.append(i)
        lons.append(lon - 360.0 if lon > 180.0 else lon)
        lats.append(lat)
    if not idx:
        return
    cells = _nested.lonlat_to_healpix(
        np.asarray(lons, dtype="float64"),
        np.asarray(lats, dtype="float64"),
        np.uint8(level),
        ellipsoid=ELLIPSOID,
    )
    for i, c in zip(idx, np.asarray(cells, dtype=np.uint64)):
        records[i]["cell"] = int(c)


def by_cell(table: TraitTable, trait_id: str | None = None) -> dict:
    """Per-cell mean, count and outlier count for one trait.

    The mean is unweighted: every measurement in a cell counts once, which is
    what an equal-area cell makes meaningful. ``n_outliers`` counts measurements
    whose ``ErrorRisk`` exceeds three standard deviations; they are *included*
    in the mean, and reported so the caller can decide.
    """
    out: dict[int, dict] = {}
    for r in table.records:
        if r.get("cell") is None or r.get("value") is None:
            continue
        if trait_id is not None and r["trait_id"] != str(trait_id):
            continue
        c = out.setdefault(int(r["cell"]), {"values": [], "n_outliers": 0, "species": set()})
        c["values"].append(r["value"])
        er = r.get("error_risk")
        if er is not None and er > 3.0:
            c["n_outliers"] += 1
        if r.get("species"):
            c["species"].add(r["species"])
    return {
        cell: {
            "mean": float(np.mean(v["values"])),
            "n": len(v["values"]),
            "n_outliers": v["n_outliers"],
            "n_species": len(v["species"]),
        }
        for cell, v in sorted(out.items())
    }
