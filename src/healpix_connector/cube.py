"""Species occurrence cubes: how many records per taxon, year and cell.

A cube is stored once, at level 29 by default, where a cell is about 1.2 cm wide.
Every other grid is computed from it on request: coarser HEALPix cells with
:meth:`Cube.at_level`, the EEA reference grid or any other square grid with
:meth:`Cube.on_grid`. A stored position is then within about 1 cm of the published
one, so the conversion adds no visible error. Storing coarser cells makes the
cube smaller and the conversion worse: at 6.4 km cells, a quarter of the counts
land in the wrong 10 km EEA square.

**A count is not abundance.** It says how many records a repository holds, which
depends on where people looked. ``n_group``, the records of every taxon in the
cube for the same cell and year, is a first measure of that effort. A missing row
means nothing was recorded, not that the taxon is absent.

**Uncertain positions become a range, not a guess.** The stated uncertainty of each
record is stored with it, so each grid gets its own range:

- ``n``: records whose published position is in the cell.
- ``n_certain``: records that state an uncertainty and whose whole circle is in the cell.
- ``n_possible``: records whose circle touches the cell, plus the records that state
  no uncertainty and are published in it.
- ``n_unknown``: how many of ``n`` state no uncertainty. The range says nothing
  about them; it is not widened by an assumed value.

``n_certain <= n <= n_possible`` always holds. ``n`` adds up to the records kept;
``n_possible`` does not, because one record may be possible in several cells.

**Each row keeps the type of its records**: seen by a person, detected by a machine, a
specimen. One underwater microphone can give more records than every observer around
it, so :meth:`Cube.select` leaves types out before counting.

A record is placed in the year of its ``eventDate``, or in its ``year`` when it has
no ``eventDate``. A date such as ``10/06/2016``
does not say which number is the month, but its year is clear, so it counts;
``provenance["cube"]["year_only_dates"]`` says how many did. One whose date spans two
years, is in the future or cannot be read, is left out and counted in ``Cube.left_out``, and so is
a record that states the taxon was absent.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from healpix_connector import __version__
from healpix_connector.cells import assign_cells, disc_cells, distance_to_cells_m
from healpix_connector.conventions import (
    ELLIPSOID,
    INVERSE_FLATTENING,
    MAX_LEVEL,
    SEMI_MAJOR_AXIS_M,
    cell_area_m2,
    _warn_depth,
    _was_depth,
)
from healpix_connector.reporting import ReportingGrid, _to_projected
from healpix_connector.sample import date_interval

#: Refuse a range that would list more cells than this: a 300 km uncertainty
#: covers about 7,000 cells at level 10 and 100,000 at level 12.
MAX_FOOTPRINT_CELLS = 5_000_000

_COUNTS = ["n", "n_certain", "n_possible", "n_unknown"]


#: Darwin Core's values of ``basisOfRecord``, and ``Observation``, which GBIF adds.
RECORD_TYPES = ("HumanObservation", "MachineObservation", "Observation", "Occurrence", "PreservedSpecimen",
                "FossilSpecimen", "LivingSpecimen", "MaterialSample", "MaterialEntity", "MaterialCitation")
_TYPE = {t.lower(): t for t in RECORD_TYPES}
NOT_STATED = "NotStated"


def record_type(basis_of_record) -> str:
    """``basisOfRecord`` written one way: GBIF and OBIS spell the same type differently.

    ``MATERIAL_SAMPLE`` and ``Material sample`` both give ``MaterialSample``. A value
    outside :data:`RECORD_TYPES` is kept, without its spaces; none gives ``NotStated``.
    """
    text = str(basis_of_record or "").strip()
    return _TYPE.get(re.sub(r"[\W_]+", "", text).lower()) or "_".join(text.split()) or NOT_STATED


_SLASHED = re.compile(r"(?:(\d{4})/(\d{1,2})/(\d{1,2})|(\d{1,2})/(\d{1,2})/(\d{4}))")


def _slashed_year(date) -> int | None:
    """The year of ``10/06/2016``, ``2016/06/10`` or a range of two such dates.

    Not Darwin Core, and the day and month can be ambiguous, but a cube needs only
    the year. None unless both small numbers can be a day and a month, and a range
    stays within one year.
    """
    parts = str(date).strip().split("/")
    if len(parts) not in (3, 6):
        return None
    years = set()
    for i in range(0, len(parts), 3):
        m = _SLASHED.fullmatch("/".join(parts[i:i + 3]))
        if not m:
            return None
        year, a, b = (m[1], m[2], m[3]) if m[1] else (m[6], m[4], m[5])
        low, high = sorted((int(a), int(b)))
        if not (1 <= low <= 12 and high <= 31):
            return None
        years.add(int(year))
    return years.pop() if len(years) == 1 else None


def _read_year(record) -> tuple[int | None, str | None]:
    """The record's year, or None and why it has none."""
    date = record.get("eventDate")
    if date is None or not str(date).strip():
        date = record.get("year")
    try:
        interval = date_interval(date)
    except ValueError:
        year = _slashed_year(date)
        return (year, None) if year else (None, "date not understood")
    if interval is None:
        return None, "no date"
    first = int(interval[0].astype("datetime64[Y]").astype(int)) + 1970
    last = int((interval[1] - np.timedelta64(1, "s")).astype("datetime64[Y]").astype(int)) + 1970
    return (first, None) if first == last else (None, "date spans several years")


def _year(record) -> tuple[int | None, str | None]:
    """As :func:`_read_year`, but a year that has not come yet is a mistake."""
    year, why = _read_year(record)
    if year is not None and year > datetime.now(timezone.utc).year:
        return None, "date in the future"
    return year, why


def _uncertainty(record) -> float:
    """The stated uncertainty in metres; NaN when none is stated."""
    value = record.get("coordinateUncertaintyInMeters")
    value = math.nan if value is None else float(value)
    return value if math.isfinite(value) and value > 0 else math.nan


@_was_depth
@dataclass(frozen=True)
class Cube:
    """Occurrence counts per taxon, year and cell. Build one with :func:`build`.

    ``table`` has one row per taxon, year, cell, stated uncertainty and type of record,
    with the columns ``taxon_id``, ``year``, ``cell``, ``uncertainty_m`` (NaN when none
    is stated), ``record_type`` (see :func:`record_type`; missing in cubes written
    before 0.6) and ``n``. ``taxa`` maps each ``taxon_id`` to its name. ``left_out``
    counts the records that are not in the cube, by reason.
    """

    level: int
    table: "object" = field(repr=False)  # a pandas DataFrame
    taxa: dict = field(repr=False)
    left_out: dict
    provenance: dict = field(repr=False)

    @property
    def n_records(self) -> int:
        """Number of records in the cube."""
        return int(self.table["n"].sum())

    def record_types(self) -> dict:
        """Number of records of each type, the most frequent first."""
        if "record_type" not in self.table:
            raise ValueError("this cube was made before types of record were kept: build it again to have them")
        n = self.table.groupby("record_type")["n"].sum().sort_values(ascending=False, kind="stable")
        return {str(k): int(v) for k, v in n.items()}

    def select(self, *, only=None, without=None) -> Cube:
        """The cube with some types of record, as a new :class:`Cube`.

        Give ``only`` or ``without``: one type or several, spelled as in
        :meth:`record_types` or as GBIF does. ``cube.select(without="MachineObservation")``
        leaves out what instruments recorded. The records left out are added to
        ``left_out``, and the choice to ``provenance["cube"]``.
        """
        if (only is None) == (without is None):
            raise ValueError("give either only or without")
        have = self.record_types()
        given = only if only is not None else without
        asked = {record_type(v) for v in ([given] if isinstance(given, str) else given)}
        if asked - set(have):
            raise ValueError(f"no records of type {sorted(asked - set(have))} here; there are {list(have)}")
        kept = asked if only is not None else set(have) - asked
        table = self.table[self.table["record_type"].isin(kept)].reset_index(drop=True)
        left_out = dict(self.left_out)
        for k, n in have.items():
            if k not in kept:
                left_out[f"type of record not selected: {k}"] = n
        present = set(table["taxon_id"])
        about = {**self.provenance.get("cube", {}), "record_types": {k: n for k, n in have.items() if k in kept},
                 "records_kept": int(table["n"].sum()), "left_out": left_out}
        return Cube(self.level, table, {k: v for k, v in self.taxa.items() if k in present}, left_out,
                    {**self.provenance, "cube": about})

    def _positions(self) -> tuple[np.ndarray, np.ndarray]:
        from healpix_geo import nested

        lon, lat = nested.healpix_to_lonlat(self.table["cell"].to_numpy(dtype=np.uint64),
                                            np.uint8(self.level), ellipsoid=ELLIPSOID)
        # the library gives 0 to 360; files and maps expect -180 to 180
        return (np.asarray(lon) + 180.0) % 360.0 - 180.0, np.asarray(lat)

    def _check_footprints(self, area_m2: float) -> None:
        r = self.table["uncertainty_m"].to_numpy(dtype=float)
        total = float(np.nansum(math.pi * r**2)) / area_m2
        if total > MAX_FOOTPRINT_CELLS:
            raise ValueError(
                f"the uncertainty circles cover about {total:,.0f} cells here, more than "
                f"{MAX_FOOTPRINT_CELLS:,}. Ask for larger cells, build the cube with "
                "max_uncertainty_m, or pass uncertainty=False.")

    def _counts(self, own: np.ndarray, footprints, name: str):
        """Counts per taxon, year and target cell.

        ``own`` is the target cell of each row; ``footprints`` is None, or for each
        row with a stated uncertainty ``(row, cells, inside)``: the cells its circle
        touches, and whether it touches only one.
        """
        import pandas as pd

        t = self.table
        n = t["n"].to_numpy()
        unknown = t["uncertainty_m"].isna().to_numpy()
        base = pd.DataFrame({"taxon_id": t["taxon_id"], "year": t["year"], name: own,
                             "n": n, "n_certain": 0, "n_possible": n * unknown,
                             "n_unknown": n * unknown})
        parts = [base]
        if footprints is not None and footprints:
            rows = np.concatenate([np.full(len(c), i) for i, c, _ in footprints])
            cells = np.concatenate([c for _, c, _ in footprints])
            inside = np.concatenate([np.full(len(c), ok) for _, c, ok in footprints])
            parts.append(pd.DataFrame({
                "taxon_id": t["taxon_id"].to_numpy()[rows], "year": t["year"].to_numpy()[rows],
                name: cells, "n": 0, "n_certain": n[rows] * inside, "n_possible": n[rows],
                "n_unknown": 0}))
        out = (pd.concat(parts, ignore_index=True)
               .groupby(["taxon_id", "year", name], sort=True)[_COUNTS].sum().reset_index())
        out.insert(1, "taxon_name", out["taxon_id"].map(self.taxa))
        out["n_group"] = out.groupby(["year", name])["n"].transform("sum")
        return out if footprints is not None else out.drop(columns=["n_certain", "n_possible"])

    @_was_depth
    def at_level(self, level: int, *, uncertainty: bool = True):
        """The counts on HEALPix cells at ``level``, as a DataFrame.

        ``n`` is the exact sum of the stored cells, since a parent is a bit shift
        away. ``uncertainty=False`` leaves out ``n_certain`` and ``n_possible``.
        With them, a row can have ``n`` = 0: nothing is published in that cell, but
        a record may belong there.
        """
        if not 0 <= level <= self.level:
            raise ValueError(f"level must be between 0 and the stored {self.level}, got {level}: "
                             "a stored cell does not say which of its children held the record")
        own = self.table["cell"].to_numpy(dtype=np.uint64) >> np.uint64(2 * (self.level - level))
        footprints = None
        if uncertainty:
            self._check_footprints(cell_area_m2(level))
            lon, lat = self._positions()
            r = self.table["uncertainty_m"].to_numpy(dtype=float)
            stored = self.table["cell"].to_numpy()
            footprints, drawn = [], {}
            for i in np.flatnonzero(np.isfinite(r)):
                key = (stored[i], r[i])  # several taxa often share one place and radius
                if key not in drawn:
                    cells = disc_cells(lon[i], lat[i], r[i], level)
                    drawn[key] = cells if own[i] in cells else np.append(cells, own[i])
                footprints.append((i, drawn[key], drawn[key].size == 1))
        return self._counts(own, footprints, "cell")

    def at_depth(self, level: int, **kwargs):
        """Old name of :meth:`at_level`."""
        _warn_depth("at_depth", "at_level")
        return self.at_level(level, **kwargs)

    def in_site(self, site, *, uncertainty: bool = True):
        """The counts inside one :class:`~healpix_connector.sites.Site`, as a DataFrame.

        One row per taxon and year with a record that is, or may be, in the site:

        - ``n``: records published at a position inside it (in a cell whose centre is).
        - ``n_certain``: those whose whole uncertainty circle is inside.
        - ``n_possible``: those whose circle touches the site, and those published
          inside without a stated uncertainty.
        - ``n_unknown``: the records of ``n`` that state no uncertainty.

        ``n_certain <= n <= n_possible``, up to the cells on the boundary, which get
        smaller with ``site.level``: choose cells well below the uncertainties that
        matter (at level 20 they are about 6 m wide). A small site inside large circles has a wide
        range, and that is the answer: the records cannot say.

        Records are counted only if they are in the cube. Read a wider area than the
        site, or ``n_possible`` misses what was published just outside it.
        """
        import pandas as pd

        if site.level > self.level:
            raise ValueError(f"the site is at level {site.level}, finer than the stored {self.level}")
        t = self.table
        own = t["cell"].to_numpy(dtype=np.uint64) >> np.uint64(2 * (self.level - site.level))
        inside = np.isin(own, site.centre)
        n = t["n"].to_numpy()
        r = t["uncertainty_m"].to_numpy(dtype=float)
        unknown = ~np.isfinite(r)
        certain, possible = np.zeros(len(t), dtype=bool), inside.copy()
        if uncertainty and len(t):
            area = cell_area_m2(site.level)
            lon, lat = self._positions()
            # a circle larger than the site cannot be inside it, so it is never drawn
            fits = inside & ~unknown & (np.pi * np.nan_to_num(r) ** 2 <= site.interior.size * area)
            stored, drawn = t["cell"].to_numpy(), {}
            for i in np.flatnonzero(fits):
                key = (stored[i], r[i])
                if key not in drawn:
                    drawn[key] = bool(np.isin(disc_cells(lon[i], lat[i], r[i], site.level), site.interior).all())
                certain[i] = drawn[key]
            # from outside, a circle touches the site if it reaches a cell of its edge
            edge = np.setdiff1d(site.cell_ids, site.interior)
            away = np.flatnonzero(~inside & ~unknown)
            if edge.size and away.size:
                gap = distance_to_cells_m(lon[away], lat[away], edge, site.level)
                possible[away] = gap <= r[away] + np.sqrt(area)  # a cell's corner is up to about one width away
        out = pd.DataFrame({"taxon_id": t["taxon_id"], "year": t["year"], "n": n * inside,
                            "n_certain": n * certain, "n_possible": n * possible, "n_unknown": n * (inside & unknown)})
        out = out[possible].groupby(["taxon_id", "year"], sort=True)[_COUNTS].sum().reset_index()
        out.insert(1, "taxon_name", out["taxon_id"].map(self.taxa))
        return out if uncertainty else out.drop(columns=["n_certain", "n_possible"])

    def on_grid(self, grid: ReportingGrid, *, uncertainty: bool = True):
        """The counts on the squares of ``grid``, such as ``ReportingGrid.eea(...)``.

        Returns a DataFrame with ``square``, the index in the grid, and ``code``,
        the EEA-style cell code. Records outside the grid are not counted; compare
        ``n.sum()`` with ``n_records`` to see how many.

        An uncertainty circle is drawn in the grid's projection, enlarged by the
        projection's largest scale factor at the record, so that ``n_certain`` is
        never too high because of the projection.
        """
        lon, lat = self._positions()
        x, y = _to_projected(grid.crs, lon, lat)
        own = grid.index_of_projected(x, y)
        footprints = None
        if uncertainty:
            res = grid.resolution_m
            self._check_footprints(res**2)
            r = self.table["uncertainty_m"].to_numpy(dtype=float)
            known = np.flatnonzero(np.isfinite(r))
            radius = r[known] * _scale(grid.crs, lon[known], lat[known], x[known], y[known])
            u, v = (x[known] - grid.east_min) / res, (y[known] - grid.north_min) / res
            footprints = []
            for i, a, b, q in zip(known, u, v, radius / res):
                col = np.arange(math.floor(a - q), math.floor(a + q) + 1)
                row = np.arange(math.floor(b - q), math.floor(b + q) + 1)
                C, R = np.meshgrid(col, row)
                dx = np.maximum(np.maximum(C - a, a - C - 1), 0)
                dy = np.maximum(np.maximum(R - b, b - R - 1), 0)
                hit = dx**2 + dy**2 <= q**2
                C, R = C[hit], R[hit]
                ok = (C >= 0) & (C < grid.n_east) & (R >= 0) & (R < grid.n_north)
                # judged before clipping: a circle reaching out of the grid is not certain
                footprints.append((i, (R * grid.n_east + C)[ok], C.size == 1))
        out = self._counts(own, footprints, "square")
        out = out[out["square"] >= 0].reset_index(drop=True)
        used, where = np.unique(out["square"].to_numpy(dtype=np.int64), return_inverse=True)
        out.insert(4, "code", grid.cell_codes(used)[where])
        return out


def _scale(crs: str, lon, lat, x, y, step_m: float = 100.0) -> np.ndarray:
    """Largest linear scale factor of the projection at each point."""
    if len(lon) == 0:
        return np.zeros(0)
    f = 1.0 / INVERSE_FLATTENING
    a, e2 = SEMI_MAJOR_AXIS_M, 2 * f - f * f
    s = np.sin(np.radians(lat))
    w = np.sqrt(1 - e2 * s**2)
    east = np.degrees(step_m / (a / w * np.cos(np.radians(lat))))
    north = np.degrees(step_m / (a * (1 - e2) / w**3))
    xe, ye = _to_projected(crs, lon + east, lat)
    xn, yn = _to_projected(crs, lon, lat + north)
    jac = np.array([[xe - x, xn - x], [ye - y, yn - y]]).transpose(2, 0, 1) / step_m
    return np.linalg.svd(jac, compute_uv=False)[:, 0]


# one full date, with or without a time, or a range that starts and ends on it
_DAY = r"(\d{4}-\d{2}-\d{2})(?:[T ][^/]*)?(?:/\1(?:[T ][^/]*)?|/\d{2}:[^/]*)?"


def overlaps(records, *, decimals: int = 2):
    """Pairs of datasets that seem to hold the same sightings, as a DataFrame.

    A repository can publish one survey twice, in a national dataset and in an
    international one, and a cube then counts it twice. The identifiers of the
    records do not show it. This compares what they say: two records match when they
    have the same taxon, the same day, and the same position rounded to ``decimals``
    (2 is about 1 km). Records that do not state one full day are not compared.

    One row per pair with a match, the largest number first:

    - ``dataset_id``, ``records``: the smaller dataset, and how many of its records
      were compared.
    - ``other_id``, ``other_records``: the larger one.
    - ``shared``: records of the smaller one with a match in the larger one.
    - ``share``: ``shared / records``. Near 1, the smaller one is probably a copy.

    It is a hint, not a proof: two observers can see different animals of one species
    on one day at one place. Look at the datasets, then give the copy to :func:`build`
    as ``without_datasets``.
    """
    import pandas as pd

    t = pd.DataFrame([(r.get("dataset_id"), r.get("taxon_id"), str(r.get("eventDate") or "").strip(),
                       r.get("decimalLongitude"), r.get("decimalLatitude")) for r in records],
                     columns=["dataset_id", "taxon_id", "day", "lon", "lat"])
    one_day = re.compile(_DAY).fullmatch
    t = t[np.array([one_day(d) is not None for d in t["day"]], dtype=bool)].dropna()
    t["day"] = t["day"].str[:10]
    for k in ("lon", "lat"):
        t[k] = t[k].astype(float).round(decimals) + 0.0  # and -0.0 is 0.0
    size = t["dataset_id"].value_counts()
    where = ["taxon_id", "day", "lon", "lat"]
    n = t.groupby([*where, "dataset_id"]).size().rename("n").reset_index()
    n = n[n.duplicated(where, keep=False)]
    pairs = n.merge(n, on=where, suffixes=("", "_other"))
    a, b = pairs["dataset_id"].map(size), pairs["dataset_id_other"].map(size)
    pairs = pairs[(a < b) | ((a == b) & (pairs["dataset_id"] < pairs["dataset_id_other"]))]
    out = (pairs.assign(shared=np.minimum(pairs["n"], pairs["n_other"]))
           .groupby(["dataset_id", "dataset_id_other"])["shared"].sum().reset_index()
           .rename(columns={"dataset_id_other": "other_id"}))
    out.insert(1, "records", out["dataset_id"].map(size).astype("int64"))
    out.insert(3, "other_records", out["other_id"].map(size).astype("int64"))
    out["share"] = out["shared"] / out["records"]
    return out.sort_values(["shared", "dataset_id", "other_id"], ascending=[False, True, True], ignore_index=True)


@_was_depth
def build(records, *, level: int = MAX_LEVEL, max_uncertainty_m: float | None = None,
          without_datasets=(), provenance: dict | None = None) -> Cube:
    """A :class:`Cube` from the records of one repository.

    ``records`` is what every connector returns (``Result.records``); pass its
    ``provenance`` too, so that the cube says where it comes from. Records of two
    repositories are refused, because GBIF and OBIS share records and the same
    sighting would be counted twice.

    ``max_uncertainty_m`` leaves out records that state a larger uncertainty.
    Records that state none are kept, and counted in ``n_unknown``.

    ``without_datasets`` leaves out whole datasets, by ``dataset_id``: the copies that
    :func:`overlaps` helps to find. An identifier that no record has is an error.
    """
    import pandas as pd

    if not 0 <= level <= MAX_LEVEL:
        raise ValueError(f"level must be between 0 and {MAX_LEVEL}, got {level}")
    records = list(records)
    origins = {(r.get("source"), r.get("taxonomy"), r.get("taxonomy_key")) for r in records}
    if len(origins) > 1:
        raise ValueError(f"records from one source and taxonomy at a time, got {sorted(map(str, origins))}")

    if isinstance(without_datasets, str):
        without_datasets = [without_datasets]
    unwanted = set(without_datasets)
    if missing := unwanted - {r.get("dataset_id") for r in records}:
        raise ValueError(f"no records of dataset {sorted(map(str, missing))}")

    left_out, rows, taxa = Counter(), [], {}
    year_only = 0
    years = {}  # many records share a date, and reading one is slow
    types = {}
    for r in records:
        if r.get("dataset_id") in unwanted:
            left_out[f"dataset left out: {r['dataset_id']}"] += 1
            continue
        if str(r.get("occurrenceStatus") or "").strip().lower() == "absent":
            left_out["recorded as absent"] += 1
            continue
        lon, lat, taxon = r.get("decimalLongitude"), r.get("decimalLatitude"), r.get("taxon_id")
        if lon is None or lat is None or not (math.isfinite(lon) and math.isfinite(lat)):
            left_out["no position"] += 1
            continue
        if taxon is None:
            left_out["no taxon"] += 1
            continue
        when = str(r.get("eventDate")), str(r.get("year"))
        if when not in years:
            years[when] = _year(r)
        year, why = years[when]
        if why:
            left_out[why] += 1
            continue
        unc = _uncertainty(r)
        if max_uncertainty_m is not None and unc > max_uncertainty_m:
            left_out["uncertainty above the limit"] += 1
            continue
        year_only += _slashed_year(r.get("eventDate")) is not None
        taxa.setdefault(taxon, r.get("taxon_name"))
        basis = r.get("basisOfRecord")
        if basis not in types:
            types[basis] = record_type(basis)
        rows.append((taxon, year, float(lon), float(lat), unc, types[basis]))

    t = pd.DataFrame(rows, columns=["taxon_id", "year", "lon", "lat", "uncertainty_m", "record_type"])
    t["cell"] = (assign_cells(t["lon"], t["lat"], level) if rows else np.zeros(0)).astype(np.uint64)
    table = (t.groupby(["taxon_id", "year", "cell", "uncertainty_m", "record_type"], dropna=False, sort=True)
             .size().rename("n").reset_index())
    source, taxonomy, key = next(iter(origins), (None, None, None))
    kinds = Counter(row[5] for row in rows)
    return Cube(int(level), table, taxa, dict(left_out), {
        **(provenance or {}),
        "cube": {
            "producer": f"healpix-connector {__version__}",
            "repository": source, "taxonomy": taxonomy, "taxonomy_key": key,
            "level": int(level), "ellipsoid": ELLIPSOID, "indexing_scheme": "nested",
            "time": "year of eventDate, else the record's year",
            "max_uncertainty_m": max_uncertainty_m, "without_datasets": sorted(unwanted),
            "records_read": len(records), "records_kept": len(rows),
            "record_types": dict(kinds.most_common()), "year_only_dates": year_only, "left_out": dict(left_out),
        },
    })
