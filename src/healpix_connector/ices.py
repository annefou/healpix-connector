"""ICES statistical rectangles: the reporting unit for North Atlantic fisheries.

Catch and effort in the Northeast Atlantic are reported per *statistical
rectangle*, a unit of 1 degree of longitude by 0.5 degree of latitude labelled
like ``39F1``. Fisheries data therefore arrives keyed by that name rather than by
coordinates, so the join this module provides is name to cells and back.

The scheme is decodable, so nothing here needs the network or a lookup table:

* **rows** are numbered from 01 at 36N upward in 0.5 degree steps, so ``39`` is
  55.0N to 55.5N;
* **columns** run from 44W in 1 degree steps, lettered with a digit: ``A0`` to
  ``A3`` cover 44W to 40W, then each later letter takes ten, ``B0`` to ``B9``
  covering 40W to 30W, and so on to ``M8`` at 68E.

**The letter I is skipped.** That is easy to miss and silently shifts every
column east of 30E by ten degrees. It was confirmed against ICES's own service
rather than assumed: with I included, ``M8`` would be 78E; ICES puts it at 68E.

Because a rectangle is fixed in degrees, its area falls with latitude, and ICES
publishes that area per rectangle in its reference layer. Ours agrees with theirs
to the integer precision they publish, which makes their field an independent
check on :func:`healpix_connector.conventions.cell_area_m2`'s authalic basis.

The spread is the reason this module exists. Over the ICES area, 36N to 85N, a
rectangle runs from 4,987 km2 to 571 km2, a factor of 8.7. So a catch or an
effort reported *per rectangle* is not comparable between the Bay of Biscay and
the Barents Sea without an area weight, and nothing in the rectangle name says
so. Equal-area cells remove the correction rather than requiring it.

Reference layer, CC-BY-4.0:
``gis.ices.dk/gis/rest/services/ICES_reference_layers/ICES_Statrec_complete``
"""

from __future__ import annotations

import gzip
import re
from pathlib import Path

import numpy as np
from healpix_geo import nested

from healpix_connector.conventions import ELLIPSOID, box_area_m2, cell_area_m2, _was_depth

# The grid's origin and step, from ICES's own reference layer.
SOUTH_ORIGIN = 36.0
ROW_HEIGHT = 0.5
WEST_ORIGIN = -44.0
COLUMN_WIDTH = 1.0

# I is skipped. See the module docstring: this was measured, not assumed.
LETTERS = "ABCDEFGHJKLM"

# The first letter carries four columns, every later one ten.
_FIRST_LETTER_COLUMNS = 4
_LETTER_COLUMNS = 10

# The extent ICES publishes: rows 01 to 98, columns A0 to M8.
MAX_ROW = 98
MAX_COLUMN = _FIRST_LETTER_COLUMNS + (len(LETTERS) - 1) * _LETTER_COLUMNS - 1

_NAME = re.compile(r"^(?P<row>[0-9]{2})(?P<letter>[A-Z])(?P<digit>[0-9])$")


def _column_of_lon(lon: float) -> int:
    return int(np.floor((lon - WEST_ORIGIN) / COLUMN_WIDTH))


def _row_of_lat(lat: float) -> int:
    return int(np.floor((lat - SOUTH_ORIGIN) / ROW_HEIGHT))


def _column_label(column: int) -> str:
    if column < _FIRST_LETTER_COLUMNS:
        return f"{LETTERS[0]}{column}"
    rest = column - _FIRST_LETTER_COLUMNS
    return f"{LETTERS[1 + rest // _LETTER_COLUMNS]}{rest % _LETTER_COLUMNS}"


def _column_of_label(letter: str, digit: int) -> int:
    index = LETTERS.index(letter)
    if index == 0:
        return digit
    return _FIRST_LETTER_COLUMNS + (index - 1) * _LETTER_COLUMNS + digit


def rectangle_name(lon: float, lat: float) -> str:
    """The rectangle containing ``(lon, lat)``, as ICES names it.

    The west and south edges belong to the rectangle, the east and north edges to
    the next one, which is the usual half-open convention and matches ICES's own
    WEST/SOUTH/EAST/NORTH fields.

    ``lon`` is accepted in either ``[-180, 180)`` or ``[0, 360)``, because
    ``healpix_geo``'s ``healpix_to_lonlat`` and ``vertices`` return the latter and
    this grid is specified in the former. Without that, every cell west of
    Greenwich raised here while :func:`cells_to_rectangles`, which wraps its own
    input, answered correctly for the same point: 352.517 is -7.5, which is 29E2.
    """
    wrapped = lon - 360.0 if lon > 180.0 else lon
    column, row = _column_of_lon(wrapped), _row_of_lat(lat)
    if not 0 <= row <= MAX_ROW - 1:
        raise ValueError(
            f"latitude {lat} is outside the ICES rectangle grid "
            f"({SOUTH_ORIGIN} to {SOUTH_ORIGIN + MAX_ROW * ROW_HEIGHT})"
        )
    if not 0 <= column <= MAX_COLUMN:
        # Report what the caller passed, not the wrapped value: a complaint about
        # -160 for an argument of 200 reads as a bug in here rather than in the call.
        raise ValueError(
            f"longitude {lon} is outside the ICES rectangle grid "
            f"({WEST_ORIGIN} to {WEST_ORIGIN + (MAX_COLUMN + 1) * COLUMN_WIDTH})"
        )
    return f"{row + 1:02d}{_column_label(column)}"


def rectangle_bounds(name: str) -> tuple[float, float, float, float]:
    """``(west, south, east, north)`` of a named rectangle, in degrees."""
    m = _NAME.match(name.strip().upper())
    if m is None:
        raise ValueError(f"{name!r} is not an ICES rectangle name, e.g. 39F1")
    letter, digit = m["letter"], int(m["digit"])
    if letter not in LETTERS:
        raise ValueError(
            f"{name!r} uses column letter {letter!r}; ICES uses {LETTERS} "
            "(I is skipped)"
        )
    row = int(m["row"]) - 1
    if not 0 <= row <= MAX_ROW - 1:
        raise ValueError(f"{name!r} has row {m['row']}, outside 01 to {MAX_ROW:02d}")
    column = _column_of_label(letter, digit)
    if column > MAX_COLUMN:
        raise ValueError(f"{name!r} is east of the grid's last column, M8")
    west = WEST_ORIGIN + column * COLUMN_WIDTH
    south = SOUTH_ORIGIN + row * ROW_HEIGHT
    return (west, south, west + COLUMN_WIDTH, south + ROW_HEIGHT)


def rectangle_area_km2(name: str) -> float:
    """True area of a named rectangle on WGS84, in square kilometres.

    ICES publishes this per rectangle as ``AREA_KM2``. Ours agrees to the integer
    precision they publish, which makes their field an independent check on the
    authalic basis of :func:`healpix_connector.conventions.cell_area_m2`.
    """
    west, south, east, north = rectangle_bounds(name)
    return box_area_m2(west, south, east, north) / 1e6


@_was_depth
def rectangle_cells(name: str, level: int) -> tuple[np.ndarray, np.ndarray]:
    """``(covering, interior)`` HEALPix cells of a named rectangle.

    ``covering`` is every cell the rectangle touches, ``interior`` the subset that
    lies wholly inside it, so the rectangle's area is bracketed the same way a
    site's is in :mod:`healpix_connector.sites`. The exact area is already known
    from :func:`rectangle_area_km2`; the bracket is here to show how much of the
    rectangle a given level can actually resolve.
    """
    west, south, east, north = rectangle_bounds(name)
    ring = np.array(
        [[west, south], [east, south], [east, north], [west, north], [west, south]],
        dtype="float64",
    )
    cells, _, fully = nested.polygon_coverage(
        ring, np.uint8(level), ellipsoid=ELLIPSOID, flat=True
    )
    cells = np.asarray(cells, dtype="uint64")
    return cells, cells[np.asarray(fully, dtype=bool)]


@_was_depth
def cells_to_rectangles(cell_ids: np.ndarray, level: int) -> np.ndarray:
    """The rectangle each cell's centre falls in, as an array of names.

    This is the join fisheries data needs: catch and effort arrive keyed by
    rectangle name, not by coordinates, so a cell-indexed store meets them here.
    A cell whose centre lies outside the grid gets an empty string rather than
    raising, because a region of interest usually overruns the ICES area at its
    edges.
    """
    cell_ids = np.asarray(cell_ids, dtype="uint64")
    lon, lat = nested.healpix_to_lonlat(cell_ids, np.uint8(level), ellipsoid=ELLIPSOID)
    lon = np.asarray(lon, dtype=float)
    # healpix-geo returns longitude in [0, 360); the ICES grid is specified in
    # [-180, 180) and spans 44W to 69E, so without this every cell west of
    # Greenwich -- a third of the grid -- falls outside it and gets "".
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    lat = np.asarray(lat, dtype=float)
    out = np.empty(cell_ids.size, dtype="<U4")
    for i in range(cell_ids.size):
        try:
            out[i] = rectangle_name(float(lon[i]), float(lat[i]))
        except ValueError:
            out[i] = ""
    return out


def aggregate(stats, names: list[str] | None = None):
    """Serve a HEALPix store onto ICES rectangles.

    Returns ``(names, mean, coverage)``: for each rectangle, the area-weighted
    mean of the cells whose centres fall in it, and the share of the rectangle
    those cells' valid area accounts for. With ``names`` given, those rectangles
    in that order; otherwise every rectangle the store touches, sorted.

    The weighting is by each cell's valid area, so cells only partly covered by
    valid source data count proportionally. Cells are equal area, so no latitude
    correction enters: that is the point of doing it this way rather than
    aggregating degree boxes.
    """
    assigned = cells_to_rectangles(stats.cell_ids, stats.level)
    inside = assigned != ""
    if names is None:
        names = sorted(set(assigned[inside].tolist()))
    index = {n: i for i, n in enumerate(names)}

    mean = np.full(len(names), np.nan)
    covered = np.zeros(len(names))
    weight = np.asarray(stats.coverage, dtype=float) * cell_area_m2(stats.level)
    values = np.asarray(stats.mean, dtype=float)

    totals = np.zeros(len(names))
    sums = np.zeros(len(names))
    for i in np.flatnonzero(inside):
        j = index.get(str(assigned[i]))
        if j is None or not np.isfinite(values[i]):
            continue
        sums[j] += weight[i] * values[i]
        totals[j] += weight[i]
    good = totals > 0
    mean[good] = sums[good] / totals[good]
    for n, j in index.items():
        covered[j] = totals[j] / (rectangle_area_km2(n) * 1e6)
    return names, mean, covered


# --- Areas and ecoregions -------------------------------------------------
#
# Statistical rectangles are a formula, so the code above is a codec and ships no
# data. Areas and ecoregions are not: `27.3.d.27` is defined by legal text and
# cannot be derived from a coordinate, so the boundaries have to be stored. They
# are stored as cell sets rather than polygons because the polygons are enormous
# -- one ecoregion is 7.3 MB, 2152 rings, 178,098 points, tracing every fjord --
# while the same boundary at level 10 is a few kilobytes. See
# scripts/build_ices_mocs.py, which builds them, and docs/upstream-issues.md.

_MOC_LEVEL = 29  # RangeMOCIndex expresses ranges at this level, whatever the cells' own

_UNIT_FILES = {
    "areas": "ices_areas_d{level}.csv.gz",
    "ecoregions": "ices_ecoregions_d{level}.csv.gz",
}

_unit_cache: dict[tuple[str, int], dict] = {}


def _unit_table(kind_of_unit: str, boundary_level: int):
    """``{code: (starts, ends)}`` for one unit system, each sorted by start.

    Kept per unit rather than as one flat table. A flat table with one
    ``searchsorted`` would be faster and is wrong: the units themselves do not
    overlap, but their *covering* sets do, because a covering set holds every cell
    the boundary touches and adjacent units share those cells. Their ranges
    therefore interleave, and the last range beginning at or before a cell is not
    always the range containing it -- 50N 7.5W landed in Celtic Seas' range while a
    later-starting Oceanic north-east Atlantic range won the search and answered
    "outside".
    """
    key = (kind_of_unit, boundary_level)
    if key in _unit_cache:
        return _unit_cache[key]

    name = _UNIT_FILES[kind_of_unit].format(level=boundary_level)
    path = Path(__file__).parent / "data" / name
    if not path.exists():
        raise FileNotFoundError(
            f"{name} is not present. ICES {kind_of_unit} are stored, not computed; "
            f"build them with scripts/build_ices_mocs.py --layer "
            f"ICES_{'Areas' if kind_of_unit == 'areas' else 'Ecoregions'} "
            f"--level {boundary_level}"
        )

    per: dict[tuple[str, str], list[tuple[int, int]]] = {}
    with gzip.open(path, "rt") as fh:
        for line in fh:
            if line.startswith("#") or line.startswith("code,"):
                continue
            code, kind, lo, hi = line.rstrip("\n").split(",")
            per.setdefault((code, kind), []).append((int(lo), int(hi)))

    out: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for k, pairs in per.items():
        arr = np.asarray(sorted(pairs), dtype="uint64")
        out[k] = (arr[:, 0].copy(), arr[:, 1].copy())
    _unit_cache[key] = out
    return out


def _in_ranges(at29: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    """Which of ``at29`` fall in one unit's own ranges, which are disjoint and sorted."""
    i = np.searchsorted(starts, at29, side="right") - 1
    ok = i >= 0
    if not ok.any():
        return ok
    j = np.clip(i, 0, ends.size - 1)
    return ok & (at29 < ends[j])


def _cells_to_units(cell_ids, level: int, kind_of_unit: str, boundary_level: int = 10):
    """The one unit each cell belongs to, by whose boundary contains its centre.

    A cell's centre lies in exactly one of a set of units that do not overlap, so
    this needs no tie-break and no arbitrary rule. That matters: the lookup used
    to take the first covering unit in sort order, which is deterministic and
    almost always wrong where it applies. Every one of the 223 cells where we
    disagreed with the ecoregion EMODnet ships was a cell touching two ecoregions
    where ours happened to sort first -- Celtic Seas before Greater North Sea,
    Barents Sea before Norwegean Sea -- and in 88% of them the cell's centre was
    in EMODnet's unit, not ours.

    A boundary cell still belongs to both its neighbours in every sense except
    this one; :func:`units_touching` is the answer where that matters.
    """
    table = _unit_table(kind_of_unit, boundary_level)
    cells = np.asarray(cell_ids, dtype="uint64")
    # Ranges are level-29 indices, so a cell finer than the stored boundary falls
    # inside its ancestor's range and needs no separate boundary set. The answer is
    # then exactly its ancestor's: a level-13 query does not resolve the boundary to
    # 800 m, it still resolves it to the stored level.
    at29 = cells << np.uint64(2 * (_MOC_LEVEL - level))

    out = np.full(cells.size, "", dtype=object)
    unset = np.ones(cells.size, dtype=bool)

    for code in sorted({c for c, k in table if k == "centre"}):
        if not unset.any():
            break
        starts, ends = table[(code, "centre")]
        hit = unset & _in_ranges(at29, starts, ends)
        out[hit] = code
        unset &= ~hit
    return out.astype(str)


@_was_depth
def units_touching(cell_ids, level: int, kind_of_unit: str, *,
                   boundary_level: int = 10) -> list[list[str]]:
    """Every unit whose boundary covers each cell, so shared boundaries are visible.

    A cell on the boundary between two areas belongs to both. :func:`cells_to_areas`
    has to pick one; this does not.
    """
    table = _unit_table(kind_of_unit, boundary_level)
    cells = np.asarray(cell_ids, dtype="uint64")
    at29 = cells << np.uint64(2 * (_MOC_LEVEL - level))
    found: list[list[str]] = [[] for _ in range(cells.size)]
    for code in sorted({c for c, k in table if k == "covering"}):
        starts, ends = table[(code, "covering")]
        for i in np.flatnonzero(_in_ranges(at29, starts, ends)):
            found[int(i)].append(code)
    return found


@_was_depth
def cells_to_areas(cell_ids: np.ndarray, level: int, *,
                   boundary_level: int = 10) -> np.ndarray:
    """The ICES area (``27.3.d.27``) each cell falls in, ``""`` where none does.

    Areas, not rectangles, are the unit fisheries advice is given in: a stock
    assessment is for ``27.3.d.27``. Use :func:`parent_area` to roll up.

    ``level`` is the cells' own level; ``boundary_level`` is the level the
    boundaries are stored at, and the finest the answer can be.
    """
    return _cells_to_units(cell_ids, level, "areas", boundary_level)


@_was_depth
def cells_to_ecoregions(cell_ids: np.ndarray, level: int, *,
                        boundary_level: int = 10) -> np.ndarray:
    """The ICES ecoregion each cell falls in, ``""`` where none does.

    ``level`` is the cells' own level; ``boundary_level`` is the level the
    boundaries are stored at, and the finest the answer can be.
    """
    return _cells_to_units(cell_ids, level, "ecoregions", boundary_level)


def parent_area(code: str, parts: int) -> str:
    """``27.3.d.27`` to ``27.3.d`` (``parts=3``), ``27.3`` (2), ``27`` (1).

    The hierarchy is in the code, so rolling up is a string operation and needs no
    second boundary set. That is only true because the shipped areas are leaves.
    """
    bits = str(code).split(".")
    if parts < 1 or parts > len(bits):
        raise ValueError(f"{code!r} has {len(bits)} parts; asked for {parts}")
    return ".".join(bits[:parts])
