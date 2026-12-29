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

import re

import numpy as np
from healpix_geo import nested

from healpix_connector.conventions import ELLIPSOID, box_area_m2, cell_area_m2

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


def rectangle_cells(name: str, depth: int) -> tuple[np.ndarray, np.ndarray]:
    """``(covering, interior)`` HEALPix cells of a named rectangle.

    ``covering`` is every cell the rectangle touches, ``interior`` the subset that
    lies wholly inside it, so the rectangle's area is bracketed the same way a
    site's is in :mod:`healpix_connector.sites`. The exact area is already known
    from :func:`rectangle_area_km2`; the bracket is here to show how much of the
    rectangle a given depth can actually resolve.
    """
    west, south, east, north = rectangle_bounds(name)
    ring = np.array(
        [[west, south], [east, south], [east, north], [west, north], [west, south]],
        dtype="float64",
    )
    cells, _, fully = nested.polygon_coverage(
        ring, np.uint8(depth), ellipsoid=ELLIPSOID, flat=True
    )
    cells = np.asarray(cells, dtype="uint64")
    return cells, cells[np.asarray(fully, dtype=bool)]


def cells_to_rectangles(cell_ids: np.ndarray, depth: int) -> np.ndarray:
    """The rectangle each cell's centre falls in, as an array of names.

    This is the join fisheries data needs: catch and effort arrive keyed by
    rectangle name, not by coordinates, so a cell-indexed store meets them here.
    A cell whose centre lies outside the grid gets an empty string rather than
    raising, because a region of interest usually overruns the ICES area at its
    edges.
    """
    cell_ids = np.asarray(cell_ids, dtype="uint64")
    lon, lat = nested.healpix_to_lonlat(cell_ids, np.uint8(depth), ellipsoid=ELLIPSOID)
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
    assigned = cells_to_rectangles(stats.cell_ids, stats.depth)
    inside = assigned != ""
    if names is None:
        names = sorted(set(assigned[inside].tolist()))
    index = {n: i for i, n in enumerate(names)}

    mean = np.full(len(names), np.nan)
    covered = np.zeros(len(names))
    weight = np.asarray(stats.coverage, dtype=float) * cell_area_m2(stats.depth)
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
