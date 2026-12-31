"""HEALPix cells onto a projected reporting grid (the EEA reference grid, and the like).

Reporting is asked for on fixed, projected, square grids - the EEA reference
grid at 1 km, 10 km and 100 km, national grids, and so on - while the store here
is ellipsoidal HEALPix. This module turns one into the other.

The point of doing it this way is that the mapping is **static**: a reporting
grid's squares never move, so the operator from cells to squares is built once
per ``(level, grid)``, cached, and then reused for every variable, every time
step and every scenario. Only the cheap part, a grouped sum, is paid per
request. That is what makes one stored cube able to serve many reporting grids
instead of one stored product per grid.

Both grids are equal-area - HEALPix by construction, the EEA grid because
ETRS89-LAEA (EPSG:3035) is a Lambert azimuthal equal-area projection - so a
uniform lattice of sample points in projected coordinates is also a uniform
sample *by area*. The mean over those samples is therefore an unbiased estimate
of the area-weighted mean of the field over the square, with no latitude
weighting anywhere. Accuracy is set by ``samples_per_axis``: only squares cut by
a cell boundary are affected, and their error falls as the lattice is refined
(``tests/test_reporting.py`` measures that convergence; the accuracy actually
reached against a direct per-grid conversion is measured in
``examples/eea_reporting_grid.py``).

A square whose cells are missing from the store reads NaN, and ``coverage``
says what fraction of it was answered - never a neighbouring square's value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from healpix_connector.conventions import ELLIPSOID, _was_depth
from healpix_connector.resampling import take_by_cell

# The EEA reference grid is defined in ETRS89-LAEA and aligned to that CRS's
# origin: a cell's code gives its lower-left corner as a multiple of the
# resolution, e.g. 10kmE400N300 is (4 000 000, 3 000 000) m.
EEA_CRS = "EPSG:3035"
EEA_RESOLUTIONS_M = (1_000.0, 10_000.0, 100_000.0)


def _to_lonlat(crs: str, easting: np.ndarray, northing: np.ndarray):
    """Projected coordinates to WGS84 lon/lat, via GDAL (no extra dependency)."""
    from rasterio.crs import CRS
    from rasterio.warp import transform

    lon, lat = transform(CRS.from_string(crs), CRS.from_epsg(4326),
                         np.asarray(easting, dtype=np.float64).tolist(),
                         np.asarray(northing, dtype=np.float64).tolist())
    return np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)


def _to_projected(crs: str, lon: np.ndarray, lat: np.ndarray):
    from rasterio.crs import CRS
    from rasterio.warp import transform

    x, y = transform(CRS.from_epsg(4326), CRS.from_string(crs),
                     np.asarray(lon, dtype=np.float64).tolist(),
                     np.asarray(lat, dtype=np.float64).tolist())
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


@dataclass(frozen=True)
class ReportingGrid:
    """An axis-aligned square grid in a projected CRS.

    ``east_min``/``north_min`` are the lower-left corner of square (0, 0), and
    squares are numbered row-major from there: ``index = row * n_east + col``,
    with ``row`` counted northwards.
    """

    crs: str
    resolution_m: float
    east_min: float
    north_min: float
    n_east: int
    n_north: int

    @property
    def n_squares(self) -> int:
        """Number of squares in the grid."""
        return int(self.n_east) * int(self.n_north)

    @classmethod
    def eea(cls, resolution_m: float, bbox: tuple[float, float, float, float],
            densify: int = 50) -> "ReportingGrid":
        """The EEA reference grid squares covering a lon/lat ``bbox``.

        Only the three published EEA resolutions are accepted, because a square
        that is not on that ladder has no EEA cell code and reporting against it
        would be a different grid wearing the same name.
        """
        if resolution_m not in EEA_RESOLUTIONS_M:
            raise ValueError(
                f"EEA reference grid resolutions are {EEA_RESOLUTIONS_M}, got {resolution_m}"
            )
        return cls.from_bounds(EEA_CRS, resolution_m, bbox, densify=densify)

    @classmethod
    def from_bounds(cls, crs: str, resolution_m: float,
                    bbox: tuple[float, float, float, float],
                    densify: int = 50) -> "ReportingGrid":
        """Square grid in ``crs`` covering a lon/lat ``bbox``, aligned to the CRS origin.

        ``bbox`` is (lon_min, lat_min, lon_max, lat_max). The projected bounds are
        taken from a densified outline of the box, not just its corners, because a
        lon/lat box does not map to a rectangle in a projected CRS; they are then
        snapped outwards onto whole multiples of ``resolution_m``, which is the
        alignment the EEA reference grid uses and the one that makes a square's
        corner reconstructible from its index alone.

        ``crs`` should be equal-area or very nearly so over the box: the operator
        samples each square on a uniform lattice in projected coordinates and
        averages, which estimates the area-weighted mean only if equal projected
        area means equal true area. That holds for ETRS89-LAEA by construction and
        for UTM to within its ~0.04% scale distortion inside a zone; it does not
        hold for Web Mercator, where it would weight high latitudes wrongly.
        """
        lon_min, lat_min, lon_max, lat_max = (float(v) for v in bbox)
        if not (lon_min < lon_max and lat_min < lat_max):
            raise ValueError("bbox must be (lon_min, lat_min, lon_max, lat_max) with min < max")

        t = np.linspace(0.0, 1.0, int(densify))
        lon = np.concatenate([lon_min + t * (lon_max - lon_min), np.full(t.size, lon_max),
                              lon_max - t * (lon_max - lon_min), np.full(t.size, lon_min)])
        lat = np.concatenate([np.full(t.size, lat_min), lat_min + t * (lat_max - lat_min),
                              np.full(t.size, lat_max), lat_max - t * (lat_max - lat_min)])
        x, y = _to_projected(crs, lon, lat)
        if not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError(f"bbox {bbox} does not project finitely into {crs}")

        r = float(resolution_m)
        if r <= 0:
            raise ValueError(f"resolution must be > 0, got {resolution_m}")
        e0 = np.floor(x.min() / r) * r
        n0 = np.floor(y.min() / r) * r
        return cls(crs=crs, resolution_m=r, east_min=float(e0), north_min=float(n0),
                   n_east=int(np.ceil(x.max() / r) - e0 / r),
                   n_north=int(np.ceil(y.max() / r) - n0 / r))

    def square_centres(self) -> tuple[np.ndarray, np.ndarray]:
        """Easting and northing of every square's centre, row-major."""
        r = self.resolution_m
        e = self.east_min + (np.arange(self.n_east) + 0.5) * r
        n = self.north_min + (np.arange(self.n_north) + 0.5) * r
        E, N = np.meshgrid(e, n)
        return E.ravel(), N.ravel()

    def cell_codes(self, squares=None) -> np.ndarray:
        """EEA grid cell codes, e.g. ``10kmE400N300``, of ``squares`` (indices), or of all, row-major.

        A 1 km grid of Europe has over 40 million squares: pass the ones you need.
        """
        r = self.resolution_m
        tag = f"{int(r // 1000)}km" if r >= 1000 else f"{int(r)}m"
        index = np.arange(self.n_squares) if squares is None else np.asarray(squares, dtype=np.int64)
        if index.size and (index.min() < 0 or index.max() >= self.n_squares):
            raise ValueError(f"square indices must be from 0 to {self.n_squares - 1}")
        col = (self.east_min / r + index % self.n_east).astype(np.int64)
        row = (self.north_min / r + index // self.n_east).astype(np.int64)
        return np.array([f"{tag}E{c}N{n}" for c, n in zip(col, row)], dtype=object)

    def index_of_projected(self, easting: np.ndarray, northing: np.ndarray) -> np.ndarray:
        """Square index of each projected point; -1 for points outside the grid."""
        r = self.resolution_m
        col = np.floor((np.asarray(easting, dtype=np.float64) - self.east_min) / r).astype(np.int64)
        row = np.floor((np.asarray(northing, dtype=np.float64) - self.north_min) / r).astype(np.int64)
        inside = (col >= 0) & (col < self.n_east) & (row >= 0) & (row < self.n_north)
        return np.where(inside, row * self.n_east + col, -1)


def utm_crs_for(lon: float, lat: float) -> str:
    """EPSG code of the UTM zone containing ``(lon, lat)``.

    32600 + zone north of the equator, 32700 + zone south of it. Equal-area is
    not exact in UTM, but its scale error inside a zone is about 0.04%, which is
    far below the sampling error of any reporting aggregation.
    """
    if not -80.0 <= lat <= 84.0:
        raise ValueError(f"UTM is defined for latitudes -80..84, got {lat}")

    lon = ((float(lon) + 180.0) % 360.0) - 180.0
    lat = float(lat)
    zone = int(((lon + 180.0) % 360.0) // 6.0) + 1

    # UTM is not six degrees everywhere: two exceptions are part of the published
    # grid, and both fall in Europe, so neither is hypothetical here. Scale error is
    # not the reason to honour them -- Bergen at 5E is nearer zone 31's central
    # meridian than zone 32's -- interoperability is: Norwegian national data is on
    # the conventional zone, and a reporting grid that silently differs from it does
    # not line up with anything it is meant to be compared against.
    if 56.0 <= lat < 64.0 and 3.0 <= lon < 12.0:
        # Band V: zone 32 widened to nine degrees for southwest Norway, so 31V keeps
        # only 0-3E and covers open water.
        zone = 32
    elif 72.0 <= lat <= 84.0 and 0.0 <= lon < 42.0:
        # Band X: 32X, 34X and 36X do not exist. Four zones cover 0-42E instead of
        # seven, 31X and 37X nine degrees wide and 33X and 35X twelve.
        for upper, z in ((9.0, 31), (21.0, 33), (33.0, 35), (42.0, 37)):
            if lon < upper:
                zone = z
                break

    return f"EPSG:{(32600 if lat >= 0 else 32700) + zone}"


@_was_depth
@dataclass(frozen=True)
class CellToGrid:
    """A built operator mapping HEALPix cells at ``level`` onto ``grid``'s squares.

    Build it once and keep it: it depends only on the geometry, not on any data,
    so the same operator serves every variable and every time step. ``apply`` is
    then a grouped sum over ``sample_cells``.
    """

    level: int
    grid: ReportingGrid
    samples_per_axis: int
    sample_square: np.ndarray  # int64, index into grid squares, sorted
    sample_cells: np.ndarray  # uint64, the HEALPix cell each sample point falls in

    @property
    def samples_per_square(self) -> int:
        """Number of points sampled in each square."""
        return int(self.samples_per_axis) ** 2

    def apply(self, values: np.ndarray, cell_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Area-weighted mean of ``values`` over each square.

        ``values`` is one number per cell, aligned on ``cell_ids`` (any order).
        Returns ``(mean, coverage)``, both of length ``grid.n_squares``:
        ``coverage`` is the fraction of each square's sample points that found a
        cell in ``cell_ids`` and a finite value there. A square with no coverage
        reads NaN rather than borrowing from its neighbours.
        """
        v = take_by_cell(np.asarray(values, dtype=float), cell_ids, self.sample_cells)
        if v.ndim != 1:
            raise ValueError("apply takes one value per cell; pass a single field")
        ok = np.isfinite(v)
        n = self.grid.n_squares
        hit = np.bincount(self.sample_square[ok], minlength=n).astype(float)
        tot = np.bincount(self.sample_square, minlength=n).astype(float)
        acc = np.bincount(self.sample_square[ok], weights=v[ok], minlength=n)
        with np.errstate(invalid="ignore", divide="ignore"):
            mean = np.where(hit > 0, acc / hit, np.nan)
            coverage = np.where(tot > 0, hit / tot, 0.0)
        return mean, coverage


@_was_depth
def build_operator(grid: ReportingGrid, level: int, samples_per_axis: int = 10) -> CellToGrid:
    """Build the static cells-to-squares operator for ``grid`` at ``level``.

    Each square is sampled on a ``samples_per_axis`` x ``samples_per_axis``
    lattice of sub-square centres. Because the grid's CRS is equal-area, that
    lattice samples the square uniformly by area, so averaging the cell values
    found at those points estimates the area-weighted mean over the square
    without any latitude weighting.

    Cost is ``n_squares * samples_per_axis**2`` coordinate transforms and cell
    lookups, paid once.
    """
    from healpix_geo import nested

    if samples_per_axis < 1:
        raise ValueError("samples_per_axis must be >= 1")
    k = int(samples_per_axis)
    r = grid.resolution_m

    # Sub-square centre offsets within one square, in projected metres.
    off = (np.arange(k) + 0.5) * (r / k)
    dE, dN = np.meshgrid(off, off)
    dE, dN = dE.ravel(), dN.ravel()

    col = np.arange(grid.n_east, dtype=np.float64) * r + grid.east_min
    row = np.arange(grid.n_north, dtype=np.float64) * r + grid.north_min
    E0, N0 = np.meshgrid(col, row)
    E0, N0 = E0.ravel(), N0.ravel()  # lower-left corner of each square, row-major

    easting = (E0[:, None] + dE[None, :]).ravel()
    northing = (N0[:, None] + dN[None, :]).ravel()
    square = np.repeat(np.arange(grid.n_squares, dtype=np.int64), dE.size)

    lon, lat = _to_lonlat(grid.crs, easting, northing)
    finite = np.isfinite(lon) & np.isfinite(lat)
    if not finite.all():
        lon, lat, square = lon[finite], lat[finite], square[finite]

    cells = nested.lonlat_to_healpix(lon, lat, np.uint8(level), ellipsoid=ELLIPSOID)
    return CellToGrid(level=int(level), grid=grid, samples_per_axis=k,
                      sample_square=square, sample_cells=np.asarray(cells, dtype=np.uint64))
