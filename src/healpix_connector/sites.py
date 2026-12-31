"""Protected sites and other named areas, as sets of HEALPix cells.

A site - a Natura 2000 SAC or SPA, a marine protected area, a biogeographical
region - arrives as a polygon. Once it is a set of cell ids it stops being
geometry: "which records are in this site" becomes an integer set test,
"these two sites together" a union, "the part of this site in that one" an
intersection. None of it needs a projection, and all of it composes.

Area is *bounded*, not guessed. ``polygon_coverage`` reports which of the
covering cells lie entirely inside the boundary, so a site's true area is known
to be between the interior cells' area and all the covering cells' area. The gap
is the boundary, and it narrows with level. That is an honest answer where a
single number would not be, and because HEALPix cells are equal area the bounds
are directly comparable from Iberia to Lapland with no projection anywhere.

Holes are subtracted, and an island inside a hole is kept: a cell belongs to the
site if more outer rings touch it than holes contain it.

Readers: ``from_geojson`` needs nothing beyond the standard library, so it works
on anything that can emit GeoJSON. ``from_vector`` reads GeoPackage, Shapefile,
FlatGeobuf or GeoParquet through pyogrio, which is an optional dependency.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from healpix_connector.conventions import ELLIPSOID, cell_area_m2, _was_depth
from healpix_connector.region import Region

# Identifier fields seen on protected-area data, most specific first. Natura 2000
# publishes SITECODE; the World Database on Protected Areas publishes WDPAID.
ID_FIELDS = ("SITECODE", "sitecode", "site_code", "SITE_CODE", "WDPAID", "wdpaid",
             "WDPA_PID", "id", "ID")
NAME_FIELDS = ("SITENAME", "sitename", "site_name", "SITE_NAME", "NAME", "name")


@_was_depth
@dataclass(frozen=True)
class Site:
    """One named area and the cells it covers at ``level``."""

    site_id: str
    name: str
    level: int
    cell_ids: np.ndarray = field(compare=False)  # uint64, sorted, unique
    interior: np.ndarray = field(compare=False)  # the subset wholly inside the boundary
    centre: np.ndarray = field(compare=False)  # the subset whose centre is inside
    properties: dict = field(default_factory=dict, compare=False)

    @property
    def n_cells(self) -> int:
        """Number of cells the site covers, boundary cells included."""
        return int(self.cell_ids.size)

    def area_bounds_km2(self) -> tuple[float, float]:
        """(lower, upper) bounds on the site's true area, in km2.

        Lower: the cells wholly inside the boundary. Upper: every cell the
        boundary touches. The true area lies between them; the width of the
        interval is the boundary's own extent and shrinks as ``level`` rises.
        """
        a = cell_area_m2(self.level) / 1e6
        return float(self.interior.size * a), float(self.cell_ids.size * a)

    @property
    def area_km2(self) -> float:
        """One number for the area: the cells whose centre is inside.

        Better than the midpoint of :meth:`area_bounds_km2`, and measured rather
        than assumed. Against the areas ICES publishes for its 66 statistical
        areas, counting centre-inside cells is off by 0.59% on average and 3.04%
        at worst, where the midpoint is off by 0.95% and 6.33%; it is the closer
        of the two for 43 of the 66. Centre-counting is also the estimator that
        does not depend on how ragged the boundary is, since each cell is in or
        out rather than partly counted.

        Use :meth:`area_bounds_km2` when a bound matters rather than an estimate:
        this number can be either side of the truth, the bounds cannot.
        """
        return float(self.centre.size * cell_area_m2(self.level) / 1e6)

    def region(self) -> Region:
        """The site's covering cells as a :class:`Region`, to query a connector with."""
        return Region.from_cells(self.cell_ids, self.level)

    def contains_cells(self, cells, *, interior_only: bool = False) -> np.ndarray:
        """Boolean mask of which ``cells`` belong to this site: an integer set test."""
        target = self.interior if interior_only else self.cell_ids
        return np.isin(np.asarray(cells, dtype=np.uint64), target)


def _ring_cells(ring, level: int):
    """(covering cells, wholly-inside cells) of one closed ring."""
    from healpix_geo import nested

    v = np.asarray([(float(x), float(y)) for x, y in ring], dtype=float)
    if v.shape[0] > 1 and np.array_equal(v[0], v[-1]):
        v = v[:-1]
    if v.shape[0] < 3:
        raise ValueError("a ring needs at least 3 distinct vertices")
    ids, _, full = nested.polygon_coverage(v, level, ellipsoid=ELLIPSOID, flat=True)
    ids = np.asarray(ids, dtype=np.uint64)
    return ids, ids[np.asarray(full, dtype=bool)]


def _centre_inside(lon: np.ndarray, lat: np.ndarray, parts) -> np.ndarray:
    """Even-odd point-in-polygon over every ring of every part.

    Even-odd rather than winding, because it gives the same answer as the signed
    sum over rings that the data's own publishers use. It also survives the
    pathological case: where an island is filed as a hole of a part whose shell is
    smaller than the hole, a point in the island is crossed by both the shell and
    the island ring, counts even, and comes out excluded -- which is what the
    published area says too.

    Edges are visited once each, and for every edge only the points whose latitude
    its span actually reaches are touched, found by binary search on the sorted
    latitudes. A ring of 178,098 points against 120,000 cells is then the length of
    the ring times a handful of points rather than the product of the two.

    Longitude is treated as a plain coordinate, so **a ring crossing the
    antimeridian is not handled**: the ray would cross it the wrong number of
    times and the cells inside would come out as owned by nobody. No ICES unit
    comes within a degree of 180, and neither do Natura 2000 or EUNIS, which is
    why this is a note rather than a split; a Pacific dataset would need the ring
    cut at the meridian first. The covering and interior sets do not share the
    problem, since healpix-geo handles the geometry itself.
    """
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    order = np.argsort(lat, kind="stable")
    slat, slon = lat[order], lon[order]
    crossings = np.zeros(slat.size, dtype=np.int64)

    for part in parts:
        for ring in part:
            v = np.asarray([(float(x), float(y)) for x, y, *_ in ring], dtype=float)
            if v.shape[0] < 3:
                continue
            x0, y0 = v[:-1, 0], v[:-1, 1]
            x1, y1 = v[1:, 0], v[1:, 1]
            keep = y0 != y1  # a horizontal edge is crossed by no upward ray
            x0, y0, x1, y1 = x0[keep], y0[keep], x1[keep], y1[keep]
            lo = np.minimum(y0, y1)
            hi = np.maximum(y0, y1)
            begin = np.searchsorted(slat, lo, side="left")
            end = np.searchsorted(slat, hi, side="left")
            for k in range(x0.size):
                a, b = begin[k], end[k]
                if a >= b:
                    continue
                y = slat[a:b]
                # Half-open in y, so a vertex shared by two edges is counted once.
                hit = (y0[k] > y) != (y1[k] > y)
                if not hit.any():
                    continue
                xint = x0[k] + (y - y0[k]) * (x1[k] - x0[k]) / (y1[k] - y0[k])
                crossings[a:b] += (hit & (slon[a:b] < xint)).astype(np.int64)

    out = np.empty(slat.size, dtype=bool)
    out[order] = (crossings % 2) == 1
    return out


def _rings_of(geom: dict):
    kind = (geom or {}).get("type")
    if kind == "Polygon":
        return [geom["coordinates"]]
    if kind == "MultiPolygon":
        return geom["coordinates"]
    raise ValueError(f"expected Polygon or MultiPolygon, got {kind!r}")


def _more_shells_than_holes(shells, holes) -> np.ndarray:
    """Cells in more of the ``shells`` sets than of the ``holes`` sets, sorted.

    Each set is one ring's cells, without repeats.
    """
    if not shells:
        return np.empty(0, dtype=np.uint64)
    cells, n_shells = np.unique(np.concatenate(shells), return_counts=True)
    if not holes:
        return cells
    holed, n = np.unique(np.concatenate(holes), return_counts=True)
    n_holes = np.zeros(cells.size, dtype=np.int64)
    _, i, j = np.intersect1d(cells, holed, assume_unique=True, return_indices=True)
    n_holes[i] = n[j]
    return cells[n_shells > n_holes]


def _geometry_cells(geom: dict, level: int):
    """(covering cells, wholly-inside cells) of a Polygon or MultiPolygon.

    Holes are subtracted over the whole geometry, not part by part, and the two
    sets use opposite rules. Both points were found by checking ICES's areas
    against the figures ICES publishes for them, and each was wrong in its own
    direction.

    *Across parts.* A hole need not live in the part its shell does. ICES area
    27.1.b arrives as 151 parts whose outer rings total 1,654,007 km2 and whose
    inner rings total 106,669 km2 -- Novaya Zemlya and Franz Josef Land are
    encoded as holes of parts whose own shells are 12 km2 in total, a hole far
    larger than the ring that nominally contains it. It is odd but it is legal,
    and ICES's own area is a signed sum over every ring, so the islands have to
    come off whatever part they are filed under. Subtracting per part left them
    in and made 27.1.b 3.2% too large.

    *Touched versus wholly inside.* A cell that a hole merely clips is still
    mostly water, so it belongs in the covering set; only a cell swallowed whole
    by a hole does not. Dropping every touched cell instead made the opposite
    error, because at level 10 a cell is 41 km2 and an islet of 0.5 km2 would
    take all of it: ICES area 27.3.d.29 has 9,654 holes in one part and came out
    at 29,267-36,442 km2 against a true 47,083.

    *Islands inside holes.* An island in a lake is a part of its own, lying in
    another part's hole. Dropping every cell a hole contains would drop the island
    too, so rings are counted rather than subtracted as sets: a point is in the
    site when more outer rings than holes contain it.

    So: a cell covers the site if more outer rings touch it than holes contain it,
    and lies wholly inside if more outer rings contain it than holes touch it.
    Touching is never rarer than containing, so the first count is at least the
    count at any point of the cell and the second at most, which puts the two
    bounds on the correct sides of the truth by construction.
    """
    parts = _rings_of(geom)

    shell_touch, shell_in, hole_touch, hole_in = [], [], [], []
    for part in parts:
        if not part:
            continue
        touch, inside = _ring_cells(part[0], level)
        shell_touch.append(touch)
        shell_in.append(inside)
        for ring in part[1:]:
            touch, inside = _ring_cells(ring, level)
            hole_touch.append(touch)
            hole_in.append(inside)

    covering = _more_shells_than_holes(shell_touch, hole_in)
    interior = _more_shells_than_holes(shell_in, hole_touch)
    # A cell cannot lie wholly inside the site without also covering it.
    interior = interior[np.isin(interior, covering)]

    # The third set: cells whose centre is inside. A point lies in exactly one of
    # a set of units that do not overlap, so this is the one set that gives each
    # cell a single owner without a tie-break. Only the cells between the two
    # bounds need testing -- a cell wholly inside has its centre inside, and one
    # outside the cover has it outside.
    from healpix_connector.conventions import ELLIPSOID as _ELL
    from healpix_geo import nested as _nested

    undecided = covering[~np.isin(covering, interior)]
    if undecided.size:
        lon, lat = _nested.healpix_to_lonlat(
            np.asarray(undecided, dtype="uint64"), np.uint8(level), ellipsoid=_ELL)
        lon = np.asarray(lon, dtype=float)
        # healpix_to_lonlat answers in [0, 360); GeoJSON is [-180, 180].
        lon = np.where(lon > 180.0, lon - 360.0, lon)
        inside = _centre_inside(lon, np.asarray(lat, dtype=float), parts)
        centre = np.union1d(interior, undecided[inside])
    else:
        centre = interior.copy()

    return covering, interior, centre


def _pick(props: dict, candidates, fallback: str) -> str:
    for k in candidates:
        v = props.get(k)
        if v not in (None, ""):
            return str(v)
    return fallback


@_was_depth
def from_geojson(source, level: int, *, id_field: str | None = None,
                 name_field: str | None = None) -> list[Site]:
    """Sites from GeoJSON: a FeatureCollection, a Feature, or a path to either.

    Coordinates are taken as lon/lat in WGS84, which is what GeoJSON requires.
    ``id_field`` and ``name_field`` default to the first of :data:`ID_FIELDS` and
    :data:`NAME_FIELDS` the feature actually carries, so Natura 2000's SITECODE
    and the WDPA's WDPAID are both picked up without being told.
    """
    if isinstance(source, (str, Path)):
        source = json.loads(Path(source).read_text())
    if source.get("type") == "Feature":
        features = [source]
    elif source.get("type") == "FeatureCollection":
        features = source.get("features") or []
    else:
        raise ValueError(f"expected a Feature or FeatureCollection, got {source.get('type')!r}")

    out = []
    for i, f in enumerate(features):
        props = f.get("properties") or {}
        ids, full, mid = _geometry_cells(f.get("geometry"), level)
        out.append(Site(
            site_id=str(props.get(id_field)) if id_field else _pick(props, ID_FIELDS, f"feature-{i}"),
            name=str(props.get(name_field)) if name_field else _pick(props, NAME_FIELDS, ""),
            level=int(level),
            cell_ids=np.unique(ids),
            interior=np.unique(full),
            centre=np.unique(mid),
            properties=dict(props),
        ))
    return out


@_was_depth
def from_vector(path, level: int, *, layer=None, bbox=None, where=None,
                id_field=None, name_field=None) -> list[Site]:
    """Sites from GeoPackage, Shapefile, FlatGeobuf or GeoParquet, via pyogrio.

    ``bbox`` is (lon_min, lat_min, lon_max, lat_max) and is pushed down to the
    driver, so a single site can be pulled from a Europe-wide file without
    reading it all. The geometry is reprojected to WGS84 if it is not already.
    """
    try:
        import pyogrio
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "from_vector needs pyogrio (GeoPackage, Shapefile, FlatGeobuf, GeoParquet). "
            "from_geojson needs nothing beyond the standard library."
        ) from exc

    info = pyogrio.read_info(path, layer=layer)
    kwargs = {"layer": layer, "bbox": bbox, "where": where}
    geo = pyogrio.read_dataframe(path, **{k: v for k, v in kwargs.items() if v is not None})
    if info.get("crs") and "4326" not in str(info["crs"]):
        geo = geo.to_crs("EPSG:4326")
    return from_geojson(json.loads(geo.to_json()), level,
                        id_field=id_field, name_field=name_field)


def cells_of(sites) -> np.ndarray:
    """The union of several sites' cells: one sorted, unique integer set."""
    if not sites:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate([s.cell_ids for s in sites]))


def tag_records(records: list[dict], sites, *, key: str = "sites") -> list[dict]:
    """Add to each record the ids of the sites whose cells contain it.

    Records must carry ``cell``, as a connector's ``to_cells`` leaves them. The
    test is an integer set membership, so a record is in a site or it is not;
    there is no distance threshold and nothing is snapped.
    """
    if not records:
        return []
    cells = np.array([r["cell"] for r in records], dtype=np.uint64)
    hits: list[list[str]] = [[] for _ in records]
    for s in sites:
        for i in np.flatnonzero(np.isin(cells, s.cell_ids)):
            hits[int(i)].append(s.site_id)
    return [{**r, key: h} for r, h in zip(records, hits)]
