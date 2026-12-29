"""Protected sites and other named areas, as sets of HEALPix cells.

A site - a Natura 2000 SAC or SPA, a marine protected area, a biogeographical
region - arrives as a polygon. Once it is a set of cell ids it stops being
geometry: "which records are in this site" becomes an integer set test,
"these two sites together" a union, "the part of this site in that one" an
intersection. None of it needs a projection, and all of it composes.

Area is *bounded*, not guessed. ``polygon_coverage`` reports which of the
covering cells lie entirely inside the boundary, so a site's true area is known
to be between the interior cells' area and all the covering cells' area. The gap
is the boundary, and it narrows with depth. That is an honest answer where a
single number would not be, and because HEALPix cells are equal area the bounds
are directly comparable from Iberia to Lapland with no projection anywhere.

Holes are handled as a set difference, which is what they are: a cell belongs to
the site if the outer ring covers it and no inner ring touches it.

Readers: ``from_geojson`` needs nothing beyond the standard library, so it works
on anything that can emit GeoJSON. ``from_vector`` reads GeoPackage, Shapefile,
FlatGeobuf or GeoParquet through pyogrio, which is an optional dependency.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from healpix_connector.conventions import ELLIPSOID, cell_area_m2
from healpix_connector.region import Region

# Identifier fields seen on protected-area data, most specific first. Natura 2000
# publishes SITECODE; the World Database on Protected Areas publishes WDPAID.
ID_FIELDS = ("SITECODE", "sitecode", "site_code", "SITE_CODE", "WDPAID", "wdpaid",
             "WDPA_PID", "id", "ID")
NAME_FIELDS = ("SITENAME", "sitename", "site_name", "SITE_NAME", "NAME", "name")


@dataclass(frozen=True)
class Site:
    """One named area and the cells it covers at ``depth``."""

    site_id: str
    name: str
    depth: int
    cell_ids: np.ndarray = field(compare=False)  # uint64, sorted, unique
    interior: np.ndarray = field(compare=False)  # the subset wholly inside the boundary
    properties: dict = field(default_factory=dict, compare=False)

    @property
    def n_cells(self) -> int:
        return int(self.cell_ids.size)

    def area_bounds_km2(self) -> tuple[float, float]:
        """(lower, upper) bounds on the site's true area, in km2.

        Lower: the cells wholly inside the boundary. Upper: every cell the
        boundary touches. The true area lies between them; the width of the
        interval is the boundary's own extent and shrinks as ``depth`` rises.
        """
        a = cell_area_m2(self.depth) / 1e6
        return float(self.interior.size * a), float(self.cell_ids.size * a)

    @property
    def area_km2(self) -> float:
        """Midpoint of :meth:`area_bounds_km2`; use the bounds when it matters."""
        lo, hi = self.area_bounds_km2()
        return (lo + hi) / 2

    def region(self) -> Region:
        return Region.from_cells(self.cell_ids, self.depth)

    def contains_cells(self, cells, *, interior_only: bool = False) -> np.ndarray:
        """Boolean mask of which ``cells`` belong to this site: an integer set test."""
        target = self.interior if interior_only else self.cell_ids
        return np.isin(np.asarray(cells, dtype=np.uint64), target)


def _ring_cells(ring, depth: int):
    """(covering cells, wholly-inside cells) of one closed ring."""
    from healpix_geo import nested

    v = np.asarray([(float(x), float(y)) for x, y in ring], dtype=float)
    if v.shape[0] > 1 and np.array_equal(v[0], v[-1]):
        v = v[:-1]
    if v.shape[0] < 3:
        raise ValueError("a ring needs at least 3 distinct vertices")
    ids, _, full = nested.polygon_coverage(v, depth, ellipsoid=ELLIPSOID, flat=True)
    ids = np.asarray(ids, dtype=np.uint64)
    return ids, ids[np.asarray(full, dtype=bool)]


def _geometry_cells(geom: dict, depth: int):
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
    error, because at depth 10 a cell is 41 km2 and an islet of 0.5 km2 would
    take all of it: ICES area 27.3.d.29 has 9,654 holes in one part and came out
    at 29,267-36,442 km2 against a true 47,083.

    So: a cell covers the site if an outer ring touches it and no hole contains
    it, and lies wholly inside if an outer ring contains it and no hole touches
    it. The two bounds stay on the correct sides of the truth by construction.
    """
    kind = (geom or {}).get("type")
    if kind == "Polygon":
        parts = [geom["coordinates"]]
    elif kind == "MultiPolygon":
        parts = geom["coordinates"]
    else:
        raise ValueError(f"expected Polygon or MultiPolygon, got {kind!r}")

    shell_touch, shell_in, hole_touch, hole_in = [], [], [], []
    for part in parts:
        if not part:
            continue
        touch, inside = _ring_cells(part[0], depth)
        shell_touch.append(touch)
        shell_in.append(inside)
        for ring in part[1:]:
            touch, inside = _ring_cells(ring, depth)
            hole_touch.append(touch)
            hole_in.append(inside)

    def _union(chunks):
        return (np.unique(np.concatenate(chunks)) if chunks
                else np.empty(0, dtype=np.uint64))

    outer_touch, outer_in = _union(shell_touch), _union(shell_in)
    holed_touch, holed_in = _union(hole_touch), _union(hole_in)

    covering = outer_touch[~np.isin(outer_touch, holed_in)]
    interior = outer_in[~np.isin(outer_in, holed_touch)]
    # A cell cannot lie wholly inside the site without also covering it.
    interior = interior[np.isin(interior, covering)]
    return covering, interior


def _pick(props: dict, candidates, fallback: str) -> str:
    for k in candidates:
        v = props.get(k)
        if v not in (None, ""):
            return str(v)
    return fallback


def from_geojson(source, depth: int, *, id_field: str | None = None,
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
        ids, full = _geometry_cells(f.get("geometry"), depth)
        out.append(Site(
            site_id=str(props.get(id_field)) if id_field else _pick(props, ID_FIELDS, f"feature-{i}"),
            name=str(props.get(name_field)) if name_field else _pick(props, NAME_FIELDS, ""),
            depth=int(depth),
            cell_ids=np.unique(ids),
            interior=np.unique(full),
            properties=dict(props),
        ))
    return out


def from_vector(path, depth: int, *, layer=None, bbox=None, where=None,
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
    return from_geojson(json.loads(geo.to_json()), depth,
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
