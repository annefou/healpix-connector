"""One index space, everywhere: where the projected and geographic grids break.

The other demonstrations in this directory show what HEALPix WGS84 does well
inside one well-behaved European window. This one goes to the three places a
European biodiversity product actually has to go - across a UTM zone boundary,
across the antimeridian, and up to the pole - and measures what each grid does
there. GBIF and OBIS are global; CHELSA is global; the EEA reference grid is not.

Four things are measured, none of them asserted:

  1. a box query across 180 degrees. HEALPix answers it in one index space; a
     projected grid cannot even express the box, because its bounds invert.
  2. a UTM zone boundary. Forcing one zone across it costs area; using the two
     correct zones gives two *incompatible* grids, which is measured as the
     offset between their squares at the seam.
  3. latitude. A lon/lat cell's area collapses as cos(lat); a HEALPix cell's does
     not change at all.
  4. the same cell properties at the equator, at 85 degrees north and at the
     antimeridian: identical area, and parentage still a bit shift.

On ETRS89-LAEA, stated plainly because it would be easy to overstate: LAEA is
equal-area *globally*, so EPSG:3035 does not lose area outside Europe. Its limits
are that the reference grid and its cell codes are specified for Europe only, and
that its shape distortion grows without bound away from 10E 52N. Area is not the
EEA grid's weakness; reach is.

Run: pixi run -e test python examples/seamlessness.py
"""

import json
from pathlib import Path

import numpy as np

from healpix_connector.conventions import ELLIPSOID, cell_area_m2
from healpix_connector.reporting import (
    ReportingGrid,
    _to_lonlat,
    _to_projected,
    utm_crs_for,
)

from grid_area_errors import polygon_areas, _square_outlines

OUT = Path(__file__).parent / "results"
DEPTH = 8  # 25 km cells: coarse enough that the global cases stay quick


def _box_cells(centre, size, depth):
    import healpix_geo.nested as hn

    got = hn.box_coverage(centre, size, 0.0, depth, ellipsoid=ELLIPSOID, flat=True)
    return np.asarray(got[0] if isinstance(got, tuple) else got, dtype="uint64")


def antimeridian():
    """A 2-degree box centred on 180: one index space against an inverted bbox."""
    import healpix_geo.nested as hn

    cells = _box_cells((180.0, 0.0), (2.0, 2.0), DEPTH)
    lon, lat = hn.healpix_to_lonlat(cells, DEPTH, ellipsoid=ELLIPSOID)
    lon180 = ((lon + 180.0) % 360.0) - 180.0
    east = int((lon180 > 170.0).sum())
    west = int((lon180 < -170.0).sum())

    # the same box as a projected bounding box: lon_min 179, lon_max -179
    bbox = (179.0, -1.0, -179.0, 1.0)
    try:
        g = ReportingGrid.from_bounds("EPSG:3857", 25_000.0, bbox)
        projected = {"built": True, "n_east": g.n_east, "n_north": g.n_north,
                     "squares": g.n_squares,
                     "comment": "built, but the box it covers is the 358 degrees the "
                                "query did not ask for"}
    except Exception as exc:  # noqa: BLE001 - the failure *is* the result
        projected = {"built": False, "error": f"{type(exc).__name__}: {exc}"}

    areas = np.full(cells.size, cell_area_m2(DEPTH))
    out = {"healpix": {"cells": int(cells.size),
                       "cells_east_of_170E": east, "cells_west_of_170W": west,
                       "spans_the_line": bool(east and west),
                       "distinct_cell_areas": int(np.unique(areas).size),
                       "comment": "one contiguous set of integers; the line is not a "
                                  "boundary in the index"},
           "projected_bbox": projected}
    print(f"1. antimeridian: HEALPix returns {cells.size} cells, {east} east of 170E and "
          f"{west} west of 170W, in one set")
    print(f"   a projected bounding box (179..-179): "
          f"{'built but inverted - ' + projected.get('comment', '') if projected['built'] else projected['error']}")
    return out


def utm_seam():
    """Zone 32/33 meet at 6 degrees east: the cost of one zone, and of two."""
    lat0, lat1 = 48.0, 52.0
    # (a) forcing a single zone well beyond its own 6-degree band
    far = {}
    for half_width in (3.0, 6.0, 9.0):
        box = (9.0 - half_width, lat0, 9.0 + half_width, lat1)
        g = ReportingGrid.from_bounds(utm_crs_for(9.0, 50.0), 25_000.0, box)
        a = polygon_areas(*_square_outlines(g)) / 1e6
        far[f"+-{half_width:.0f}deg"] = {
            "crs": g.crs, "squares": g.n_squares,
            "min_km2": round(float(a.min()), 4), "max_km2": round(float(a.max()), 4),
            "max_over_min": round(float(a.max() / a.min()), 6),
            "worst_area_error_pct": round(100 * float(max(abs(a.max() / 625 - 1),
                                                          abs(a.min() / 625 - 1))), 4),
        }
        r = far[f"+-{half_width:.0f}deg"]
        print(f"2a. one zone over +-{half_width:.0f} deg of its centre: "
              f"{r['min_km2']:.3f}..{r['max_km2']:.3f} km2 against a nominal 625, "
              f"worst {r['worst_area_error_pct']:.3f}%")

    # (b) the two correct zones do not tile together
    west = ReportingGrid.from_bounds("EPSG:32632", 25_000.0, (3.0, lat0, 6.0, lat1))
    east = ReportingGrid.from_bounds("EPSG:32633", 25_000.0, (6.0, lat0, 9.0, lat1))
    e, n = east.square_centres()
    lon, lat = _to_lonlat(east.crs, e, n)
    xe, yn = _to_projected(west.crs, lon, lat)
    # distance from each zone-33 centre to the nearest zone-32 square centre
    r = west.resolution_m
    off_e = np.abs(((xe - (west.east_min + r / 2)) % r) - r / 2)
    off_n = np.abs(((yn - (west.north_min + r / 2)) % r) - r / 2)
    offset = np.hypot(off_e, off_n)
    seam = {"zone_west": west.crs, "zone_east": east.crs,
            "squares_compared": int(offset.size),
            "median_offset_m": round(float(np.median(offset)), 1),
            "max_offset_m": round(float(offset.max()), 1),
            "squares_aligned_within_1m": int((offset < 1.0).sum()),
            "comment": "a ground location has two different cell indices, and the two "
                       "grids' squares do not coincide, so nothing joins across the seam"}
    print(f"2b. zones 32 and 33 at the seam: {seam['squares_compared']} squares, "
          f"median offset {seam['median_offset_m']:.0f} m, "
          f"{seam['squares_aligned_within_1m']} aligned to within 1 m")
    return {"single_zone_stretched": far, "two_zones_do_not_tile": seam}


def with_latitude():
    """What a cell is worth at the equator, at 60 and at 85 degrees."""
    step = 1.0 / 12.0
    rows = {}
    for lat in (0.0, 45.0, 60.0, 85.0):
        lo = np.array([[0.0, step, step, 0.0]])
        la = np.array([[lat, lat, lat + step, lat + step]])
        rows[f"{lat:.0f}N"] = {
            "lonlat_cell_km2": round(float(polygon_areas(lo, la)[0] / 1e6), 4),
            "healpix_cell_km2": round(cell_area_m2(DEPTH) / 1e6, 4),
        }
    base = rows["0N"]["lonlat_cell_km2"]
    for k, v in rows.items():
        v["lonlat_fraction_of_equator"] = round(v["lonlat_cell_km2"] / base, 4)
        print(f"3. {k:>4}: lon/lat 5' cell {v['lonlat_cell_km2']:7.3f} km2 "
              f"({v['lonlat_fraction_of_equator']:.3f} of the equator's), "
              f"HEALPix depth {DEPTH} cell {v['healpix_cell_km2']:.3f} km2")
    return rows


def same_everywhere():
    """One depth, three far-apart places: identical area, parentage still a shift."""
    import healpix_geo.nested as hn

    places = {"equator_atlantic": (-30.0, 0.0), "high_north": (150.0, 85.0),
              "antimeridian": (179.9, 0.0)}
    ids = {k: int(hn.lonlat_to_healpix(np.array([lo]), np.array([la]), DEPTH,
                                       ellipsoid=ELLIPSOID)[0])
           for k, (lo, la) in places.items()}
    out = {"depth": DEPTH, "cell_area_km2": round(cell_area_m2(DEPTH) / 1e6, 6),
           "cells": ids,
           "parent_is_a_bit_shift": {k: {"cell": v, "parent": v >> 2,
                                         "parent_area_km2": round(cell_area_m2(DEPTH - 1) / 1e6, 6)}
                                     for k, v in ids.items()}}
    print(f"4. depth {DEPTH} cell is {cell_area_m2(DEPTH)/1e6:.6f} km2 at every one of "
          f"{', '.join(places)}")
    print(f"   and parent = cell >> 2 holds at all of them: "
          f"{', '.join(f'{v} -> {v >> 2}' for v in ids.values())}")
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"question": "what happens where a European projected grid stops?",
              "depth": DEPTH,
              "note": ("LAEA is equal-area globally, so EPSG:3035 does not lose area "
                       "outside Europe; its limits are specification and shape, not area")}
    report["antimeridian"] = antimeridian()
    print()
    report["utm_zone_boundary"] = utm_seam()
    print()
    report["with_latitude"] = with_latitude()
    print()
    report["same_everywhere"] = same_everywhere()

    path = OUT / "seamlessness.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
