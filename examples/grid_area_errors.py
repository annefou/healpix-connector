"""What error does the choice of grid itself introduce?

Separate from how a field is stored or resampled, a grid carries an error of its
own: if its cells are not of equal true area, then any count, density, sum or
mean taken over them is wrong unless every cell is weighted by its own area, and
nothing in the data says so. This measures that error for the grids a European
biodiversity product actually gets asked for.

Cell areas are computed on the **authalic sphere** of WGS84, which preserves area
exactly, so a cell's outline is densified, mapped to (lon, sin(authalic lat)) -
the Lambert cylindrical equal-area coordinates, in which area is the planar
shoelace - and integrated. Two independent checks keep the method honest:

  * a lon/lat cell has the closed form R^2 dlon (sin b2 - sin b1);
  * ETRS89-LAEA is exactly equal-area by construction, so its squares must all
    come out identical.

HEALPix is reported analytically, because equal area is its defining property
rather than an estimate: 12 * 4^depth cells partition the ellipsoid exactly.
The printed ratio of max to min cell area is therefore exactly 1 by construction,
and the polygon estimate is shown next to it as a check on the method.

Run: pixi run -e test python examples/grid_area_errors.py
"""

import json
from pathlib import Path

import numpy as np

from healpix_connector.conventions import ELLIPSOID
from healpix_connector.reporting import ReportingGrid, utm_crs_for, _to_lonlat

A = 6378137.0
INV_F = 298.257223563
F = 1.0 / INV_F
E2 = 2 * F - F * F
E = np.sqrt(E2)
OUT = Path(__file__).parent / "results"

# Two regions: the Celtic Sea window used elsewhere, and Europe, where a lon/lat
# grid's cells shrink most between its southern and northern edge.
REGIONS = {"celtic_sea": (-11.0, 48.0, -5.0, 52.0), "europe": (-25.0, 34.0, 45.0, 72.0)}
NOMINAL_M = 10_000.0


def _authalic_sin(lat_deg):
    """sin of the authalic latitude: the area coordinate of WGS84."""
    phi = np.radians(np.clip(np.asarray(lat_deg, dtype=float), -90.0, 90.0))
    s = np.sin(phi)
    # q(phi), the authalic function; the log term is written to stay finite at the poles
    q = (1 - E2) * (s / (1 - E2 * s * s) - (1 / (2 * E)) * np.log((1 - E * s) / (1 + E * s)))
    s1 = np.array(1.0)
    qp = (1 - E2) * (s1 / (1 - E2) - (1 / (2 * E)) * np.log((1 - E) / (1 + E)))
    return np.clip(q / qp, -1.0, 1.0)


def _authalic_radius():
    s1 = np.array(1.0)
    qp = (1 - E2) * (s1 / (1 - E2) - (1 / (2 * E)) * np.log((1 - E) / (1 + E)))
    return A * np.sqrt(float(qp) / 2.0)


R_AUTHALIC = _authalic_radius()


def polygon_areas(lon, lat):
    """True areas (m^2) of closed polygons given as (n, k) degree arrays."""
    lam = np.radians(np.asarray(lon, dtype=float))
    sb = _authalic_sin(lat)
    lam2 = np.concatenate([lam, lam[:, :1]], axis=1)
    sb2 = np.concatenate([sb, sb[:, :1]], axis=1)
    # planar shoelace in (lon, sin b), which is area-true on the authalic sphere
    terms = (lam2[:, 1:] - lam2[:, :-1]) * (sb2[:, 1:] + sb2[:, :-1]) / 2.0
    return np.abs(terms.sum(axis=1)) * R_AUTHALIC ** 2


def _square_outlines(grid, densify=12):
    """Each square's outline in lon/lat, with every edge densified."""
    r = grid.resolution_m
    j, i = np.divmod(np.arange(grid.n_squares), grid.n_east)
    e0 = grid.east_min + i * r
    n0 = grid.north_min + j * r
    t = np.linspace(0.0, 1.0, densify, endpoint=False)
    # anticlockwise: bottom, right, top, left
    de = np.concatenate([t, np.ones_like(t), 1.0 - t, np.zeros_like(t)])
    dn = np.concatenate([np.zeros_like(t), t, np.ones_like(t), 1.0 - t])
    east = e0[:, None] + de[None, :] * r
    north = n0[:, None] + dn[None, :] * r
    lon, lat = _to_lonlat(grid.crs, east.ravel(), north.ravel())
    return lon.reshape(east.shape), lat.reshape(east.shape)


def _lonlat_grid_areas(bbox, step_deg):
    """Closed-form areas of a lon/lat grid's cells: the method's reference case."""
    lon_min, lat_min, lon_max, lat_max = bbox
    edges = np.arange(lat_min, lat_max + step_deg / 2, step_deg)
    sb = _authalic_sin(edges)
    band = np.radians(step_deg) * np.diff(sb) * R_AUTHALIC ** 2
    n_lon = int(round((lon_max - lon_min) / step_deg))
    return np.repeat(band, n_lon), edges


def summarise(name, areas, note=""):
    a = np.asarray(areas, dtype=float)
    a = a[np.isfinite(a) & (a > 0)]
    km2 = a / 1e6
    out = {"cells": int(a.size),
           "min_km2": round(float(km2.min()), 4), "max_km2": round(float(km2.max()), 4),
           "mean_km2": round(float(km2.mean()), 4),
           "max_over_min": round(float(km2.max() / km2.min()), 6),
           "area_cv_pct": round(100 * float(km2.std() / km2.mean()), 4)}
    if note:
        out["note"] = note
    print(f"  {name:22s} {out['cells']:7d} cells  {out['min_km2']:9.3f}..{out['max_km2']:<9.3f} km2  "
          f"max/min {out['max_over_min']:9.6f}  CV {out['area_cv_pct']:7.4f}%")
    return out


def equal_area_assumption_error(areas, values=None):
    """How wrong is a regional mean that weights every cell the same?

    Returns the relative error of an unweighted mean against the area-weighted
    one, for a field that varies linearly with the cell's own area rank - a
    stand-in for any field correlated with latitude, which most climate and
    biodiversity fields are.
    """
    a = np.asarray(areas, dtype=float)
    a = a[np.isfinite(a) & (a > 0)]
    if values is None:
        order = np.argsort(np.argsort(a))
        values = order / max(1, order.max())
    unweighted = float(np.mean(values))
    weighted = float(np.sum(values * a) / np.sum(a))
    return {"unweighted_mean": round(unweighted, 6), "area_weighted_mean": round(weighted, 6),
            "relative_error_pct": round(100 * (unweighted - weighted) / max(abs(weighted), 1e-12), 4)}


def main():
    import healpix_geo.nested as hn

    OUT.mkdir(parents=True, exist_ok=True)
    print(f"WGS84 authalic radius {R_AUTHALIC:.3f} m "
          f"(published 6371007.181 m -> {abs(R_AUTHALIC - 6371007.181):.3f} m)")
    report = {"method": "authalic-sphere polygon integration on WGS84",
              "authalic_radius_m": round(R_AUTHALIC, 3),
              "nominal_resolution_m": NOMINAL_M, "regions": {}}

    for region, bbox in REGIONS.items():
        print(f"\n=== {region} {bbox} at ~{NOMINAL_M/1000:.0f} km ===")
        grids = {}

        # --- method check: closed form vs polygon integration, on a lon/lat grid
        step = 1.0 / 12.0  # 0.0833 deg, BMD's global CHELSA grid
        closed, edges = _lonlat_grid_areas(bbox, step)
        lat0, lat1 = edges[:-1], edges[1:]
        n_lon = int(round((bbox[2] - bbox[0]) / step))
        lo = np.stack([np.full_like(lat0, bbox[0]), np.full_like(lat0, bbox[0] + step),
                       np.full_like(lat0, bbox[0] + step), np.full_like(lat0, bbox[0])], axis=1)
        la = np.stack([lat0, lat0, lat1, lat1], axis=1)
        poly = polygon_areas(lo, la)
        err = float(np.max(np.abs(poly - closed[::n_lon]) / closed[::n_lon]))
        print(f"  method check: polygon vs closed form on lon/lat, max rel error {err:.3e}")
        report["regions"].setdefault(region, {})["method_check_rel_error"] = float(f"{err:.3e}")

        grids[f"lonlat_{step:.4f}deg"] = summarise(
            f"lon/lat {step*60:.0f}'", closed, "BMD's global CHELSA grid; not equal-area")

        # --- the projected reporting grids
        mid = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
        # A UTM grid is only meaningful inside its own 6-degree zone, so it is
        # measured over that band rather than over the whole region.
        zone_w = min(6.0, bbox[2] - bbox[0])
        utm_box = (mid[0] - zone_w / 2, bbox[1], mid[0] + zone_w / 2, bbox[3])
        built = {
            "eea_10km": (ReportingGrid.eea(NOMINAL_M, bbox), "EEA 10 km (3035)",
                         "ETRS89-LAEA: equal-area by construction"),
            "utm_10km": (ReportingGrid.from_bounds(utm_crs_for(*mid), NOMINAL_M, utm_box),
                         f"UTM 10 km ({utm_crs_for(*mid)[5:]})",
                         f"transverse Mercator, area scales as k^2; measured over its own "
                         f"zone {utm_box[0]:.1f}..{utm_box[2]:.1f} deg"),
            "webmercator_10km": (ReportingGrid.from_bounds("EPSG:3857", NOMINAL_M, bbox),
                                 "Web Mercator 10 km",
                                 "cautionary case: never for area statistics"),
        }
        areas_of = {}
        for key, (g, label, note) in built.items():
            areas_of[key] = polygon_areas(*_square_outlines(g))
            grids[key] = summarise(label, areas_of[key], note)

        # --- HEALPix WGS84
        total = 4 * np.pi * R_AUTHALIC ** 2
        for depth in (9, 10):
            n_cells = 12 * 4 ** depth
            exact = total / n_cells
            got = hn.box_coverage((mid[0], mid[1]),
                                  (bbox[2] - bbox[0], bbox[3] - bbox[1]), 0.0, depth,
                                  ellipsoid=ELLIPSOID, flat=True)
            ids = np.asarray(got[0] if isinstance(got, tuple) else got, dtype="uint64")
            vlon, vlat = hn.vertices(ids, depth, ellipsoid=ELLIPSOID)
            est = polygon_areas(vlon, vlat)
            grids[f"healpix_depth{depth}"] = {
                "cells": int(ids.size), "min_km2": round(exact / 1e6, 4),
                "max_km2": round(exact / 1e6, 4), "mean_km2": round(exact / 1e6, 4),
                "max_over_min": 1.0, "area_cv_pct": 0.0,
                "note": "equal-area by construction; 12*4^depth cells partition the ellipsoid",
                "four_vertex_polygon_check": {
                    "mean_km2": round(float(est.mean()) / 1e6, 4),
                    "bias_vs_exact_pct": round(100 * float(est.mean() / exact - 1), 3),
                    "comment": "a 4-corner polygon understates a curved cell; the exact value stands",
                },
            }
            print(f"  {'HEALPix depth ' + str(depth):22s} {ids.size:7d} cells  "
                  f"{exact/1e6:9.3f}..{exact/1e6:<9.3f} km2  max/min  1.000000  CV  0.0000%")

        # --- what the equal-area assumption costs on each grid
        print("  cost of treating cells as equal-area (latitude-correlated field):")
        costs = {}
        for key, areas in [("lonlat", closed)] + [(k, areas_of[k]) for k in built]:
            costs[key] = equal_area_assumption_error(areas)
            print(f"    {key:18s} relative error {costs[key]['relative_error_pct']:+8.4f}%")
        costs["healpix"] = {"relative_error_pct": 0.0,
                            "comment": "no weighting needed: the cells are already equal-area"}
        print(f"    {'healpix':18s} relative error  +0.0000%  (no weighting needed)")

        report["regions"][region].update({"bbox": list(bbox), "grids": grids,
                                          "equal_area_assumption_cost": costs})

    path = OUT / "grid_area_errors.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
