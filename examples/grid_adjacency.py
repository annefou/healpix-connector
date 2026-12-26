"""Is a cell's step to its neighbour the same length in every direction?

Area fidelity is settled: `grid_area_errors.py` shows HEALPix and the EEA grid are
exactly equal-area and a lon/lat grid is not. That governs operations which use a
cell as a *container* -- counting, aggregating, joining by id.

This asks a different question, the one that governs operations which use a cell as
a *node in a graph*: least-cost path, dispersal kernels, diffusion, connectivity
indices. Those weight by the distance between cell centres, so what matters is
whether that distance is the same in every direction. Where it is not, a model that
assumes a uniform step carries a directional bias.

It is the third comparison criterion of Bousquin (2021), "Discrete Global Grid
Systems as scalable geospatial frameworks for characterizing coastal environments"
(doi:10.1016/j.envsoft.2021.105210), which compared dggridR and H3 over Tampa Bay and
found H3 better at "identifying neighbors and moving between scales". HEALPix was not
among the systems compared. This is the measurement that comparison is missing.

Bousquin also quantifies what H3's cheap index-based scaling costs, and it is not
free: because aperture-7 hexagons are not congruent between scales, "14.375% of the
area of a parent scale unit is non-congruent with units of a child", and truncating
the index moved 5% of Tampa Bay's assignments relative to re-indexing the coordinates.
dggridR's aperture-4 is worse, about 43% of child area outside the parent, which is
why he rules index-based scaling out for it entirely. His remedy is to re-index from
coordinates at each scale, which is the expensive path.

HEALPix NESTED has no such cost: four children exactly partition their parent, so
`parent = cell >> 2` is both the cheap path and the exact one -- see
`hierarchy_exactness.py`, which measures the roll-up at about 300x cheaper than
rebuilding and agreeing to 2.3e-13.

Reported per cell as the spread, max/min over the cell's edge neighbours. 1.0 is
isotropic. Cell areas are matched across the three grids so the comparison is fair.

Run: pixi run -e gridcompare python examples/grid_adjacency.py
"""

from __future__ import annotations

import json
from pathlib import Path

import h3
import numpy as np

import healpix_geo.nested as hn
from healpix_connector.conventions import ELLIPSOID, cell_area_m2
from healpix_connector.conventions import _AUTHALIC_RADIUS_M as R

LATITUDES = (0.0, 15.0, 30.0, 41.0, 45.0, 55.0, 60.0, 70.0, 75.0, 85.0)
HEALPIX_DEPTH = 10
LON_SAMPLES = np.arange(-180.0, 180.0, 0.37)


def geodesic_m(lon1, lat1, lon2, lat2):
    """Great-circle distance on the authalic sphere, which is the sphere whose area
    matches WGS84 -- the same one `conventions.cell_area_m2` integrates on."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return R * np.arccos(np.clip(c, -1.0, 1.0))


def healpix_spread(lat, depth):
    """Spread over the four edge-sharing neighbours."""
    d8 = np.uint8(depth)
    lons = LON_SAMPLES
    cells = np.unique(
        np.asarray(
            hn.lonlat_to_healpix(lons, np.full_like(lons, lat), d8, ellipsoid=ELLIPSOID),
            dtype="uint64",
        )
    )
    lo0, la0 = (np.asarray(a, float) for a in hn.healpix_to_lonlat(cells, d8, ellipsoid=ELLIPSOID))
    nb = np.asarray(hn.neighbours(cells, d8, connectivity="edge"))
    keep = (nb >= 0).all(axis=1)
    lo0, la0, nb = lo0[keep], la0[keep], nb[keep]
    lo1, la1 = (
        np.asarray(a, float).reshape(nb.shape)
        for a in hn.healpix_to_lonlat(nb.ravel().astype("uint64"), d8, ellipsoid=ELLIPSOID)
    )
    d = geodesic_m(lo0[:, None], la0[:, None], lo1, la1)
    return d.max(axis=1) / d.min(axis=1)


def h3_spread(lat, res):
    """Spread over the ring-1 neighbours. H3's 12 pentagons have five, not six;
    they are kept, since excluding them would flatter the grid."""
    out = []
    for lon in LON_SAMPLES[::3]:
        cell = h3.latlng_to_cell(lat, float(lon), res)
        la0, lo0 = h3.cell_to_latlng(cell)
        ring = [c for c in h3.grid_disk(cell, 1) if c != cell]
        pts = np.array([h3.cell_to_latlng(c) for c in ring])
        d = geodesic_m(lo0, la0, pts[:, 1], pts[:, 0])
        out.append(d.max() / d.min())
    return np.array(out)


def lonlat_spread(lat, step_deg):
    """Spread over the four cardinal neighbours of a regular lon/lat cell. One value
    per latitude: it depends on latitude alone, not on longitude."""
    ns = geodesic_m(0.0, lat, 0.0, lat + step_deg)
    ew = geodesic_m(0.0, lat, step_deg, lat)
    pair = np.array([ns, ew])
    return np.array([pair.max() / pair.min()])


def main() -> None:
    hp_area_km2 = cell_area_m2(HEALPIX_DEPTH) / 1e6
    # Match areas: pick the H3 resolution closest in average cell area, and the
    # lon/lat step whose equatorial cell has the same area.
    res = min(range(16), key=lambda r: abs(h3.average_hexagon_area(r, unit="km^2") - hp_area_km2))
    h3_area_km2 = h3.average_hexagon_area(res, unit="km^2")
    step_deg = float(np.degrees(np.sqrt(hp_area_km2 * 1e6) / R))

    print(f"HEALPix depth {HEALPIX_DEPTH}: {hp_area_km2:.3f} km2 per cell")
    print(f"H3 resolution {res}:  {h3_area_km2:.3f} km2 per cell (closest match)")
    print(f"lon/lat step {step_deg:.4f} deg: {hp_area_km2:.3f} km2 at the equator\n")

    print("Spread of neighbour distance, max/min per cell. 1.0 is isotropic.\n")
    print(f"{'lat':>5} | {'HEALPix d10':>22} | {'H3 r' + str(res):>22} | {'lon/lat':>8}")
    print(f"{'':>5} | {'median':>8}{'p99':>7}{'max':>7} | {'median':>8}{'p99':>7}{'max':>7} | {'':>8}")
    print("-" * 70)

    report: dict = {
        "healpix_depth": HEALPIX_DEPTH,
        "h3_resolution": res,
        "lonlat_step_deg": round(step_deg, 6),
        "cell_area_km2": {
            "healpix": round(hp_area_km2, 4),
            "h3": round(h3_area_km2, 4),
            "lonlat_equatorial": round(hp_area_km2, 4),
        },
        "by_latitude": {},
    }
    for lat in LATITUDES:
        hp, h3s, ll = healpix_spread(lat, HEALPIX_DEPTH), h3_spread(lat, res), lonlat_spread(lat, step_deg)
        print(
            f"{lat:>5.0f} | {np.median(hp):>8.3f}{np.percentile(hp, 99):>7.3f}{hp.max():>7.3f}"
            f" | {np.median(h3s):>8.3f}{np.percentile(h3s, 99):>7.3f}{h3s.max():>7.3f}"
            f" | {ll[0]:>8.3f}"
        )
        report["by_latitude"][f"{lat:g}"] = {
            "healpix": {"median": round(float(np.median(hp)), 4), "max": round(float(hp.max()), 4)},
            "h3": {"median": round(float(np.median(h3s)), 4), "max": round(float(h3s.max()), 4)},
            "lonlat": round(float(ll[0]), 4),
        }

    path = Path(__file__).parent / "results" / "grid_adjacency.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
