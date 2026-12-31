"""Is a cell's step to its neighbour the same length in every direction?

Area fidelity is settled: `grid_area_errors.py` shows HEALPix and the EEA grid are
exactly equal-area and a lon/lat grid is not. That governs operations which use a
cell as a *container* -- counting, aggregating, joining by id.

This asks a different question, the one that governs operations which use a cell as
a *node in a graph*: least-cost path, dispersal kernels, diffusion, connectivity
indices. Those weight by the distance between cell centres, so what matters is
whether that distance is the same in every direction. Where it is not, a model that
assumes a uniform step carries a directional bias.

The comparison is against a regular lon/lat grid because that is the grid the data
actually arrives on -- CHELSA, Climate DT, c-squares, almost every environmental
product. It is the alternative a user of this library is choosing against.

What to expect, and the second point is the one that matters:

- HEALPix is *exactly* isotropic in the equatorial belt (|lat| < 41.81 deg), where
  its cells are true quadrilaterals, and departs from it in the polar caps.
- The departure does not shrink with level. It is a property of the projection, not
  a discretisation error, so refining the grid does not remove it. It is, however,
  *bounded*: about 1.85 at worst, anywhere on Earth, at any level.
- A lon/lat grid is unbounded. Its meridional and zonal steps diverge as cos(lat),
  reaching 11.5 at 85 deg and growing without limit toward the pole.

So HEALPix trades exact isotropy below 41.8 deg for a bounded departure above it,
against a grid whose departure has no bound at all. Either way, a model that weights
its edges by the distance `healpix_geo` reports, rather than assuming a uniform step,
carries no directional bias from the grid.

Hexagonal systems do better still on this one criterion: H3 measures about 1.04 at
every latitude, because a hexagon's six neighbours are near-equidistant by
construction. That is a real advantage and it is not disputed here. Measuring it
needs an H3 dependency this library has no other use for, so the three-way
comparison belongs to the replication study of Bousquin (2021), "Discrete Global
Grid Systems as scalable geospatial frameworks for characterizing coastal
environments" (doi:10.1016/j.envsoft.2021.105210), which raised the question by
comparing dggridR and H3 over Tampa Bay without HEALPix among them.

What hexagons give up in exchange is measured in `hierarchy_exactness.py`. They are
not congruent between scales, so Bousquin reports "14.375% of the area of a parent
scale unit is non-congruent with units of a child", and truncating the index moved
5% of Tampa Bay's assignments relative to re-indexing the coordinates. HEALPix
NESTED pays none of it: four children exactly partition their parent, so
`parent = cell >> 2` is both the cheap path and the exact one.

Reported per cell as the spread, max/min over the cell's edge neighbours. 1.0 is
isotropic. Cell areas are matched across the two grids so the comparison is fair.

Run: pixi run -e test python examples/grid_adjacency.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import healpix_geo.nested as hn
from healpix_connector.conventions import ELLIPSOID, cell_area_m2
from healpix_connector.conventions import _AUTHALIC_RADIUS_M as R

LATITUDES = (0.0, 15.0, 30.0, 41.0, 45.0, 55.0, 60.0, 70.0, 75.0, 85.0)
HEALPIX_LEVEL = 10
LON_SAMPLES = np.arange(-180.0, 180.0, 0.37)


def geodesic_m(lon1, lat1, lon2, lat2):
    """Great-circle distance on the authalic sphere, which is the sphere whose area
    matches WGS84 -- the same one `conventions.cell_area_m2` integrates on."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    c = np.sin(p1) * np.sin(p2) + np.cos(p1) * np.cos(p2) * np.cos(dl)
    return R * np.arccos(np.clip(c, -1.0, 1.0))


def healpix_spread(lat, level):
    """Spread over the four edge-sharing neighbours."""
    d8 = np.uint8(level)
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


def lonlat_spread(lat, step_deg):
    """Spread over the four cardinal neighbours of a regular lon/lat cell. One value
    per latitude: it depends on latitude alone, not on longitude."""
    ns = geodesic_m(0.0, lat, 0.0, lat + step_deg)
    ew = geodesic_m(0.0, lat, step_deg, lat)
    pair = np.array([ns, ew])
    return np.array([pair.max() / pair.min()])


def main() -> None:
    hp_area_km2 = cell_area_m2(HEALPIX_LEVEL) / 1e6
    # Match areas: the lon/lat step whose equatorial cell has the same area.
    step_deg = float(np.degrees(np.sqrt(hp_area_km2 * 1e6) / R))

    print(f"HEALPix level {HEALPIX_LEVEL}: {hp_area_km2:.3f} km2 per cell")
    print(f"lon/lat step {step_deg:.4f} deg: {hp_area_km2:.3f} km2 at the equator\n")

    print("Spread of neighbour distance, max/min per cell. 1.0 is isotropic.\n")
    print(f"{'lat':>5} | {'HEALPix d10':>22} | {'lon/lat':>8}")
    print(f"{'':>5} | {'median':>8}{'p99':>7}{'max':>7} | {'':>8}")
    print("-" * 44)

    report: dict = {
        "healpix_level": HEALPIX_LEVEL,
        "lonlat_step_deg": round(step_deg, 6),
        "cell_area_km2": {
            "healpix": round(hp_area_km2, 4),
            "lonlat_equatorial": round(hp_area_km2, 4),
        },
        "h3_note": (
            "H3 measures about 1.04 at every latitude, better than both grids here. "
            "Measuring it needs an H3 dependency this library has no other use for, "
            "so the three-way comparison lives in the Bousquin (2021) replication "
            "study rather than in healpix-connector."
        ),
        "by_latitude": {},
    }
    for lat in LATITUDES:
        hp, ll = healpix_spread(lat, HEALPIX_LEVEL), lonlat_spread(lat, step_deg)
        print(
            f"{lat:>5.0f} | {np.median(hp):>8.3f}{np.percentile(hp, 99):>7.3f}{hp.max():>7.3f}"
            f" | {ll[0]:>8.3f}"
        )
        report["by_latitude"][f"{lat:g}"] = {
            "healpix": {"median": round(float(np.median(hp)), 4), "max": round(float(hp.max()), 4)},
            "lonlat": round(float(ll[0]), 4),
        }

    path = Path(__file__).parent / "results" / "grid_adjacency.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
