"""What do published records say about one Natura 2000 site?

    pixi run -e test python examples/natura2000_site_counts.py [records.pkl]

The site is DE8221341, "Bodensee Hinterland bei Ueberlingen": eight pieces of land
north of Lake Constance, 3.3 km2 in all. All GBIF records since 1980 in a box about
1 km wider than the site are read (about 3 minutes; give a file name to keep them)
and counted in the site, with the range that their stated uncertainties allow. The
upper end of that range covers these records only: an imprecise record published
farther away could also be in the site.

The same is then done for the 1 km and 10 km squares of the EEA grid that the site
touches, which is all that a cube stored on those squares could say about it. The
1 km squares lie within the box. The 10 km squares are larger than it, so GBIF is
asked for the number of records in each of them.

The boundary comes from the public site service of Biodiversity Meets Data (BMD),
which redistributes the Natura 2000 data of the European Environment Agency.
"""

import json
import pathlib
import pickle
import sys
import time
from datetime import date

import numpy as np
import requests

from healpix_connector import cube, sites
from healpix_connector.connectors import gbif
from healpix_connector.region import Region
from healpix_connector.reporting import ReportingGrid, _to_lonlat, _to_projected

SITE = "DE8221341"
BOUNDARY = f"https://dataspace.bmdproject.eu/sites/{SITE}/geojson"
BOX = (9.0852, 47.7306, 9.3024, 47.8467)
LEVEL = 20  # cells of about 6 m: at 25 m, the edge cells already hide 4 in 10 certain records
# annexes II and IV of the Habitats Directive, animals and plants one may expect in the region
PROTECTED = ["Bombina variegata", "Triturus cristatus", "Castor fiber", "Lacerta agilis", "Hyla arborea",
             "Myotis myotis", "Lucanus cervus", "Liparis loeselii", "Cypripedium calceolus", "Phengaris nausithous"]


def read_records():
    """Every record since 1980, by year, and by month where a year is too long for one search."""
    region, found = Region.from_bbox(*BOX), []
    for year in range(1980, 2027):
        try:
            found += gbif.search(region, filters={"year": str(year)}, pad_deg=0.0).records
        except gbif.TooManyRecords:
            for month in range(1, 13):
                found += gbif.search(region, filters={"year": str(year), "month": str(month)}, pad_deg=0.0).records
        time.sleep(0.3)
    return found


def squares_touched(site, size_m):
    """The grid, and the numbers of its squares that the site touches."""
    from healpix_geo import nested

    grid = ReportingGrid.eea(size_m, BOX)
    lon, lat = nested.healpix_to_lonlat(site.cell_ids, np.uint8(site.level), ellipsoid="WGS84")
    touched = np.unique(grid.index_of_projected(*_to_projected(grid.crs, np.asarray(lon), np.asarray(lat))))
    return grid, touched[touched >= 0]


def outlines(grid, squares, points=10):
    """Each square as longitudes and latitudes, anticlockwise, with extra points along its sides."""
    t = np.arange(points) / points
    one = np.ones(points)
    side_e, side_n = np.r_[t, one, 1 - t, 0 * one], np.r_[0 * one, t, one, 1 - t]
    for k in squares:
        e = grid.east_min + (k % grid.n_east + side_e) * grid.resolution_m
        n = grid.north_min + (k // grid.n_east + side_n) * grid.resolution_m
        lon, lat = _to_lonlat(grid.crs, e, n)
        yield np.r_[lon, lon[0]], np.r_[lat, lat[0]]


def in_the_box(grid, squares):
    """Whether the box that was read holds these squares completely."""
    west, south, east, north = BOX
    return all(lon.min() >= west and lon.max() <= east and lat.min() >= south and lat.max() <= north
               for lon, lat in outlines(grid, squares))


def ask_gbif(grid, squares):
    """The number of records in the squares, from GBIF, without reading them."""
    total = 0
    for lon, lat in outlines(grid, squares):
        ring = ",".join(f"{a:.6f} {b:.6f}" for a, b in zip(lon, lat, strict=True))
        answer = gbif._get(requests.Session(), f"{gbif.API}/occurrence/search", {
            "geometry": f"POLYGON(({ring}))", "hasCoordinate": "true", "checklistKey": gbif.COL_XR,
            "year": "1980,2026", "limit": 0})
        total += answer["count"]
    return total


def in_squares(c, site, size_m):
    """Records in the EEA squares that the site touches, and how much of them is the site."""
    grid, squares = squares_touched(site, size_m)
    if in_the_box(grid, squares):
        t = c.on_grid(grid, uncertainty=False)
        records, counted = int(t.loc[t["square"].isin(squares), "n"].sum()), "from the records read"
    else:
        records, counted = ask_gbif(grid, squares), "by GBIF, on " + date.today().isoformat()
    area = len(squares) * size_m**2 / 1e6
    return {"squares": len(squares), "area_km2": area, "site_share_of_area": round(site.area_km2 / area, 4),
            "records": records, "counted": counted}


def main(keep=None):
    if keep and pathlib.Path(keep).exists():
        records = pickle.loads(pathlib.Path(keep).read_bytes())
        records = records[0] if isinstance(records, tuple) else records
        read_on = date.fromtimestamp(pathlib.Path(keep).stat().st_mtime).isoformat()
    else:
        records, read_on = read_records(), date.today().isoformat()
        if keep:
            pathlib.Path(keep).write_bytes(pickle.dumps(records))
    boundary = requests.get(BOUNDARY, timeout=60, headers={"User-Agent": "healpix-connector"})
    boundary.raise_for_status()
    site = sites.from_geojson(boundary.json(), LEVEL)[0]
    c = cube.build(records)
    t = c.in_site(site)
    counts = ["n", "n_certain", "n_possible", "n_unknown"]
    protected = {}
    for name in PROTECTED:
        rows = t[t["taxon_name"].str.startswith(name)]
        if len(rows):
            protected[name] = {k: int(v) for k, v in rows[counts].sum().items()}
    out = {
        "site": {"id": site.site_id, "name": site.name, "area_km2": round(site.area_km2, 3), "level": LEVEL,
                 "boundary": BOUNDARY},
        "records_read": len(records), "retrieved": read_on, "years": [1980, 2026],
        "in_the_site": {k: int(v) for k, v in t[counts].sum().items()},
        "taxa": {"published_inside": int(t.loc[t["n"] > 0, "taxon_id"].nunique()),
                 "certainly_inside": int(t.loc[t["n_certain"] > 0, "taxon_id"].nunique()),
                 "possibly_inside": int(t["taxon_id"].nunique())},
        "protected_species": protected,
        "eea_1km": in_squares(c, site, 1000.0), "eea_10km": in_squares(c, site, 10_000.0),
    }
    path = pathlib.Path(__file__).parent / "results" / "natura2000_site_counts.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(path.read_text())


if __name__ == "__main__":
    main(*sys.argv[1:2])
