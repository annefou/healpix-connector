"""EMODnet Human Activities fishing intensity, as HEALPix cells.

ICES produces these layers yearly from VMS and logbook data; Cogea harmonises
them into EMODnet's schema. The raw VMS is restricted to data calls, but the
derived product is not, exactly as the ICES data policy says it should be:

    No limitations on public access
    Creative Commons CC-BY 4.0

so a derivative may be redistributed with attribution. The required wording is
in :data:`ATTRIBUTION`.

**The reason to convert them.** The product is published on *c-squares*, boxes of
0.05 degree, and the quantity is ``mw_fshn``: average MW fishing hours **per
c-square**. A c-square is not a unit of area, so over the ICES area a published
intensity is latitude-biased by roughly the same factor as the statistical
rectangles. Dividing by each box's true area turns a per-cell figure into a
density, and binning that density onto equal-area cells keeps it one.

Each feature already carries ``stat_rc`` and ``ecoregn``, so the comparison
across c-square, ICES statistical rectangle and ICES ecoregion needs no geometry
work: the three keys arrive together on every row.

Service: ``ows.emodnet-humanactivities.eu/wfs``, WFS 2.0, GeoJSON, no token.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from dataclasses import dataclass, field

import numpy as np

from healpix_connector.binning import bin_to_cells, needed_oversample
from healpix_connector.conventions import box_area_m2, _was_depth

WFS = "https://ows.emodnet-humanactivities.eu/wfs"

ATTRIBUTION = (
    "This data was downloaded from the EMODnet Portal "
    "(https://emodnet.ec.europa.eu/en/). The data originator is Cogea Srl. "
    "The fishing intensity layers are produced yearly by ICES from VMS and "
    "logbook data. Licensed CC-BY 4.0."
)

# The gear-specific intensity layers, by the name EMODnet gives the gear.
GEARS = {
    "bottom otter trawls": "fishingbottomottertrawls",
    "beam trawls": "fishingbeamtrawls",
    "dredges": "fishingdredges",
    "bottom seines": "fishingbottomseines",
    "pelagic": "fishingpelagic",
    "static gears": "fishingstaticgears",
}

# Seabed pressure, the MSFD indicator: swept area ratio rather than fishing hours.
SWEPT_AREA = {"surface": "fishingsurface", "subsurface": "fishingsubsurface"}

# The c-square side of these products, in degrees.
C_SQUARE_DEG = 0.05

# The value field: average MW fishing hours per c-square.
VALUE_FIELD = "mw_fshn"


@dataclass(frozen=True)
class Intensity:
    """Fishing intensity read from one layer, one year.

    ``value`` is the published per-c-square figure and ``density`` the same
    divided by each box's true area, which is the figure that can be compared
    between latitudes. Both are kept so the difference can be measured rather
    than asserted.
    """

    gear: str
    year: str
    averaged_over: str
    lon: np.ndarray = field(compare=False)
    lat: np.ndarray = field(compare=False)
    value: np.ndarray = field(compare=False)
    density: np.ndarray = field(compare=False)
    box_area_km2: np.ndarray = field(compare=False)
    rectangle: np.ndarray = field(compare=False)
    ecoregion: np.ndarray = field(compare=False)

    @property
    def n(self) -> int:
        """Number of c-squares read."""
        return self.lon.size


def _request(layer: str, bbox: tuple[float, float, float, float]) -> dict:
    """GeoJSON for a layer over ``bbox`` = (lon_min, lat_min, lon_max, lat_max)."""
    lon0, lat0, lon1, lat1 = bbox
    query = urllib.parse.urlencode({
        "service": "WFS",
        "version": "2.0.0",
        "request": "GetFeature",
        "typeName": f"emodnet:{layer}",
        "outputFormat": "application/json",
        "srsName": "EPSG:4326",
        # the urn CRS puts the axes in latitude, longitude order
        "bbox": f"{lat0},{lon0},{lat1},{lon1},urn:ogc:def:crs:EPSG::4326",
    })
    request = urllib.request.Request(
        f"{WFS}?{query}",
        headers={"User-Agent": "healpix-connector (research data client)"},
    )
    with urllib.request.urlopen(request, timeout=180) as fh:
        return json.load(fh)


def read(
    gear: str,
    bbox: tuple[float, float, float, float],
    *,
    year: str | None = None,
    document: dict | None = None,
) -> Intensity:
    """Fishing intensity for one gear over ``bbox``, for a single year.

    A layer holds several ``fo_year`` values, each averaging a different window
    of input years, so mixing them would average incomparable things. With no
    ``year`` the most recent present is taken, and the window it averages is
    reported as ``averaged_over``.

    ``document`` takes an already-fetched GeoJSON document instead of calling the
    service, which is what the tests use.
    """
    layer = GEARS.get(gear.lower()) or SWEPT_AREA.get(gear.lower())
    if layer is None:
        raise ValueError(
            f"unknown gear {gear!r}; known: "
            f"{sorted(GEARS) + sorted(SWEPT_AREA)}"
        )
    doc = document if document is not None else _request(layer, bbox)
    features = doc.get("features") or []
    if not features:
        raise ValueError(f"no {gear} features in {bbox}")

    years = sorted({f["properties"]["fo_year"] for f in features})
    chosen = year or years[-1]
    if chosen not in years:
        raise ValueError(f"year {chosen} not in this layer; present: {years}")
    rows = [f for f in features if f["properties"]["fo_year"] == chosen]

    windows = {r["properties"].get("avgyears") for r in rows}
    if len(windows) != 1:
        raise ValueError(f"year {chosen} mixes averaging windows {sorted(windows)}")

    lon = np.array([r["properties"]["lon"] for r in rows], dtype=float)
    lat = np.array([r["properties"]["lat"] for r in rows], dtype=float)
    value = np.array([r["properties"][VALUE_FIELD] for r in rows], dtype=float)
    half = C_SQUARE_DEG / 2.0
    area = np.array(
        [box_area_m2(x - half, y - half, x + half, y + half) / 1e6
         for x, y in zip(lon, lat)],
        dtype=float,
    )
    return Intensity(
        gear=gear,
        year=chosen,
        averaged_over=windows.pop(),
        lon=lon,
        lat=lat,
        value=value,
        density=value / area,
        box_area_km2=area,
        rectangle=np.array([r["properties"]["stat_rc"] for r in rows], dtype="<U8"),
        ecoregion=np.array([r["properties"]["ecoregn"] for r in rows], dtype="<U40"),
    )


def _grid(intensity: Intensity, values: np.ndarray):
    """The sparse c-squares laid back onto their regular lon/lat lattice.

    The product covers only the squares that hold effort, so the rest of the
    lattice is NaN: a square with no fishing and a square outside the product are
    not distinguished by the service, and inventing a zero for either would
    report absence the data does not state.
    """
    lon_axis = np.arange(
        intensity.lon.min(),
        intensity.lon.max() + C_SQUARE_DEG / 2,
        C_SQUARE_DEG,
    )
    lat_axis = np.arange(
        intensity.lat.max(),
        intensity.lat.min() - C_SQUARE_DEG / 2,
        -C_SQUARE_DEG,
    )
    grid = np.full((lat_axis.size, lon_axis.size), np.nan)
    j = np.rint((intensity.lon - lon_axis[0]) / C_SQUARE_DEG).astype(int)
    i = np.rint((lat_axis[0] - intensity.lat) / C_SQUARE_DEG).astype(int)
    inside = (i >= 0) & (i < lat_axis.size) & (j >= 0) & (j < lon_axis.size)
    grid[i[inside], j[inside]] = values[inside]
    return grid, lon_axis, lat_axis


@_was_depth
def to_cells(intensity: Intensity, level: int, *, oversample: int | None = None):
    """Bin the *density* onto HEALPix cells at ``level``.

    The density, not the published per-c-square value: an area-weighted mean of
    densities is a density, whereas an area-weighted mean of per-cell figures is
    not a quantity at all.
    """
    grid, lon_axis, lat_axis = _grid(intensity, intensity.density)
    if oversample is None:
        oversample = needed_oversample(
            level, C_SQUARE_DEG, float(np.mean(intensity.lat))
        )
    return bin_to_cells(
        grid, lon_axis, lat_axis, level, C_SQUARE_DEG, oversample=oversample
    )
