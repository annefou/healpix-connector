"""CHELSA v2.1 bioclimatic climatologies (1981-2010, ~1 km) on HEALPix.

Source: Karger et al., CHELSA v2.1, EnviDat, doi:10.16904/envidat.228, CC0-1.0.
Only variables whose physical meaning is verified are listed in ``BIO``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from healpix_connector.conventions import _was_depth
from healpix_connector import __version__
from healpix_connector.binning import CellStats, bin_to_cells
from healpix_connector.dggs_zarr import (
    RASTER_EXTENSION,
    cf_grid_mapping_attrs,
    dggs_attrs,
    raster_bands,
)
from healpix_connector.sources.geotiff import read_window

SOURCE = {
    "name": "CHELSA v2.1 climatologies",
    "doi": "10.16904/envidat.228",
    "license": "CC0-1.0",
    "version": "2.1",
    "reference_period": ["1981-01-01", "2010-12-31"],
    "url_template": (
        # moved in October 2026; the address is the one given by EnviDat's catalogue
        "https://zhc-c.s3.cloud.switch.ch/chelsa02/chelsa/global/bioclim/bio{n:02d}/1981-2010/"
        "CHELSA_bio{n:02d}_1981-2010_V.2.1.tif"
    ),
}

# bio number -> (CF standard_name, units, long name).
# Units are those documented in CHELSA's own file specification (all six are
# stored as uint16 with scale 0.1; temperatures also carry offset -273.15,
# which read_window applies).
BIO = {
    1: ("air_temperature", "degC", "Mean annual air temperature (BIO1)"),
    # CHELSA's file specification gives bio4 as degC with scale 0.1 and no offset;
    # the GeoTIFF carries that scale and offset but no unit (nor a nodata value). The published values are 100x the
    # standard deviation, following WorldClim ("Temperature Seasonality (standard
    # deviation x100)"), which neither the specification nor the file says.
    # Checked against CHELSA's own monthly tas layers, 1981-2010, a 1-degree
    # window at 39N 6W: bio4 / sd(12 monthly means, ddof=0) = 100.00 exactly
    # (ddof=1 gives 95.74, so it is the population standard deviation).
    # To read bio4 as degC, divide the published value by 100.
    4: ("air_temperature", "0.01 degC", "Temperature seasonality: 100 x standard deviation of monthly mean temperatures (BIO4)"),
    5: ("air_temperature", "degC", "Mean daily maximum air temperature of the warmest month (BIO5)"),
    6: ("air_temperature", "degC", "Mean daily minimum air temperature of the coldest month (BIO6)"),
    12: ("precipitation_amount", "kg m-2", "Annual precipitation amount (BIO12)"),
    # CHELSA's specification gives bio15 as kg m-2, but it is a coefficient of
    # variation: a percentage, not a precipitation amount, and there is no CF
    # standard name for it. The value itself is right - recomputed from CHELSA's
    # own monthly pr layers for the window above, 100*sd/mean = 56.89 against
    # 56.89 published (ratio 1.000) - so only the unit is wrong. bio12 checks out
    # exactly on the same window (sum of the 12 monthly layers = 691.2 = bio12).
    15: ("", "percent", "Precipitation seasonality: coefficient of variation of monthly precipitation (BIO15)"),
}

RESAMPLING = "area-weighted binning of source pixel centres into WGS84 HEALPix cells"


def url(n: int) -> str:
    """Address of the CHELSA GeoTIFF for bioclimatic variable ``n``."""
    return SOURCE["url_template"].format(n=n)


def to_dataset(stats: CellStats, n: int):
    """Build a DGGS-Zarr-conformant xarray Dataset from per-cell statistics."""
    import xarray as xr

    if n not in BIO:
        raise KeyError(f"bio{n} metadata not verified yet; known: {sorted(BIO)}")
    std_name, units, long_name = BIO[n]
    var = f"bio{n}"

    def field(a, what):
        return ("cells", a, {"units": units, "long_name": f"{long_name}: {what} over the cell",
                             "grid_mapping": "crs"})

    ds = xr.Dataset(
        {
            var: ("cells", stats.mean, {**({"standard_name": std_name} if std_name else {}), "units": units,
                                        "long_name": long_name, "cell_methods": "cells: mean (area-weighted)",
                                        "grid_mapping": "crs"}),
            f"{var}_std": field(stats.std, "area-weighted standard deviation"),
            f"{var}_min": field(stats.minimum, "minimum"),
            f"{var}_max": field(stats.maximum, "maximum"),
            "pixel_count": ("cells", stats.pixel_count, {"long_name": "valid source pixels in the cell", "units": "1"}),
            "coverage": ("cells", stats.coverage, {"long_name": "valid source area / cell area", "units": "1"}),
            "crs": ((), np.int8(0), cf_grid_mapping_attrs(stats.level)),
        },
        coords={"cell_ids": ("cells", stats.cell_ids, {"standard_name": "healpix_index", "units": "1"})},
    )
    ds.attrs.update(dggs_attrs(stats.level))
    # Layer 3: what the numbers are.
    ds.attrs.update({
        "title": f"CHELSA v2.1 {var} on HEALPix level {stats.level}",
        "source": SOURCE["name"],
        "source_doi": SOURCE["doi"],
        "source_url": url(n),
        "license": SOURCE["license"],
        "support_level": int(stats.level),
        "valid_time": "climatology",
        "climatology_bounds": SOURCE["reference_period"],
        "resampling_method": RESAMPLING,
        "uncertainty_kind": "within-cell spread (std, min, max) of the ~1 km source field",
        "producer": f"healpix-connector {__version__}",
    })
    return ds


@_was_depth
def convert(n: int, bbox: tuple[float, float, float, float], level: int, pad_deg: float = 1.0,
            oversample: int = 1):
    """Read bio``n`` over ``bbox`` (+pad) and bin it to HEALPix ``level``.

    ``oversample`` is passed to :func:`~healpix_connector.binning.bin_to_cells`;
    levels finer than about 9 need it for this ~1 km source, and the error the
    binner raises names the factor required.
    """
    win = read_window(url(n), bbox, pad_deg=pad_deg)
    stats = bin_to_cells(win.values, win.lon, win.lat, level, win.res_deg, oversample=oversample)
    return to_dataset(stats, n), win


def stac_item(ds, zarr_href: str, bbox: tuple[float, float, float, float]) -> dict:
    """A minimal STAC 1.0 item describing a converted dataset.

    The asset declares ``raster:bands``, derived from the dataset's own variable
    attributes, so the unit of every band is discoverable from the catalogue and
    cannot drift from the store.
    """
    lon0, lat0, lon1, lat1 = bbox
    a = ds.attrs
    return {
        "type": "Feature",
        "stac_version": "1.0.0",
        "stac_extensions": [RASTER_EXTENSION],
        "id": a["title"].replace(" ", "-").lower(),
        "bbox": [lon0, lat0, lon1, lat1],
        "geometry": {"type": "Polygon", "coordinates": [[[lon0, lat0], [lon1, lat0], [lon1, lat1], [lon0, lat1], [lon0, lat0]]]},
        "properties": {
            "datetime": None,
            "start_datetime": a["climatology_bounds"][0] + "T00:00:00Z",
            "end_datetime": a["climatology_bounds"][1] + "T23:59:59Z",
            "title": a["title"],
            "license": a["license"],
            "sci:doi": a["source_doi"],
            "dggs": a["dggs"],
            "support_level": a["support_level"] if "support_level" in a else a["support_depth"],
            "valid_time": a["valid_time"],
            "resampling_method": a["resampling_method"],
            "uncertainty_kind": a["uncertainty_kind"],
        },
        "links": [{"rel": "cite-as", "href": f"https://doi.org/{a['source_doi']}"}],
        "assets": {"data": {
            "href": zarr_href,
            "type": "application/vnd+zarr",
            "roles": ["data"],
            # so a consumer learns the unit without opening the store
            "raster:bands": raster_bands(ds),
        }},
    }


def write(ds, out_dir: Path, bbox) -> Path:
    """Write ``ds`` as Zarr v3 plus a STAC item next to it; return the Zarr path."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = ds.attrs["title"].replace(" ", "_").replace(".", "")
    zpath = out_dir / f"{name}.zarr"
    ds.to_zarr(zpath, mode="w", zarr_format=3, consolidated=False)
    (out_dir / f"{name}.stac.json").write_text(json.dumps(stac_item(ds, zpath.name, bbox), indent=2))
    return zpath
