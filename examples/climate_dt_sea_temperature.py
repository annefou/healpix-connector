"""Average sea temperature from the DestinE Climate DT, on HEALPix WGS84.

Makes the small dataset that `notebooks/10_digital_twin.py` reads: the surface water around
Ireland and the United Kingdom, May to October, simulated for 1990-2014 and for 2040-2049
(scenario SSP3-7.0). One day per month is read, the 15th at 00 UTC: 210 days in all.

Only averages over 10 or 25 years are written. The DestinE terms for users with upgraded access
(version 1.0, 18 October 2024, articles 2.3 and 2.5) allow sharing data from which the original
cannot be recovered, and forbid passing on the original.

Reading the days needs an account with access to DestinE data. Days already in ``raw`` are kept.

    pixi run -e climatedt python examples/climate_dt_sea_temperature.py raw_folder out.zarr
"""
import json
import pathlib
import sys
import time

import numpy as np
from healpix_geo import nested

from healpix_connector.dggs_zarr import cell_dataset
from healpix_connector.resampling import BilinearConservative

ADDRESS = "polytope.mn5.apps.dte.destination-earth.eu"
REQUEST = {
    "class": "d1", "dataset": "climate-dt", "generation": "2", "model": "IFS-NEMO", "realization": "1",
    "resolution": "high", "expver": "0001", "stream": "clte", "type": "fc", "levtype": "o3d",
    "time": "0000", "param": "263501", "levelist": "1",
    "feature": {"type": "boundingbox", "points": [[62.0, -14.0], [48.0, 6.0]]},
}
RUNS = {"hist": ({"activity": "baseline", "experiment": "hist"}, range(1990, 2015)),
        "ssp370": ({"activity": "projections", "experiment": "SSP3-7.0"}, range(2040, 2050))}
MONTHS = range(5, 11)
DEPTH = 10
WINDOW = (-13.4, 48.6, 5.4, 61.4)      # a little inside the box that was requested

CREDIT = ("This data is created based on data of the European Commission "
          "but has been modified by LifeWatch ERIC.")


def fetch(run: str, day: str, out: pathlib.Path):
    """One day of surface water temperature, in degrees Celsius, on the model's own cells."""
    from polytope.api import Client

    part = out.with_suffix(".json")
    for attempt in range(4):
        try:
            Client(address=ADDRESS, quiet=True).retrieve(
                "destination-earth", {**REQUEST, **RUNS[run][0], "date": day}, str(part))
            break
        except (Exception, SystemExit):      # the client calls sys.exit on a refused request
            if attempt == 3:
                raise
            time.sleep(8 * (attempt + 1))
    (cover,) = json.loads(part.read_text())["coverages"]
    axes = cover["domain"]["axes"]
    if axes["t"]["values"][0][:10].replace("-", "") != day:
        raise ValueError(f"asked for {day}, got {axes['t']['values'][0]}")
    p = np.array(axes["composite"]["values"], float)
    np.savez_compressed(out, lat=p[:, 0], lon=(p[:, 1] + 180) % 360 - 180,
                        t=(np.array(cover["ranges"]["avg_thetao"]["values"], float) - 273.15).astype("f4"))
    part.unlink()


def monthly_means(raw: pathlib.Path, run: str):
    """Mean of each month over all years of ``run``: (6 months, model cells)."""
    folder = raw / run
    folder.mkdir(parents=True, exist_ok=True)
    total, lon, lat = [], None, None
    for month in MONTHS:
        days = []
        for year in RUNS[run][1]:
            f = folder / f"{year}{month:02d}15.npz"
            if not f.exists():
                fetch(run, f.stem, f)
            z = np.load(f)
            if lon is None:
                lon, lat = z["lon"], z["lat"]
            if not (np.array_equal(z["lon"], lon) and np.array_equal(z["lat"], lat)):
                raise ValueError(f"{f}: other cells than the first day")
            days.append(z["t"].astype(float))
        total.append(np.mean(days, axis=0))          # NaN on land, the same every day
    return lon, lat, np.stack(total)


def main(raw, out):
    lon, lat, past = monthly_means(pathlib.Path(raw), "hist")
    lon2, lat2, future = monthly_means(pathlib.Path(raw), "ssp370")
    if not (np.array_equal(lon, lon2) and np.array_equal(lat, lat2)):
        raise ValueError("the two runs are on different cells")
    sea = np.isfinite(past).all(axis=0) & np.isfinite(future).all(axis=0)
    lon, lat, native = lon[sea], lat[sea], np.stack([past, future])[:, :, sea]

    # The model's cells are HEALPix cells on a sphere: find their numbers, and check.
    sphere = nested.lonlat_to_healpix(lon, lat, np.uint8(DEPTH), ellipsoid="sphere").astype(np.uint64)
    back = nested.healpix_to_lonlat(sphere, np.uint8(DEPTH), ellipsoid="sphere")
    if np.abs(np.asarray(back[1]) - lat).max() > 1e-4:
        raise ValueError("these points are not the centres of HEALPix cells on a sphere")

    # Resample onto WGS84 cells of the same size.
    west, south, east, north = WINDOW
    x, y = np.meshgrid(np.arange(west, east, 0.02), np.arange(south, north, 0.01))
    cells = np.unique(nested.lonlat_to_healpix(x.ravel(), y.ravel(), np.uint8(DEPTH), ellipsoid="WGS84")).astype(np.uint64)
    to_wgs84 = BilinearConservative(lon, lat, cells, DEPTH)
    wgs84 = np.empty((2, len(MONTHS), len(cells)))
    for p in range(2):
        for m in range(len(MONTHS)):
            wgs84[p, m], share = to_wgs84(native[p, m])
    # keep the cells that are mostly sea in the model: the model's own cell nearest to each has a value
    centre = np.stack([np.asarray(a) for a in nested.healpix_to_lonlat(cells, np.uint8(DEPTH), ellipsoid="WGS84")])
    in_model = nested.lonlat_to_healpix(centre[0], centre[1], np.uint8(DEPTH), ellipsoid="sphere").astype(np.uint64)
    kept = np.isin(in_model, sphere) & np.isfinite(wgs84).all(axis=(0, 1))
    cells, wgs84 = cells[kept], wgs84[:, :, kept]

    # what the same numbers hold if the sphere is ignored: the model's value, copied by cell number
    order = np.argsort(sphere)
    at = np.clip(np.searchsorted(sphere[order], cells), 0, len(sphere) - 1)
    same = sphere[order][at] == cells
    copied = np.where(same, native.mean(axis=1)[:, order][:, at], np.nan)

    said = {"units": "degree_Celsius", "cell_methods": "time: mean"}
    bounds = np.array([["1990-01-01", "2015-01-01"], ["2040-01-01", "2050-01-01"]], "datetime64[s]")
    ds = cell_dataset(
        cells, DEPTH,
        {"sea_temperature": (wgs84.mean(axis=1).astype("f4").round(2), {
            **said, "standard_name": "sea_water_potential_temperature",
            "long_name": "simulated temperature of the surface water, mean of May to October"}),
         "copied_by_number": (copied.astype("f4").round(2), {
             **said, "long_name": "WRONG ON PURPOSE: the model's value for the same cell number on a sphere"})},
        {"title": "Simulated sea temperature around Ireland and the United Kingdom, May-October",
         "source": "DestinE Climate DT, generation 2, IFS-NEMO, realization 1: hist (1990-2014), SSP3-7.0 (2040-2049)",
         "source_doi": "10.21957/79c6af3105",
         "credit": CREDIT,
         "changes": "Mean of the 15th of each month at 00 UTC, May to October, over all years of each period; "
                    "resampled from HEALPix cells on a sphere to HEALPix cells on WGS84; rounded to 0.01 degree.",
         "terms": "https://platform.destine.eu/wp-content/uploads/2024/11/"
                  "Terms-and-Conditions-for-DestinE-Users-Granted-Upgraded-Access.pdf",
         "comment": "A climate simulation, not a forecast and not a record of real weather. One model, one run.",
         "resampling_method": "bilinear, conservative (healpix-resample)"},
        time_bounds=bounds)
    order = np.argsort(cells)
    ds["monthly_mean"] = (("time", "month"), wgs84.mean(axis=2).astype("f4").round(3),
                          {**said, "long_name": "mean over all the cells, for each month"})
    ds["month"] = ("month", np.array(MONTHS, "i4"))
    ds = ds.chunk({"cells": -1, "time": -1})
    ds.to_zarr(out, mode="w-", zarr_format=3, consolidated=True)
    print(f"{len(cells):,} cells; {np.isnan(copied[0]).sum()} without a copied value")
    for name in ("sea_temperature", "copied_by_number"):
        print(name, ds[name].mean("cells").values.round(2))
    print(ds["monthly_mean"].values)


if __name__ == "__main__":
    main(*sys.argv[1:3])
