"""Plotting helpers for the tutorials.

These exist so the notebooks can show a map in two or three lines instead of
twenty. They are deliberately *not* part of the library: GRID4EARTH has
healpix-plot for serious HEALPix rendering, and anything here is only meant to
make a teaching figure.

Everything takes and returns plain matplotlib, so you can restyle it freely.
"""

from __future__ import annotations

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

import healpix_geo.nested as hn

from healpix_connector.conventions import ELLIPSOID

PLATE = ccrs.PlateCarree()


def wrap180(lon):
    """HEALPix returns longitude in [0, 360); maps want [-180, 180)."""
    lon = np.asarray(lon, dtype=float)
    return np.where(lon > 180.0, lon - 360.0, lon)


def equal_area(central_lon=0.0, central_lat=55.0):
    """An equal-area projection.

    Needed whenever a figure is about *area*: on PlateCarree a 0.5 degree box
    at 70N is drawn exactly as wide as one at 40N, which hides the very thing
    being shown.
    """
    return ccrs.LambertAzimuthalEqualArea(
        central_longitude=central_lon, central_latitude=central_lat
    )


def basemap(ax=None, extent=None, figsize=(7, 6), title=None, projection=None):
    """A plain coastline map, so records can be placed by eye."""
    if ax is None:
        _, ax = plt.subplots(figsize=figsize,
                             subplot_kw={"projection": projection or PLATE})
    if extent is not None:
        ax.set_extent(extent, crs=PLATE)
    ax.add_feature(cfeature.LAND, facecolor="0.92", zorder=0)
    ax.add_feature(cfeature.OCEAN, facecolor="#eaf2fa", zorder=0)
    # Above the data (zorder 2), not under it. Cells drawn opaque over the
    # coastline leave a quilt of coloured shapes with no geography in it, and
    # a reader cannot tell sea from land -- which is the first thing a
    # biologist checks on any map of records.
    ax.coastlines(resolution="10m", linewidth=0.7, color="0.25", zorder=5)
    gl = ax.gridlines(draw_labels=True, linewidth=0.3, color="0.7", alpha=0.6)
    gl.top_labels = gl.right_labels = False
    if title:
        ax.set_title(title)
    return ax


def cell_polygons(cell_ids, level):
    """(n, 4, 2) lon/lat corners, ready for a PolyCollection.

    Cells crossing the antimeridian are dropped rather than drawn wrong; none
    of the tutorial regions contain any.
    """
    ids = np.asarray(cell_ids, dtype="uint64")
    v = np.asarray(hn.vertices(ids, np.uint8(level), ellipsoid=ELLIPSOID))
    lon, lat = wrap180(v[0]), np.asarray(v[1], dtype=float)
    polys = np.stack([lon, lat], axis=-1)            # (n, 4, 2)
    sane = (polys[:, :, 0].max(axis=1) - polys[:, :, 0].min(axis=1)) < 180.0
    return polys[sane], sane


def draw_cells(ax, cell_ids, level, values=None, cmap="viridis", label=None,
               edgecolor="none", linewidth=0.2, alpha=1.0, vmin=None, vmax=None):
    """Draw cells as their true polygons, optionally coloured by `values`."""
    polys, sane = cell_polygons(cell_ids, level)
    kw = dict(transform=PLATE, edgecolor=edgecolor, linewidth=linewidth,
              alpha=alpha, zorder=2)
    if values is None:
        collection = PolyCollection(list(polys), facecolor="none", **kw)
    else:
        collection = PolyCollection(list(polys), cmap=cmap, **kw)
        collection.set_array(np.asarray(values, dtype=float)[sane])
        collection.set_clim(vmin, vmax)
    ax.add_collection(collection)
    if values is not None and label:
        plt.colorbar(collection, ax=ax, label=label, shrink=0.8)
    return collection


def draw_boxes(ax, west, south, step_deg, **kw):
    """Draw lon/lat boxes, to show how their size changes with latitude."""
    west = np.atleast_1d(np.asarray(west, dtype=float))
    south = np.atleast_1d(np.asarray(south, dtype=float))
    polys = [
        [(w, s), (w + step_deg, s), (w + step_deg, s + step_deg), (w, s + step_deg)]
        for w, s in zip(west, south)
    ]
    kw.setdefault("facecolor", "none")
    kw.setdefault("edgecolor", "tab:red")
    kw.setdefault("linewidth", 0.6)
    collection = PolyCollection(polys, transform=PLATE, zorder=3, **kw)
    ax.add_collection(collection)
    return collection
