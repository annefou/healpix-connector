# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # One store, every reporting grid
#
# Reporting obligations come with grids attached, and they do not agree with
# each other. Habitats Directive and Nature Restoration Law work wants the
# **EEA reference grid**; a national agency may want **UTM**; fisheries advice
# is given on **ICES statistical rectangles**. The usual answer is to store the
# dataset once per grid, which multiplies the storage, and worse, lets the
# copies drift apart.
#
# This notebook builds **one** HEALPix store and serves all of them from it. It
# also measures how accurate that is, and shows where it is not.

# %%
import collections
import time

import numpy as np

from healpix_connector import ices
from healpix_connector.binning import bin_to_cells, needed_oversample
from healpix_connector.reporting import (
    ReportingGrid,
    build_operator,
    utm_crs_for,
)
from healpix_connector.sources import chelsa
from healpix_connector.sources.geotiff import read_window

# %% [markdown]
# ## 1. Build the store, once
#
# Same CHELSA window as tutorial 03: maximum temperature of the warmest month
# over the Celtic Sea.

# %%
BBOX = (-11.0, 48.0, -5.0, 52.0)
LEVEL = 11

window = read_window(chelsa.url(5), BBOX)
oversample = needed_oversample(LEVEL, window.res_deg, lat=50.0)

t0 = time.perf_counter()
store = bin_to_cells(window.values, window.lon, window.lat, LEVEL,
                     window.res_deg, oversample=oversample)
build_s = time.perf_counter() - t0
print(f"{store.cell_ids.size:,} cells at level {LEVEL}, built in {build_s:.2f}s")
print("everything below reuses this one store")

# %% [markdown]
# ## 2. Projected grids: EEA and UTM
#
# A `ReportingGrid` is a set of squares in a projected CRS. `build_operator`
# works out, once, which HEALPix cells fall in each square; `apply` then pushes
# any field through it.
#
# Splitting it this way matters: the operator depends only on the *geometry*,
# so the same one serves every variable and every time step.

# %%
grids = {
    "EEA 1 km": ReportingGrid.eea(1_000, BBOX),
    "EEA 10 km": ReportingGrid.eea(10_000, BBOX),
    "EEA 100 km": ReportingGrid.eea(100_000, BBOX),
    f"UTM 10 km ({utm_crs_for(-8.0, 50.0)})":
        ReportingGrid.from_bounds(utm_crs_for(-8.0, 50.0), 10_000, BBOX),
}

print(f"{'grid':>26} {'squares':>9} {'operator':>10} {'apply':>9} {'filled':>8} {'range degC':>14}")
served = {}
for label, grid in grids.items():
    t0 = time.perf_counter()
    operator = build_operator(grid, LEVEL)
    t_op = time.perf_counter() - t0

    t0 = time.perf_counter()
    values, coverage = operator.apply(store.mean, store.cell_ids)
    t_apply = time.perf_counter() - t0

    served[label] = (grid, values, coverage)
    filled = int(np.isfinite(values).sum())
    print(f"{label:>26} {grid.n_squares:>9,} {t_op:>9.2f}s {t_apply:>8.3f}s "
          f"{filled:>8,} {np.nanmin(values):>6.1f}-{np.nanmax(values):<7.1f}")

# %% [markdown]
# Note that the EEA grid only accepts 1, 10 and 100 km. Those are the three
# published resolutions, and a square off that ladder has no EEA cell code, so
# reporting against it would be a different grid wearing the EEA's name. The
# library refuses rather than quietly obliging.

# %% [markdown]
# ## 3. A geographic grid: ICES statistical rectangles
#
# ICES rectangles are **not** a projected grid. They are 1 degree of longitude
# by half a degree of latitude, so -- exactly as tutorial 02 warned -- their
# area shrinks toward the pole. They are still the unit fisheries advice is
# given in, so a store has to be able to serve them.
#
# Because the naming is a pure function of position, no operator is needed:

# %%
rectangles = ices.cells_to_rectangles(store.cell_ids, LEVEL)
per_rect = collections.Counter(r for r in rectangles if r)
print(f"the store touches {len(per_rect)} ICES rectangles")
print(f"for example: {', '.join(sorted(per_rect)[:8])}")

# %% [markdown]
# ### The same field, three ways
#
# One store underneath all three panels. Only the delivery geometry changes.

# %%
import sys

import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

sys.path.insert(0, ".")
from tutorial_plots import PLATE, basemap, draw_cells, wrap180

from healpix_connector.reporting import _to_lonlat

EXTENT = [-11.3, -4.7, 47.7, 52.3]
vmin, vmax = float(np.nanmin(store.mean)), float(np.nanmax(store.mean))

fig, axes = plt.subplots(1, 3, figsize=(15, 5.5), subplot_kw={"projection": PLATE})

# (a) the store itself
basemap(ax=axes[0], extent=EXTENT, title=f"HEALPix level {LEVEL}\n{store.cell_ids.size:,} cells")
draw_cells(axes[0], store.cell_ids, LEVEL, values=store.mean,
           cmap="RdYlBu_r", vmin=vmin, vmax=vmax)

# (b) EEA 10 km squares, drawn as their real corners in lon/lat
eea_grid, eea_values, _ = served["EEA 10 km"]
east, north = eea_grid.square_centres()
half = 10_000 / 2
corners = []
for de, dn in ((-half, -half), (half, -half), (half, half), (-half, half)):
    lo, la = _to_lonlat(eea_grid.crs, east + de, north + dn)
    corners.append(np.column_stack([wrap180(lo), np.asarray(la, float)]))
squares = np.stack(corners, axis=1)                      # (n, 4, 2)
keep = np.isfinite(eea_values)
basemap(ax=axes[1], extent=EXTENT,
        title=f"EEA reference grid, 10 km\n{int(keep.sum()):,} squares filled")
pc = PolyCollection(list(squares[keep]), cmap="RdYlBu_r", transform=PLATE, zorder=2)
pc.set_array(eea_values[keep]); pc.set_clim(vmin, vmax)
axes[1].add_collection(pc)

# (c) ICES rectangles: 1 degree by half a degree, so they are lon/lat boxes
rect_mean: dict[str, list[float]] = {}
for name, value in zip(rectangles, store.mean):
    if name:
        rect_mean.setdefault(str(name), []).append(float(value))
boxes, vals = [], []
for name, vs in rect_mean.items():
    w, s_, e_, n_ = ices.rectangle_bounds(name)
    boxes.append([(w, s_), (e_, s_), (e_, n_), (w, n_)])
    vals.append(np.mean(vs))
basemap(ax=axes[2], extent=EXTENT,
        title=f"ICES statistical rectangles\n{len(boxes)} touched")
rc = PolyCollection(boxes, cmap="RdYlBu_r", transform=PLATE, zorder=2,
                    edgecolor="0.4", linewidth=0.4)
rc.set_array(np.array(vals)); rc.set_clim(vmin, vmax)
axes[2].add_collection(rc)

fig.colorbar(rc, ax=axes, label="max temperature of the warmest month (degC)",
             shrink=0.7, pad=0.02)
plt.show()

# %% [markdown]
# Three reporting geometries, one store, and the numbers in each panel come
# from the same cells. Note the ICES rectangles are visibly wider than they are
# tall, and would keep shrinking in area if the map ran further north.

# %% [markdown]
# ## 4. How accurate is serving from the store?
#
# The honest comparison is against aggregating the **source pixels** straight
# into the same squares, which is what you would do if you built a dedicated
# dataset for that grid.

# %%
from healpix_connector.reporting import _to_projected

grid, values, coverage = served["EEA 10 km"]

LON, LAT = np.meshgrid(window.lon, window.lat)
easting, northing = _to_projected(grid.crs, LON.ravel(), LAT.ravel())
square = grid.index_of_projected(easting, northing)
pixels = window.values.ravel()

usable = (square >= 0) & np.isfinite(pixels)
total = np.zeros(grid.n_squares)
count = np.zeros(grid.n_squares)
np.add.at(total, square[usable], pixels[usable])
np.add.at(count, square[usable], 1.0)
direct = np.where(count > 0, total / np.maximum(count, 1), np.nan)

both = np.isfinite(values) & np.isfinite(direct)
diff = np.abs(values - direct)
print(f"{both.sum():,} squares comparable")
print(f"  mean |diff| {np.nanmean(diff[both]):.4f} degC")
print(f"  p99         {np.nanpercentile(diff[both], 99):.4f} degC")
print(f"  max         {np.nanmax(diff[both]):.4f} degC")

# %% [markdown]
# A mean of about 0.003 degrees is nothing. The **maximum of about 0.5 degrees
# is not**, and quoting only the mean would be hiding it. So: where is it?

# %%
typical = int(np.median(count[count > 0]))
full = both & (count >= 100)
sliver = both & (count < 100)

print(f"a fully covered 10 km square holds about {typical} source pixels\n")
print(f"{'squares':>34} {'n':>7} {'mean':>9} {'max':>9}")
print(f"{'with >= 100 source pixels':>34} {full.sum():>7,} "
      f"{np.nanmean(diff[full]):>9.4f} {np.nanmax(diff[full]):>9.4f}")
print(f"{'with < 100 (edge slivers)':>34} {sliver.sum():>7,} "
      f"{np.nanmean(diff[sliver]):>9.4f} {np.nanmax(diff[sliver]):>9.4f}")

worst = int(np.nanargmax(np.where(both, diff, np.nan)))
print(f"\nthe worst square holds {int(count[worst])} source pixels")

# %% [markdown]
# The error lives almost entirely in **squares the data barely covers**: the
# worst one holds four source pixels where a full square holds about 180. These
# are squares straddling the edge of the data, wherever that edge happens to
# be, and the thin squares are a property of reporting against a square grid,
# not of HEALPix -- a dedicated dataset built for the EEA grid has exactly the
# same ones, it just does not tell you. The map below shows where they are
# here, and it is not where you might guess.
#
# This one does. `apply` returns a **coverage** alongside the values: the
# fraction of each square's sample points that found a cell with a finite value
# in it. A square the data only clips the corner of reads a low coverage, and
# you can threshold on that:

# %%
filled = np.isfinite(values)
for floor in (0.0, 0.5, 0.9, 0.99):
    keep = filled & (coverage >= floor)
    d = np.abs(values - direct)[keep & both]
    print(f"coverage >= {floor:<5} {keep.sum():>6,} squares   "
          f"mean |diff| {np.nanmean(d):.4f}   max {np.nanmax(d):.4f} degC")

# %%
ax = basemap(extent=EXTENT, title="coverage per EEA 10 km square")
thin = PolyCollection(list(squares[filled]), cmap="viridis", transform=PLATE, zorder=2)
thin.set_array(coverage[filled])
thin.set_clim(0, 1)
ax.add_collection(thin)
plt.colorbar(thin, ax=ax, label="fraction of the square the store covers", shrink=0.8)
plt.show()

# %%
lon_c, lat_c = _to_lonlat(eea_grid.crs, *eea_grid.square_centres())
lon_c = wrap180(lon_c)
lat_c = np.asarray(lat_c, dtype=float)

d_edge = np.minimum.reduce([lon_c - BBOX[0], BBOX[2] - lon_c,
                            lat_c - BBOX[1], BBOX[3] - lat_c])
partial = filled & (coverage < 0.9)
interior = filled & (d_edge >= 0.15)
print(f"squares below 0.9 coverage     : {int(partial.sum()):,}")
print(f"  of those, on the window rim  : {int((partial & (d_edge < 0.1)).sum()):,}")
print(f"interior squares               : {int(interior.sum()):,}, "
      f"minimum coverage {coverage[interior].min():.3f}")

# %% [markdown]
# Not a coastline: **every** partial square is on the rim of the box we asked
# for, and every interior square is covered exactly 1.000. The thin squares are
# an artefact of where the request stopped, not of the land.
#
# That is worth knowing because it generalises. Ask for a country and the rim
# follows its border; ask for a sea basin and it follows the coast; take a
# satellite swath and it follows the swath. Wherever your data ends, the
# reporting squares that straddle the end are the ones carrying the error, and
# they are often exactly the squares an obligation asks about.

# %% [markdown]
# Demanding full coverage removes the tail outright. Reporting a value for a
# square the data hardly covers, without saying so, is the quiet failure mode of
# every gridded reporting obligation -- so carry the coverage, and say which
# threshold you applied.

# %% [markdown]
# ## 5. What this actually buys
#
# Building the store cost about a second, once. Each grid then costs an
# operator, and the operator is reusable across every variable and date on the
# same geometry.

# %%
print(f"store built once:        {build_s:.2f}s for {store.cell_ids.size:,} cells")
print("serving a new grid:      one operator, then milliseconds per field")
print("storing a copy per grid: four datasets to keep in step instead of one")

# %% [markdown]
# The point is not only the storage. It is that **the same number appears in
# every view**, because there is one store rather than four pipelines that have
# to agree. When an EEA 10 km figure and an ICES rectangle figure come from the
# same cells, the difference between them is the geometry and nothing else.
#
# ## Where to go next
#
# That is the library: equal area (02), exact scale change (03), and delivery
# (04). What is left is to answer a question with it -- and those live in their
# own repositories, one per study. See `notebooks/README.md` for why.
