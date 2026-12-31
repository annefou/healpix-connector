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
# # Any grid, in a second
#
# Every report, model and country has its own grid. This notebook starts from **one** species
# cube on HEALPix (WGS84) and counts it again on many other grids, each in one line of code. It
# shows:
#
# 1. how it works, in one picture;
# 2. European, global, polar and longitude/latitude grids;
# 3. how long it takes;
# 4. how to change the size of the squares;
# 5. national grids;
# 6. what is different for a continuous map, such as the depth of the sea.
#
# No account is needed. To install what it uses:
#
# ```bash
# pip install "healpix-connector[cube,convert] @ git+https://github.com/annefou/healpix-connector" matplotlib cartopy
# ```
#
# The maps also use `tutorial_plots.py`, which is
# [beside this notebook](https://github.com/annefou/healpix-connector/tree/main/notebooks).

# %%
import sys
import time

import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from healpix_geo import nested
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from healpix_connector import cube_files
from healpix_connector.reporting import ReportingGrid, _to_projected, build_operator
from healpix_connector.sample import open_source

sys.path.insert(0, ".")
from tutorial_plots import cell_polygons, wrap180

BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cfe5fb", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
CUBE = ("https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/"
        "cubes/european-seas-cetaceans-since-1980/2026-12-30-5")

cube = cube_files.read(CUBE)
lon, lat = nested.healpix_to_lonlat(cube.table["cell"].to_numpy(np.uint64), np.uint8(cube.level), ellipsoid="WGS84")
lon, lat = wrap180(lon), np.asarray(lat)
print(f"one store: {cube.n_records:,} records of whales, dolphins and porpoises")

# %% [markdown]
# ## 1. How it works
#
# The cube keeps each record on the finest HEALPix cells, about a centimetre wide. Such a cell is
# as good as a point. To count on another grid, the library works out in which square each point
# falls, and adds. Nothing is resampled, and no square is cut in pieces.
#
# Here are the same records under two grids, off the Dutch coast:

# %%
ZOOM = (3.9, 52.2, 4.7, 52.75)
eea = ReportingGrid.eea(10_000, ZOOM)
x, y = _to_projected(eea.crs, lon, lat)
x0, x1 = eea.east_min, eea.east_min + eea.n_east * eea.resolution_m
y0, y1 = eea.north_min, eea.north_min + eea.n_north * eea.resolution_m
near = (x > x0) & (x < x1) & (y > y0) & (y < y1)


def coast(ax, crs, box, color="0.35", scale="50m", fill=None):
    """Coastlines, drawn in the coordinates of ``crs``."""
    west, south, east, north = box
    lines = []
    for shape in cfeature.COASTLINE.with_scale(scale).geometries():
        for line in getattr(shape, "geoms", [shape]):
            c = np.asarray(line.coords)[:, :2]
            inside = (c[:, 0] > west) & (c[:, 0] < east) & (c[:, 1] > south) & (c[:, 1] < north)
            if inside.any():
                px, py = _to_projected(crs, c[:, 0], c[:, 1])
                px = np.where(inside, px, np.nan)
                lines.append(np.column_stack([px, py]))
    ax.add_collection(LineCollection(lines, colors=color, linewidths=0.6, zorder=5))


fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
for ax, title in zip(axes, ("HEALPix cells of 41 km2", "EEA squares of 10 km")):
    ax.plot(x[near], y[near], ".", color="#2370cd", markersize=2, alpha=0.5)
    coast(ax, eea.crs, (2, 51, 7, 54), scale="10m")
    ax.set(xlim=(x0, x1), ylim=(y0, y1), aspect="equal", xticks=[], yticks=[])
    ax.set_title(title, loc="left")
sides = np.linspace(3.5, 5.1, 400), np.linspace(51.9, 53.0, 400)
points = np.meshgrid(*sides)
around = np.unique(nested.lonlat_to_healpix(points[0].ravel(), points[1].ravel(), np.uint8(10), ellipsoid="WGS84"))
outlines = [np.column_stack(_to_projected(eea.crs, p[[0, 1, 2, 3, 0], 0], p[[0, 1, 2, 3, 0], 1]))
            for p in cell_polygons(around, 10)[0]]
axes[0].add_collection(LineCollection(outlines, colors="#d2691e", linewidths=0.9))
for k in range(eea.n_east + 1):
    axes[1].axvline(x0 + k * 10_000, color="#d2691e", linewidth=0.9)
for k in range(eea.n_north + 1):
    axes[1].axhline(y0 + k * 10_000, color="#d2691e", linewidth=0.9)
plt.show()

# %% [markdown]
# ## 2. Four very different grids
#
# A grid is a coordinate system (its EPSG code) and the size of its squares. The records are the
# same in each map. Every map is drawn in the coordinates of its own grid, so the shape of Europe
# changes.

# %%
BOX = (lon.min() - 0.5, lat.min() - 0.5, lon.max() + 0.5, lat.max() + 0.5)
GRIDS = {
    "European projection of the EEA, 50 km": ReportingGrid.from_bounds("EPSG:3035", 50_000, BOX),
    "Global equal-area grid (EASE-2), 50 km": ReportingGrid.from_bounds("EPSG:6933", 50_000, BOX),
    "Arctic grid (EASE-2 North), 50 km": ReportingGrid.from_bounds("EPSG:6931", 50_000, BOX),
    "Longitude and latitude, half a degree": ReportingGrid.from_bounds("EPSG:4326", 0.5, BOX),
}


def count(grid):
    """Records in each square, as a map: one row for each row of squares."""
    counted = cube.on_grid(grid, uncertainty=False).groupby("square")["n"].sum()
    image = np.full(grid.n_squares, np.nan)
    image[counted.index.to_numpy(int)] = counted.to_numpy()
    return image.reshape(grid.n_north, grid.n_east)


def show(ax, grid, image, box, title, scale="50m", **style):
    r = grid.resolution_m
    drawn = ax.imshow(image, origin="lower", interpolation="nearest",
                      extent=(grid.east_min, grid.east_min + grid.n_east * r,
                              grid.north_min, grid.north_min + grid.n_north * r), **style)
    coast(ax, grid.crs, box, scale=scale)
    ax.set(xticks=[], yticks=[])
    ax.set_title(title, loc="left", fontsize=10)
    return drawn


fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
for ax, (name, grid) in zip(axes.flat, GRIDS.items()):
    image = count(grid)
    drawn = show(ax, grid, image, BOX, name, cmap=BLUES, norm=LogNorm(1, 10_000))
    print(f"{name:40s} {np.isfinite(image).sum():6,} squares with records, {int(np.nansum(image)):,} records")
fig.colorbar(drawn, ax=axes, label="records since 1980", shrink=0.5, format="{x:,.0f}")
plt.show()

# %% [markdown]
# **The total never changes.** On the grid in degrees, the squares get smaller to the north, so
# their counts cannot be compared with each other. The other three have squares of equal area.
#
# ## 3. How long does it take?
#
# Each count starts from the same store. The times depend on your computer; the best of three
# runs is shown.

# %%
TIMED = {"HEALPix, 41 km2": None,
         "EEA, 100 km": ReportingGrid.eea(100_000, BOX),
         "EEA, 10 km": ReportingGrid.eea(10_000, BOX),
         "EEA, 1 km": ReportingGrid.eea(1_000, BOX),
         "Global equal-area, 25 km": ReportingGrid.from_bounds("EPSG:6933", 25_000, BOX),
         "Arctic, 25 km": ReportingGrid.from_bounds("EPSG:6931", 25_000, BOX),
         "Longitude/latitude, 0.1 degree": ReportingGrid.from_bounds("EPSG:4326", 0.1, BOX)}
seconds = {}
for name, grid in TIMED.items():
    runs = []
    for _ in range(3):
        start = time.perf_counter()
        result = cube.at_level(10, uncertainty=False) if grid is None else cube.on_grid(grid, uncertainty=False)
        runs.append(time.perf_counter() - start)
    seconds[name] = min(runs)
    assert result["n"].sum() == cube.n_records

fig, ax = plt.subplots(figsize=(8, 3.4))
bars = ax.barh(list(seconds), list(seconds.values()), color="#2370cd", height=0.6)
ax.bar_label(bars, fmt="%.1f s", padding=4)
ax.invert_yaxis()
ax.set_title(f"Time to count {cube.n_records:,} records, by species and year", loc="left", fontsize=10)
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.set_xticks([])
ax.tick_params(left=False)
plt.show()

# %% [markdown]
# So a grid does not have to be prepared or stored in advance: it can be made when somebody asks
# for it. These times are for counts without their uncertainty. With `uncertainty=True`, which also
# gives the lowest and highest count that the stated precision of each record allows, it takes longer.
#
# ## 4. Change the size of the squares
#
# The same line of code, with another number:

# %%
DUTCH = (2.5, 51.2, 7.3, 53.8)
fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.4), layout="constrained")
for ax, size in zip(axes, (100_000, 10_000, 1_000)):
    grid = ReportingGrid.eea(size, DUTCH)
    image = count(grid)
    drawn = show(ax, grid, image, DUTCH, f"EEA, {size // 1000} km: {np.isfinite(image).sum():,} squares", scale="10m",
         cmap=BLUES, norm=LogNorm(1, 10_000))
    ax.set(xlim=(3_830_000, 4_110_000), ylim=(3_130_000, 3_410_000), facecolor="#f4f4f1")
fig.colorbar(drawn, ax=axes, label="records", shrink=0.7, format="{x:,.0f}")
plt.show()

# %% [markdown]
# A square of 1 km is only as good as the positions in it. Many records do not say how precise they
# are, and some are known only to a few kilometres. Use `uncertainty=True` before drawing
# conclusions from small squares.
#
# ## 5. National grids
#
# Any grid with an EPSG code works, so each country can receive the data on its own:

# %%
COUNTRIES = {
    "Great Britain (EPSG:27700)": ("EPSG:27700", (-8.0, 49.8, 2.0, 60.9)),
    "Netherlands (EPSG:28992)": ("EPSG:28992", (3.0, 51.2, 7.3, 53.7)),
    "Denmark (EPSG:25832)": ("EPSG:25832", (7.5, 54.4, 13.0, 57.9)),
    "France (EPSG:2154)": ("EPSG:2154", (-5.5, 42.5, 9.0, 51.3)),
}
fig, axes = plt.subplots(1, 4, figsize=(12.5, 4.4), layout="constrained")
for ax, (name, (crs, box)) in zip(axes, COUNTRIES.items()):
    grid = ReportingGrid.from_bounds(crs, 10_000, box)
    drawn = show(ax, grid, count(grid), box, name, scale="10m", cmap=BLUES, norm=LogNorm(1, 10_000))
    ax.set_facecolor("#f4f4f1")
fig.colorbar(drawn, ax=axes, label="records in 10 km squares", shrink=0.7, format="{x:,.0f}")
plt.show()

# %% [markdown]
# Older national grids use another model of the Earth. Their official conversion can need a
# correction file, and without it a position can be off by some metres. That does not matter for
# squares of 10 km.
#
# ## 6. A continuous map is a little different
#
# Counts are points, so moving them to another grid is exact. The depth of the sea, or a temperature,
# has a value everywhere, so a square takes the **average** of the cells that it covers. That is an
# approximation, and it needs squares of equal area.
#
# It is done in two steps. The first works out which cells are in which square. It depends only on the
# grid, so it is done once and can be used for every variable and every date. The second is fast:

# %%
NORTH_SEA = (-3.0, 51.0, 9.0, 58.0)
LEVEL = 10
gx, gy = np.meshgrid(np.arange(-4.5, 10.5, 0.03), np.arange(50.0, 59.0, 0.03))
cells = np.unique(nested.lonlat_to_healpix(gx.ravel(), gy.ravel(), np.uint8(LEVEL), ellipsoid="WGS84"))
tile = cells // np.uint64(4 ** (LEVEL - 3))
depth = np.full(len(cells), np.nan)
for k in np.unique(tile):
    source = open_source("https://data.grid4earth.eu/converted/gebco-2024/p2026-12-01/"
                         f"gebco-2024_L3_C{k}.zarr", "sea_depth", group=f"gebco/{LEVEL}")
    depth[tile == k] = source.lookup("sea_depth", cells[tile == k])

grid = ReportingGrid.eea(10_000, NORTH_SEA)
start = time.perf_counter()
operator = build_operator(grid, LEVEL)
first = time.perf_counter() - start
start = time.perf_counter()
mean, covered = operator.apply(depth, cells)
second = time.perf_counter() - start
print(f"step 1, once per grid: {first:.2f} s;  step 2, for each variable: {1000 * second:.0f} ms")

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), layout="constrained")
polygons = [np.column_stack(_to_projected(grid.crs, p[:, 0], p[:, 1])) for p in cell_polygons(cells[np.isfinite(depth)], LEVEL)[0]]
r = grid.resolution_m
west, east = grid.east_min, grid.east_min + grid.n_east * r
south, north = grid.north_min, grid.north_min + grid.n_north * r
drawn = PolyCollection(polygons, cmap="viridis_r", array=depth[np.isfinite(depth)], clim=(0, 150),
                       edgecolors="face", linewidths=0.3)
axes[0].add_collection(drawn)
coast(axes[0], grid.crs, (-6, 49, 12, 60), scale="10m")
axes[0].set(xticks=[], yticks=[])
axes[0].set_title("The store: HEALPix cells of 41 km2", loc="left", fontsize=10)
show(axes[1], grid, mean.reshape(grid.n_north, grid.n_east), (-6, 49, 12, 60), "EEA squares of 10 km", scale="10m",
     cmap="viridis_r", vmin=0, vmax=150)
for ax in axes:
    ax.set(xlim=(west, east), ylim=(south, north), aspect="equal")
fig.colorbar(drawn, ax=axes, label="depth of the sea, m", shrink=0.7, extend="max")
plt.show()

# %% [markdown]
# [Tutorial 04](04_reporting_grids.ipynb) measures how close this average is to the one computed from
# the original data: about 0.003 degrees on average for a temperature map, and up to 0.5 degrees at
# the edges. Some land in the Netherlands is below sea level, so it has a depth here too.
# Squares that are only partly at sea use the part that has data: `covered` says how much.
#
# ## What to remember
#
# - **For counts,** any grid is one line of code, takes about a second, and gives the same total.
# - **For continuous maps,** prepare the grid once, then use it for every variable. It is an average, so
#   check it when small differences matter.
# - **Nothing is stored twice.** When the data changes, one store is updated, and every grid follows.
