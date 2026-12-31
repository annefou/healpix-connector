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
# # Store once, use everywhere
#
# Biodiversity data is asked for on many grids. A report to the European Union wants
# the EEA grid, fisheries advice wants ICES rectangles, a national agency wants UTM,
# and a climate model has a grid of its own. The usual answer is one copy of the data
# for each of them.
#
# This notebook stores the data **once**, on HEALPix cells on the WGS84 ellipsoid, and
# then uses that one store to:
#
# 1. **report** on four different grids;
# 2. **compute** at any scale;
# 3. **combine** species, sea depth and fishing;
# 4. **feed** Essential Biodiversity Variables, digital twins and AI.
#
# The problem solved here is how to **organise and store** the data. Section 5 says what
# is left to others.
#
# You may know already that cells of equal area are needed to count fairly. HEALPix has
# them, and [tutorial 02](02_equal_area.ipynb) measures what that is worth. Here it is
# only the starting point.
#
# No account is needed. To install what this notebook uses:
#
# ```bash
# pip install "healpix-connector[cube,convert] @ git+https://github.com/annefou/healpix-connector" matplotlib cartopy
# ```
#
# The maps also use `tutorial_plots.py`, which is
# [beside this notebook](https://github.com/annefou/healpix-connector/tree/main/notebooks).

# %%
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from healpix_geo import nested
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from healpix_connector import cube_files, ices
from healpix_connector.reporting import ReportingGrid, _to_lonlat
from healpix_connector.sample import open_source
from healpix_connector.sources import emodnet

sys.path.insert(0, ".")
from tutorial_plots import PLATE, basemap, draw_cells, wrap180

BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cfe5fb", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# %% [markdown]
# ## 1. One store
#
# A **species cube** counts records of each species, in each year, in each cell. This
# one is online: whales, dolphins and porpoises in European seas since 1980, from
# [OBIS](https://obis.org). (It is a trial copy, so the address may change.)
#
# It keeps each record on the finest HEALPix cells, about a centimetre wide. That is what
# lets it be counted again on any other grid.
#
# We take the North Sea since 2010, without the records made by instruments.

# %%
CUBE = ("https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/"
        "cubes/european-seas-cetaceans-since-1980/2026-12-30-5")
NORTH_SEA = (-4.0, 51.0, 9.0, 58.0)       # west, south, east, north

everything = cube_files.read(CUBE).select(without="MachineObservation")


def positions(cells, level):
    lon, lat = nested.healpix_to_lonlat(np.asarray(cells, np.uint64), np.uint8(level), ellipsoid="WGS84")
    return wrap180(lon), np.asarray(lat)


lon, lat = positions(everything.table["cell"], everything.level)
west, south, east, north = NORTH_SEA
here = ((lon >= west) & (lon < east) & (lat >= south) & (lat < north)
        & (everything.table["year"] >= 2010).to_numpy())
store = replace(everything, table=everything.table[here].reset_index(drop=True))
print(f"{store.n_records:,} records in the store")

# %% [markdown]
# ## 2. Report: one store, four grids
#
# The same records, on the grid that each reader asks for. Nothing is stored again.

# %%
healpix = store.at_level(8, uncertainty=False).groupby("cell")["n"].sum()

eea_grid = ReportingGrid.eea(10_000, NORTH_SEA)
eea = store.on_grid(eea_grid, uncertainty=False).groupby("square")["n"].sum()

utm_grid = ReportingGrid.from_bounds("EPSG:32631", 50_000, NORTH_SEA)
utm = store.on_grid(utm_grid, uncertainty=False).groupby("square")["n"].sum()

lon, lat = positions(store.table["cell"], store.level)
rectangles = Counter()
for x, y, n in zip(lon, lat, store.table["n"]):
    rectangles[ices.rectangle_name(x, y)] += n
rectangles = pd.Series(rectangles)

pd.DataFrame([
    ("HEALPix cells of 650 km2", len(healpix), healpix.sum()),
    ("EEA grid, 10 km", len(eea), eea.sum()),
    ("UTM zone 31N, 50 km", len(utm), utm.sum()),
    ("ICES rectangles", len(rectangles), rectangles.sum()),
], columns=["grid", "places with records", "records"])


# %% [markdown]
# **Every grid gives the same total.** No record is lost or counted twice. Which squares
# they fall in is also exact to about a centimetre.

# %%
def square_shapes(grid, squares, size):
    x, y = grid.square_centres()
    corners = [_to_lonlat(grid.crs, x[squares] + dx, y[squares] + dy)
               for dx, dy in ((-size, -size), (size, -size), (size, size), (-size, size))]
    return np.stack([np.column_stack([wrap180(a), b]) for a, b in corners], axis=1)


def rectangle_shapes(names):
    boxes = [ices.rectangle_bounds(name) for name in names]
    return np.array([[(w, s), (e, s), (e, n), (w, n)] for w, s, e, n in boxes])


fig, axes = plt.subplots(2, 2, figsize=(11, 6.8), subplot_kw={"projection": PLATE}, layout="constrained")
panels = [("HEALPix, 650 km2", None, healpix),
          ("EEA grid, 10 km: EU reporting", square_shapes(eea_grid, eea.index.to_numpy(int), 5_000), eea),
          ("UTM 31N, 50 km: a national map", square_shapes(utm_grid, utm.index.to_numpy(int), 25_000), utm),
          ("ICES rectangles: fisheries advice", rectangle_shapes(rectangles.index), rectangles)]
for ax, (title, shapes, values) in zip(axes.flat, panels):
    basemap(ax, extent=[-4, 9, 51, 58], title=title)
    if shapes is None:
        drawn = draw_cells(ax, values.index.to_numpy(), 8, values=values.to_numpy(), cmap=BLUES)
    else:
        drawn = PolyCollection(list(shapes), cmap=BLUES, transform=PLATE, zorder=2)
        drawn.set_array(values.to_numpy(dtype=float))
        ax.add_collection(drawn)
    drawn.set_norm(LogNorm(1, 1000))
fig.colorbar(drawn, ax=axes, label="records since 2010", shrink=0.5, extend="max", format="{x:,.0f}")
plt.show()

# %% [markdown]
# The places differ in size, so do not compare the shades of two maps. More
# records can also mean more observers, not more animals.
#
# ## 3. Compute: change the scale without starting again
#
# Each HEALPix cell is made of exactly four smaller ones, and the number of the large cell
# is the number of the small one divided by four. Going from a local map to a regional one
# is therefore a sum, with nothing to reproject.

# %%
fine = store.at_level(10, uncertainty=False).groupby("cell")["n"].sum()     # 41 km2
for level in (9, 8, 7, 6):
    parent = fine.index.to_numpy(np.uint64) >> np.uint64(2 * (10 - level))
    summed = fine.groupby(parent).sum()
    counted = store.at_level(level, uncertainty=False).groupby("cell")["n"].sum()
    same = np.array_equal(summed.to_numpy(), counted.to_numpy())
    print(f"level {level}: {len(summed):5,} cells, the same as counting again from the records: {same}")


# %% [markdown]
# ## 4. Combine: species, sea depth and fishing
#
# Three sources, made by different people on different grids:
#
# | Source | Made by | Its own grid |
# |---|---|---|
# | species records | OBIS | points |
# | [depth of the sea](https://doi.org/10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f) | GEBCO, on HEALPix from GRID4EARTH | longitude and latitude, 15 seconds |
# | [fishing with beam trawls](https://emodnet.ec.europa.eu/en/human-activities) | ICES and EMODnet | longitude and latitude, 0.05 degree |
#
# Each is put on HEALPix **once**. After that, they join by cell number, like three tables
# that share a key.

# %%
def sea_depth(cells, level):
    """Mean depth of the sea in each cell, in metres; NaN where there is no sea."""
    address = "https://data.grid4earth.eu/converted/gebco-2024/p2026-12-01/gebco-2024_L3_C{}.zarr"
    cells = np.asarray(cells, dtype=np.uint64)
    tile = cells // np.uint64(4 ** (level - 3))

    def read(k):
        source = open_source(address.format(k), "sea_depth", group=f"gebco/{level}")
        return source.lookup("sea_depth", cells[tile == k])

    tiles, out = np.unique(tile), np.full(len(cells), np.nan)
    with ThreadPoolExecutor(8) as pool:
        for k, values in zip(tiles, pool.map(read, tiles)):
            out[tile == k] = values
    return out


trawls = emodnet.read("beam trawls", NORTH_SEA)
fishing = emodnet.to_cells(trawls, 8)

species = {"Phocoena phocoena": "porpoise", "Lagenorhynchus albirostris": "white-beaked dolphin",
           "Balaenoptera acutorostrata": "minke whale"}
counts = store.at_level(8, uncertainty=False)
table = (counts[counts["taxon_name"].isin(species)]
         .pivot_table(index="cell", columns="taxon_name", values="n", aggfunc="sum", fill_value=0)
         .rename(columns=species).rename_axis(columns=None))
table["sea depth, m"] = sea_depth(table.index, 8)
table["beam trawling, kWh/km2"] = 1000 * pd.Series(fishing.mean, index=fishing.cell_ids).reindex(table.index)
table.sort_values("porpoise", ascending=False).head(6).round(0)

# %% [markdown]
# One row per place, one column per source. A missing value for trawling means that no
# effort is published there, which is not the same as no fishing. The fishing figures are
# a yearly mean over the years below.

# %%
print(f"fishing: {trawls.averaged_over}")
print(f"{len(table)} cells have a record of these species; "
      f"{table['beam trawling, kWh/km2'].notna().sum()} of them also have beam trawling")

# %% [markdown]
# ## 5. Feed: EBVs, digital twins and AI
#
# These three need the same thing first: data from many sources, organised in one way, that can
# be read at the right place and scale. That is the part a common store solves. It does **not**
# make the data complete for them: metadata standards, quality checks, corrections for effort and
# expert judgement are still needed.
#
# | | What the store brings | What it does not bring |
# |---|---|---|
# | **EBVs** | what, where and when, on the same cells for every variable | the agreed metadata, and the expert's decision that the data is good enough |
# | **Digital twins** | observations and simulations that join by cell number | a coupling with the model, or its validation |
# | **AI** | images of equal-area pixels, cut without resampling | labels, unbiased samples, training and test sets |
#
# ### Essential Biodiversity Variables
#
# EBVs describe biodiversity by what, where and when. A species cube already has these three axes.
# [Tutorial 08](08_records_to_ebvs.ipynb) computes two of them from this same store.
#
# ### Digital twins
#
# A digital twin of the Earth simulates the past and possible futures, and its maps can be
# joined with observations as in section 4. The Climate DT of
# [Destination Earth](https://destination-earth.eu) is already on HEALPix, but on a
# **sphere**. GPS, satellites and species records use the WGS84 ellipsoid. The same cell
# number is then not the same place:

# %%
latitudes = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0])
cells = nested.lonlat_to_healpix(np.full(6, 3.0), latitudes, np.uint8(10), ellipsoid="WGS84")
on_wgs84 = nested.healpix_to_lonlat(cells, np.uint8(10), ellipsoid="WGS84")[1]
on_sphere = nested.healpix_to_lonlat(cells, np.uint8(10), ellipsoid="sphere")[1]
for y, shift in zip(latitudes, np.abs(on_wgs84 - on_sphere) * 111.2):
    print(f"latitude {y:2.0f}: the same cell number is {shift:4.1f} km away")

# %% [markdown]
# Nothing warns you: the join works, and the values are those of another place. So the
# simulation is moved to WGS84 once (this library and
# [healpix-convert](https://github.com/GRID4EARTH/healpix-convert) do it), and then joins like
# any other source. This is why a store must always say which ellipsoid it uses.
#
# ### Artificial intelligence
#
# Most models that learn from maps expect small square images of the same size. HEALPix
# gives them directly: the cells inside a large cell are numbered one after the other, so
# cutting the sea into images needs **no resampling**, and every pixel has the same area.
#
# Here each image is one large cell (level 5, about 200 km wide) of 32 x 32 small cells, with
# two layers: records of porpoises, and depth of the sea.

# %%
IMAGE, PIXEL = 5, 10
side = 2 ** (PIXEL - IMAGE)

porpoise = store.at_level(PIXEL, uncertainty=False).query("taxon_name == 'Phocoena phocoena'")
porpoise = porpoise.groupby("cell")["n"].sum()
large = np.unique(porpoise.index.to_numpy(np.uint64) >> np.uint64(2 * (PIXEL - IMAGE)))
pixels = (large[:, None] * side**2 + np.arange(side**2, dtype=np.uint64)).astype(np.uint64)

layers = np.stack([porpoise.reindex(pixels.ravel(), fill_value=0).to_numpy(float),
                   sea_depth(pixels.ravel(), PIXEL)])

# the order of the cells inside a large cell: even bits give the column, odd bits the row
number = np.arange(side**2)
column = sum(((number >> 2 * b) & 1) << b for b in range(PIXEL - IMAGE))
row = sum(((number >> 2 * b + 1) & 1) << b for b in range(PIXEL - IMAGE))
images = np.empty((len(large), 2, side, side))
images[:, :, row, column] = layers.reshape(2, len(large), side**2).transpose(1, 0, 2)
print("images, layers, rows, columns:", images.shape)

# %%
most = np.argsort(np.nansum(images[:, 0], axis=(1, 2)))[::-1][:4]
fig, axes = plt.subplots(2, 4, figsize=(11, 5.6), layout="constrained")
for ax_top, ax_low, k in zip(*axes, most):
    x, y = positions(large[[k]], IMAGE)
    a = ax_top.imshow(np.where(images[k, 0] > 0, images[k, 0], np.nan), origin="lower", cmap=BLUES, norm=LogNorm(1, 1000))
    b = ax_low.imshow(images[k, 1], origin="lower", cmap="viridis_r", vmin=0, vmax=100)
    ax_top.set_title(f"around {y[0]:.0f}N, {abs(x[0]):.0f}{'E' if x[0] >= 0 else 'W'}", fontsize=10)
for ax in axes.flat:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#ecece8")
fig.colorbar(a, ax=axes[0], label="porpoise records", extend="max", format="{x:,.0f}")
fig.colorbar(b, ax=axes[1], label="sea depth, m", extend="max")
plt.show()

# %% [markdown]
# The images are turned by about 45 degrees, because HEALPix cells stand on a corner. A model
# does not mind, but a reader should know. Grey is land in the lower row, and no record in the
# upper row. Some land that lies below sea level, as in the Netherlands, has a depth too.
#
# **The images are well organised, not unbiased.** An empty pixel means that nobody reported a porpoise, not
# that there are none. A model trained on these counts would also learn where people look.
#
# ## What to remember
#
# - **Store once.** One table of cells replaces a copy for each grid.
# - **Report on any grid,** with the same total each time.
# - **Compute at any scale,** exactly for counts.
# - **Combine by cell number,** once each source is on the same HEALPix grid. Any grid that
#   everybody shares would allow this. HEALPix adds equal areas, exact changes of scale, and
#   one grid for the whole Earth.
#
# A continuous field, such as temperature, changes a little when it is moved to another grid.
# [Tutorial 04](04_reporting_grids.ipynb) measures by how much, and
# [tutorial 03](03_changing_scale.ipynb) shows how to change the scale of a mean.
