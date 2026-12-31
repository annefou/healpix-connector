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
# # Species records beside a digital twin
#
# A **digital twin** of the Earth is a computer model that shows the climate as it was and as it could
# become. [Destination Earth](https://destination-earth.eu), an initiative of the European Commission,
# runs one: the **Climate DT**. Species records say what people saw, and where. This notebook puts the
# two on the same cells, for the seas around Ireland and the United Kingdom:
#
# 1. open the twin's sea temperature, for the past and for the 2040s;
# 2. see the past, the future and the difference;
# 3. add the species records, by cell number;
# 4. ask how warm the water could become where each species was recorded;
# 5. report the warming on another grid;
# 6. understand the one trap: a sphere is not WGS84.
#
# No account is needed: the small dataset it reads is stored with the notebook.
#
# **What this does, and does not do.** It shows that observations and simulations can be stored and read
# together. It does not predict where any species will go.
#
# ```bash
# pip install "healpix-connector[cube,convert] @ git+https://github.com/annefou/healpix-connector" matplotlib cartopy
# ```

# %%
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from healpix_geo import nested
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.collections import LineCollection

from healpix_connector import cube_files
from healpix_connector.conventions import cell_area_m2
from healpix_connector.reporting import ReportingGrid, build_operator
from healpix_connector.sample import open_source

sys.path.insert(0, ".")
from tutorial_plots import PLATE, basemap, cell_polygons, draw_cells, wrap180

BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cfe5fb", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
REDS = LinearSegmentedColormap.from_list("reds", ["#fdeae6", "#f3ab9c", "#e06a55", "#b92f22", "#6d120d"])
SEAS = [-13.4, 5.4, 48.6, 61.4]

# %% [markdown]
# ## 1. Open the twin
#
# The dataset holds the temperature of the surface water from May to October, as averages over
# two periods: **1990–2014** and **2040–2049**. The second follows a scenario with high emissions
# (SSP3-7.0). It has the same layout as every other dataset in these tutorials, so it opens the same way:

# %%
twin = open_source("extracts/climate-dt-sea-temperature.zarr", "sea_temperature")
cells, LEVEL = twin.cell_ids, twin.depth
past = twin.lookup("sea_temperature", cells, steps=0)
future = twin.lookup("sea_temperature", cells, steps=1)

print(f"{len(cells):,} cells of {cell_area_m2(LEVEL) / 1e6:.0f} km2")
print("source: ", twin.dataset.attrs["source"])
print("changes:", twin.dataset.attrs["changes"])
print("credit: ", twin.dataset.attrs["credit"])

# %% [markdown]
# **Both periods are simulations.** The model's 2010 is not the real 2010: it has the climate of those
# years, not their weather. So compare averages over many years, never a sighting with the model's
# temperature on that day.
#
# ## 2. The past, the 2040s and the difference

# %%
fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.6), subplot_kw={"projection": PLATE}, layout="constrained")
for ax, values, title in zip(axes, (past, future), ("1990–2014", "2040–2049")):
    basemap(ax, extent=SEAS, title=title)
    warm = draw_cells(ax, cells, LEVEL, values=values, cmap="viridis", vmin=9, vmax=19, edgecolor="face", linewidth=0.3)
fig.colorbar(warm, ax=axes[:2], orientation="horizontal", shrink=0.5, extend="both",
             label="surface water, May to October, °C")
basemap(axes[2], extent=SEAS, title="The difference")
more = draw_cells(axes[2], cells, LEVEL, values=future - past, cmap=REDS, vmin=0, vmax=1.6, edgecolor="face", linewidth=0.3)
fig.colorbar(more, ax=axes[2], orientation="horizontal", shrink=0.9, extend="max", label="warmer by, °C")
plt.show()

# %% [markdown]
# On average this sea is this much warmer. No weights are needed, because all cells have the same area:

# %%
print(f"{past.mean():.1f} °C, then {future.mean():.1f} °C: {(future - past).mean():+.1f} °C")
print(f"smallest and largest change in a cell: {(future - past).min():+.1f} and {(future - past).max():+.1f} °C")

monthly = twin.dataset["monthly_mean"].values
names = ["May", "June", "July", "August", "September", "October"]
fig, ax = plt.subplots(figsize=(7, 3.6))
for values, color, name in zip(monthly, ("#2370cd", "#b92f22"), ("1990–2014", "2040–2049")):
    ax.plot(names, values, color=color, linewidth=2, marker="o", markersize=5)
    ax.annotate(name, (5, values[5]), xytext=(9, -3), textcoords="offset points", color="0.2")
ax.set_ylabel("surface water, °C")
ax.set_title("Mean of all the cells, month by month", loc="left", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="0.9")
ax.margins(x=0.12)
plt.show()

# %% [markdown]
# ## 3. Add the species records
#
# The records come from the species cube of [tutorial 05](05_species_cubes.ipynb): whales, dolphins and
# porpoises recorded in [OBIS](https://obis.org). We keep the same years as the past period, and three
# species. The two datasets were made by different people for different reasons. They
# meet by **cell number**:

# %%
CUBE = ("https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/"
        "cubes/european-seas-cetaceans-since-1980/2026-12-30-5")
SPECIES = {"Phocoena phocoena": "Harbour porpoise", "Balaenoptera acutorostrata": "Minke whale",
           "Grampus griseus": "Risso's dolphin"}

counts = cube_files.read(CUBE).select(without="MachineObservation").at_depth(LEVEL, uncertainty=False)
counts = counts[counts["year"].between(1990, 2014) & counts["taxon_name"].isin(SPECIES)]
records = counts.groupby(["cell", "taxon_name"])["n"].sum().unstack(fill_value=0)

climate = pd.DataFrame({"past": past, "future": future}, index=pd.Index(cells, name="cell"))
table = climate.join(records, how="left").fillna(0)
table["warming"] = table["future"] - table["past"]
table[table[list(SPECIES)].sum(axis=1) > 0].head()

# %%
fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.4), subplot_kw={"projection": PLATE}, layout="constrained")
for ax, (species, name) in zip(axes, SPECIES.items()):
    seen = table.index[table[species] > 0].to_numpy(np.uint64)
    basemap(ax, extent=SEAS, title=f"{name}: {len(seen):,} cells")
    drawn = draw_cells(ax, cells, LEVEL, values=table["warming"].to_numpy(), cmap=REDS, vmin=0, vmax=1.6, edgecolor="face", linewidth=0.3)
    x, y = nested.healpix_to_lonlat(seen, np.uint8(LEVEL), ellipsoid="WGS84")
    ax.plot(wrap180(x), np.asarray(y), ".", color="#0e3d7e", markersize=1.3, transform=PLATE, zorder=4)
fig.colorbar(drawn, ax=axes, orientation="horizontal", shrink=0.4, extend="max",
             label="simulated warming, °C. Dots: cells with records, 1990–2014")
plt.show()

# %% [markdown]
# ## 4. How warm could it become there?
#
# For each species, take the cells where it was recorded, and compare their water in the two periods.
# Each cell counts once, however many records it has, so that well-watched places do not dominate:

# %%
BINS = np.arange(10, 20.5, 0.5)
fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.2), sharex=True, layout="constrained")
summary = {}
for ax, (species, name) in zip(axes, SPECIES.items()):
    there = table[table[species] > 0]
    for column, color, label in (("past", "#2370cd", "1990–2014"), ("future", "#b92f22", "2040–2049")):
        share = 100 * np.histogram(there[column], BINS)[0] / len(there)
        ax.stairs(share, BINS, color=color, linewidth=2, label=label)
    ax.set_title(f"{name}: {len(there):,} cells, {int(there[species].sum()):,} records", loc="left", fontsize=10)
    ax.set_ylabel("% of cells")
    ax.spines[["top", "right"]].set_visible(False)
    summary[name] = {"cells": len(there), "1990-2014, °C": there["past"].mean(),
                     "2040-2049, °C": there["future"].mean(), "warmer by, °C": there["warming"].mean()}
axes[0].legend(frameon=False)
axes[-1].set_xlabel("simulated surface water, May to October, °C")
plt.show()
pd.DataFrame(summary).T.round(1)

# %% [markdown]
# **Read this with care.**
#
# - It describes the water in places where people **recorded** the species. It is not the temperature that the
#   species prefers or needs.
# - The records are from the whole year, and the water is from May to October.
# - Animals move. Food, depth and noise matter too.
#
# It is a starting point for a specialist. Once both datasets are on the same cells, it takes a few lines.
#
# ## 5. Report on another grid
#
# The twin's data moves to any grid like any other map. Here, squares of 50 km in the European projection:

# %%
grid = ReportingGrid.from_bounds("EPSG:3035", 50_000, (-13.4, 48.6, 5.4, 61.4))
operator = build_operator(grid, LEVEL)
warming, covered = operator.apply(future - past, cells)
warming[covered < 0.5] = np.nan          # more than half of the square is land or outside
fig, ax = plt.subplots(figsize=(6, 5.4))
drawn = ax.imshow(warming.reshape(grid.n_north, grid.n_east), origin="lower", cmap=REDS, vmin=0, vmax=1.6)
ax.set(xticks=[], yticks=[])
ax.set_title(f"Warming in squares of 50 km: {np.isfinite(warming).sum()} squares", loc="left", fontsize=10)
fig.colorbar(drawn, label="warmer by, °C", extend="max", shrink=0.8)
plt.show()

# %% [markdown]
# ## 6. The one trap: a sphere is not WGS84
#
# The Climate DT is published on HEALPix, but on a **sphere**. Species records, satellites and GPS use
# **WGS84**, which is slightly flattened. The cells have the same numbers, but the same number is
# **another place**:

# %%
one = nested.lonlat_to_healpix(np.array([-6.0]), np.array([57.5]), np.uint8(LEVEL), ellipsoid="WGS84").astype(np.uint64)
some = np.concatenate([one, np.asarray(nested.kth_neighbourhood(one, np.uint8(LEVEL), 1)).ravel().astype(np.uint64)])
some = np.unique(some)


def outline(ids, ellipsoid):
    a, b = nested.vertices(ids, np.uint8(LEVEL), ellipsoid=ellipsoid)
    p = np.stack([wrap180(a), np.asarray(b)], axis=-1)
    return np.concatenate([p, p[:, :1]], axis=1)


fig, axes = plt.subplots(1, 2, figsize=(11.5, 5), layout="constrained", gridspec_kw={"width_ratios": [1, 1.1]})
ax = axes[0]
for ellipsoid, color, name in (("WGS84", "#2370cd", "on WGS84"), ("sphere", "#b92f22", "on a sphere")):
    ax.add_collection(LineCollection(outline(some, ellipsoid), colors=color, linewidths=0.8))
    shape = outline(one, ellipsoid)[0]
    ax.fill(*shape.T, color=color, alpha=0.45, label=f"cell {one[0]} {name}")
ax.autoscale()
ax.set_aspect(1 / np.cos(np.radians(57.5)))
ax.set(xlabel="longitude", ylabel="latitude")
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.set(xlim=(-6.4, -5.5), ylim=(57.22, 57.8))
ax.set_title("The same cell number, twice", loc="left", fontsize=10)

latitude = np.linspace(-90, 90, 181)
number = nested.lonlat_to_healpix(np.zeros(181), latitude, np.uint8(20), ellipsoid="WGS84").astype(np.uint64)
moved = (np.asarray(nested.healpix_to_lonlat(number, np.uint8(20), ellipsoid="sphere")[1])
         - np.asarray(nested.healpix_to_lonlat(number, np.uint8(20), ellipsoid="WGS84")[1]))
axes[1].plot(latitude, np.abs(moved) * 111.2, color="#2370cd", linewidth=2)
axes[1].set(xlabel="latitude", ylabel="distance between the two, km", xticks=range(-90, 91, 30))
axes[1].set_title("How far apart they are", loc="left", fontsize=10)
axes[1].spines[["top", "right"]].set_visible(False)
axes[1].grid(axis="y", color="0.9")
plt.show()

# %% [markdown]
# If somebody joins the two by number **without** converting, nothing fails and no message appears. The
# dataset keeps such a wrong copy, on purpose, to show what happens:

# %%
wrong = twin.lookup("copied_by_number", cells, steps=0) - past
known = np.isfinite(wrong)
print(f"average error {np.abs(wrong[known]).mean():.2f} °C, largest {np.abs(wrong[known]).max():.1f} °C; "
      f"{(~known).sum():,} sea cells get no value at all")

LIMIT = 0.6
DIFFERENCE = LinearSegmentedColormap.from_list("difference", ["#0e3d7e", "#6aabf1", "#eeeeec", "#e06a55", "#6d120d"])
fig, ax = plt.subplots(figsize=(6.4, 6), subplot_kw={"projection": PLATE}, layout="constrained")
basemap(ax, extent=SEAS, title="Error when a sphere is read as WGS84")
drawn = draw_cells(ax, cells[known], LEVEL, values=wrong[known], cmap=DIFFERENCE, vmin=-LIMIT, vmax=LIMIT, edgecolor="face", linewidth=0.3)
fig.colorbar(drawn, label="°C, for 1990–2014", extend="both", shrink=0.8)
plt.show()

# %% [markdown]
# The average error is small here, because the sea changes slowly from place to place. It is largest where
# the temperature changes quickly, and it grows for maps with sharp contrasts, such as air
# temperature in the mountains.
#
# **The conversion is done once,** by whoever prepares the dataset. This one was resampled with
# `healpix_connector.resampling.BilinearConservative`, and the script is in
# [`examples/climate_dt_sea_temperature.py`](https://github.com/annefou/healpix-connector/blob/main/examples/climate_dt_sea_temperature.py).
# If a provider publishes on WGS84, this step disappears for everybody.
#
# ## What to remember
#
# - **Observations and simulations can share one layout.** Then they meet by cell number.
# - **Compare long averages,** because a climate model does not reproduce the weather of a given day.
# - **Check the ellipsoid** before joining. The same number on a sphere is another place.
# - **One model, one run, one scenario:** a study needs several of them.
#
# ## Credit and terms
#
# *This data is created based on data of the European Commission but has been modified by LifeWatch ERIC.*
#
# The source is the
# [Climate DT, generation 2](https://doi.org/10.21957/79c6af3105), model IFS-NEMO. Its
# [terms](https://platform.destine.eu/wp-content/uploads/2024/11/Terms-and-Conditions-for-DestinE-Users-Granted-Upgraded-Access.pdf)
# allow sharing results from which the original cannot be recovered, and not the original itself. So this dataset
# holds only averages over 10 or 25 years. To use the original, ask for upgraded access on the
# [DestinE platform](https://platform.destine.eu).
