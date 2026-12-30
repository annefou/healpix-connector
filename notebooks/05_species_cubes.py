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
# # Use a species cube without downloading it
#
# A **species cube** is a table of counts: how many records of each species, in
# each year, in each place. This notebook opens one that is already online and
# uses it for four things an ecologist might want:
#
# 1. see which species and years it holds;
# 2. map one species;
# 3. count on the official European (EEA) grid;
# 4. find out how far the counts can be trusted, and whom to cite.
#
# The cube holds records of whales, dolphins and porpoises in European seas
# since 1980, read from [OBIS](https://obis.org). No account is needed. To install
# the package, and what the maps need:
#
# ```bash
# pip install "healpix-connector[cube] @ git+https://github.com/annefou/healpix-connector" matplotlib cartopy
# ```
#
# The maps also use `tutorial_plots.py`, which is
# [beside this notebook](https://github.com/annefou/healpix-connector/tree/main/notebooks).
#
# **The counts are records, not animals.** A place with many records may have
# many porpoises, or many observers. Section 5 shows how much that matters.
#
# The address below is a trial copy, which may move. Please do not cite it.

# %%
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from healpix_connector import cube_files
from healpix_connector.reporting import ReportingGrid, _to_lonlat

sys.path.insert(0, ".")
from tutorial_plots import PLATE, basemap, draw_cells, wrap180

CUBE = ("https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/"
        "cubes/european-seas-cetaceans-since-1980/2026-12-30-4")
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# %% [markdown]
# ## 1. Open it
#
# Opening reads only the description. The counts stay online until something
# asks for them, so this takes a second or two whatever the size of the cube.

# %%
ds = xr.open_zarr(f"{CUBE}/cube.zarr", group="counts/10")
print(ds.attrs["title"])
print(f"{ds.sizes['taxon']} taxa x {ds.sizes['time']} years x {ds.sizes['cells']:,} cells")
print("licence:", ds.attrs["license"])

# %% [markdown]
# The last dimension is the place: HEALPix cells of about 6.4 km, all of the
# same area. (`10` in `counts/10` is the depth of the cells; tutorial 01
# explains it.)
#
# Which species have the most records?

# %%
per_taxon = pd.Series(ds["records_all_years"].sum("cells").values.astype(int),
                      index=ds["taxon_name"].values).sort_values(ascending=False)
per_taxon.head(8)

# %% [markdown]
# Some names are not species: `Cetacea` or `Delphinidae` are records that were
# identified only that far. They are kept, under the name they were given.
#
# ## 2. One species, year by year

# %%
SPECIES = "Phocoena phocoena"     # harbour porpoise: try another name from the list
which = int(np.flatnonzero(ds["taxon_name"].values == SPECIES)[0])
one = ds["records"].isel(taxon=which).load()
years = ds["year"].values
per_year = one.sum("cells").values

fig, ax = plt.subplots(figsize=(8, 3.2))
ax.bar(years, per_year, color="#2370cd", width=0.8)
ax.set_title(f"{SPECIES}: records per year", loc="left")
ax.spines[["top", "right"]].set_visible(False)
ax.yaxis.set_major_formatter("{x:,.0f}")
ax.grid(axis="y", color="0.9")
ax.set_axisbelow(True)
plt.show()

# %% [markdown]
# **This is not a population trend.** The jump after 2015 is mostly one network of
# underwater microphones being switched on, as section 5 shows. The last years are
# low because their data has not all arrived yet.
#
# ## 3. Where?

# %%
recent = one.isel(time=years >= 2010).sum("time").values
seen = recent > 0
cells = ds["cell_ids"].values

ax = basemap(extent=[-12, 13, 47, 61], figsize=(8, 7),
             title=f"{SPECIES}: records since 2010, cells of 6.4 km")
drawn = draw_cells(ax, cells[seen], 10, values=recent[seen], cmap=BLUES)
drawn.set_norm(LogNorm(1, 1000))
plt.colorbar(drawn, ax=ax, label="records", shrink=0.6, extend="max", format="{x:,.0f}")
plt.show()

# %% [markdown]
# Each labelled step of the scale is ten times the one before, because a few cells
# hold thousands of records. An
# empty cell means that nothing was recorded there. It does not mean that there
# are no porpoises.
#
# ## 4. On the European grid
#
# Reports to the European Union use the EEA reference grid, not HEALPix. The
# cube also keeps every record on very fine cells, about a centimetre wide, so
# it can be counted again on any grid. For that, read the whole cube:

# %%
cube = cube_files.read(CUBE)
print(f"{cube.n_records:,} records")

NORTH_SEA = (-1.0, 51.0, 9.0, 56.0)       # west, south, east, north
grid = ReportingGrid.eea(10_000, NORTH_SEA)
squares = cube.on_grid(grid, uncertainty=False)
squares = squares[(squares["taxon_name"] == SPECIES) & (squares["year"] >= 2010)]
per_square = squares.groupby(["square", "code"], as_index=False)["n"].sum()
per_square.sort_values("n", ascending=False).head()

# %% [markdown]
# `code` is the official EEA name of the 10 km square, ready for a report.

# %%
east, north = grid.square_centres()
corners = []
for de, dn in ((-5_000, -5_000), (5_000, -5_000), (5_000, 5_000), (-5_000, 5_000)):
    lon, lat = _to_lonlat(grid.crs, east + de, north + dn)
    corners.append(np.column_stack([wrap180(lon), np.asarray(lat, float)]))
shapes = np.stack(corners, axis=1)[per_square["square"].to_numpy(dtype=int)]

ax = basemap(extent=[-2, 10, 50.5, 56.5], figsize=(8, 6),
             title=f"{SPECIES}: records since 2010, EEA squares of 10 km")
drawn = PolyCollection(list(shapes), cmap=BLUES, norm=LogNorm(1, 1000), transform=PLATE, zorder=2)
drawn.set_array(per_square["n"].to_numpy(dtype=float))
ax.add_collection(drawn)
plt.colorbar(drawn, ax=ax, label="records", shrink=0.6, extend="max", format="{x:,.0f}")
plt.show()

# %% [markdown]
# ## 5. How far can I trust a count?
#
# ### Who recorded, and how
#
# `datasets.csv`, beside the cube, lists every source with its number of records:

# %%
sources = pd.read_csv(f"{CUBE}/datasets.csv").sort_values("records", ascending=False)
pd.set_option("display.max_colwidth", 90)
sources[["title", "records"]].head(6)

# %%
share = sources["records"].head(6).sum() / sources["records"].sum()
print(f"{len(sources)} datasets; the six largest hold {share:.0%} of the records")

# %% [markdown]
# Look at the second one. It is a network of underwater microphones off Belgium,
# running since 2014 at about 30 places. It hears porpoises day and night, and gives
# **more than half of all porpoise records since 2010**. That is the dark patch off
# Belgium on both maps, and the jump in the chart of section 2.
#
# So before comparing two places or two years, check who was recording, and how.
# The cube keeps the **type** of each record, so what instruments recorded can be
# left out:

# %%
print(cube.record_types())
people = cube.select(without="MachineObservation")


def by_year(c):
    t = c.table[c.table["taxon_id"].map(c.taxa) == SPECIES]
    return t.groupby("year")["n"].sum().reindex(years, fill_value=0).to_numpy()


rest = by_year(people)
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.bar(years, rest, color="#2370cd", width=0.8, label="everything else, mostly people")
ax.bar(years, by_year(cube) - rest, bottom=rest, color="#c4c4c0", width=0.8, label="instruments")
ax.set_title(f"{SPECIES}: records per year", loc="left")
ax.legend(frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
ax.yaxis.set_major_formatter("{x:,.0f}")
ax.grid(axis="y", color="0.9")
ax.set_axisbelow(True)
plt.show()

# %% [markdown]
# The jump is gone. What is left still is not a trend: people do not look equally
# hard every year either. Leaving instruments out is a choice, not a correction,
# because their records are good data. It depends on your question. The type does
# not say which dataset a record came from; for that, read the records themselves
# (tutorial 01).
#
# A simple protection is to compare a species with **similar species recorded in
# the same way**: its share of all whale and dolphin records, rather than its own
# count. Against published survey maps, the share did better than the count for
# all 12 species tested (`examples/compare_with_waggitt.py`).
#
# ### Where exactly
#
# Many records say how uncertain their position is. The cube turns that into a
# range: `n_certain` counts records that are surely in the square, `n_possible`
# those that may be.

# %%
GERMAN_BIGHT = (6.0, 53.5, 9.0, 55.5)
ranged = cube.on_grid(ReportingGrid.eea(10_000, GERMAN_BIGHT))
ranged = ranged[(ranged["taxon_name"] == SPECIES) & (ranged["year"] == 2021)]
columns = ["code", "n_certain", "n", "n_possible", "n_unknown"]
ranged.sort_values("n", ascending=False)[columns].head(6)

# %% [markdown]
# Here the published count `n` is only one possibility: almost no record is surely
# in its square, and a square may hold more than twice as many.
#
# `n_unknown` counts the records that state no uncertainty. They are counted
# where they were published, and included in `n_possible` but not in
# `n_certain`. If most of a square is `n_unknown`, its range says little.
#
# ### What is missing

# %%
for reason, count in cube.left_out.items():
    print(f"{count:>8,}  {reason}")

# %% [markdown]
# The [description beside the cube](https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/cubes/european-seas-cetaceans-since-1980/2026-12-30-4/README.md)
# also names the datasets that were left out because of their licence. One of
# them covers the Azores, so the sea there looks emptier than it is.
#
# ## 6. Cite the people who collected the data
#
# The counts exist because these datasets were shared. Cite them, not only the
# cube. The licence of this one, CC-BY-NC, does not allow commercial use.

# %%
for _, d in sources.head(3).iterrows():
    print("-", d["citation"], "\n  ", d["url"])

# %% [markdown]
# ## Where to go next
#
# - **Make your own cube** for another area or group:
#   `examples/species_cube_folder.py` made this one.
# - **Look without Python:** the README links to an interactive map of this cube.
# - **Tell us what is missing** in an
#   [issue](https://github.com/annefou/healpix-connector/issues). We would like
#   to know what you tried to do with it.
