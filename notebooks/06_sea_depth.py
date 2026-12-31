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
# # How deep is the water where whales and dolphins are recorded?
#
# This notebook combines two datasets that were made by different people, for
# different reasons, and are both online:
#
# - the **species cube** of tutorial 05: records of whales, dolphins and
#   porpoises in European seas since 1980, from [OBIS](https://obis.org);
# - the **depth of the sea**, from the [GEBCO 2024 grid](https://doi.org/10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f),
#   which GRID4EARTH has put on HEALPix.
#
# Because both use the same HEALPix cells, there is no map to reproject and
# nothing to interpolate. A record and a depth belong together when their
# **cell number** is the same.
#
# To install what this needs:
#
# ```bash
# pip install "healpix-connector[cube] @ git+https://github.com/annefou/healpix-connector" matplotlib
# ```

# %%
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from healpix_connector import cube_files
from healpix_connector.sample import open_source

CUBE = ("https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/"
        "cubes/european-seas-cetaceans-since-1980/2026-12-30-5")
SEA_DEPTH = "https://data.grid4earth.eu/converted/gebco-2024/p2026-12-01/gebco-2024_L3_C{tile}.zarr"

# %% [markdown]
# ## 1. The records
#
# Tutorial 05 showed that one network of underwater microphones, in shallow water
# off Belgium, gives more than half of the recent porpoise records. Here it would
# answer the question by itself, so leave out what instruments recorded, and count
# the rest on cells of about 6.4 km.

# %%
LEVEL = 10
cube = cube_files.read(CUBE).select(without="MachineObservation")
counts = cube.at_level(LEVEL, uncertainty=False)
print(f"{counts['n'].sum():,} records in {counts['cell'].nunique():,} cells")

# %% [markdown]
# ## 2. The depth of the sea in those cells
#
# The depths are stored in tiles, one for each large HEALPix cell of level 3. The
# number of a small cell says which large cell it is in: each level divides a cell
# in four, so going up one level divides the number by four. That tells us which
# tiles to read, without searching.

# %%
def sea_depth(cells, level):
    """Mean depth of the sea in each cell, in metres; NaN where there is no sea."""
    cells = np.asarray(cells, dtype=np.uint64)
    tile = cells // np.uint64(4 ** (level - 3))

    def read(k):
        source = open_source(SEA_DEPTH.format(tile=k), "sea_depth", group=f"gebco/{level}")
        return source.lookup("sea_depth", cells[tile == k])

    tiles = np.unique(tile)
    out = np.full(len(cells), np.nan)
    with ThreadPoolExecutor(8) as pool:
        for k, values in zip(tiles, pool.map(read, tiles)):
            out[tile == k] = values
    return out


counts["depth_m"] = sea_depth(counts["cell"], LEVEL)
at_sea = counts[counts["depth_m"].notna()]
print(f"{at_sea['n'].sum() / counts['n'].sum():.1%} of the records are in a cell with sea in it")

# %% [markdown]
# That was the whole combination of the two datasets.
#
# ## 3. Species by species
#
# For each species, the depth that half of its records do not exceed (the
# median), and the range that holds the middle half of them.

# %%
SPECIES = {
    "Phocoena phocoena": "Harbour porpoise", "Tursiops truncatus": "Bottlenose dolphin",
    "Lagenorhynchus albirostris": "White-beaked dolphin", "Balaenoptera acutorostrata": "Minke whale",
    "Megaptera novaeangliae": "Humpback whale", "Delphinus delphis": "Common dolphin",
    "Globicephala melas": "Long-finned pilot whale", "Balaenoptera physalus": "Fin whale",
    "Stenella coeruleoalba": "Striped dolphin", "Physeter macrocephalus": "Sperm whale",
    "Ziphius cavirostris": "Cuvier's beaked whale",
}


def quartiles(table):
    t = table.sort_values("depth_m")
    position = t["n"].cumsum() / t["n"].sum()
    return [t["depth_m"].to_numpy()[np.searchsorted(position, q)] for q in (0.25, 0.5, 0.75)]


rows = [(common, int((t := at_sea[at_sea["taxon_name"] == name])["n"].sum()), *quartiles(t))
        for name, common in SPECIES.items()]
result = pd.DataFrame(rows, columns=["species", "records", "quarter", "median", "three quarters"])
result = result.sort_values("median", ignore_index=True)
result.round(0)

# %%
fig, ax = plt.subplots(figsize=(8, 4.6))
y = np.arange(len(result))[::-1]
ax.hlines(y, result["quarter"], result["three quarters"], color="#9dc8f7", linewidth=7)
ax.plot(result["median"], y, "o", color="#1757ac", markersize=8)
for i, row in zip(y, result.itertuples()):
    ax.annotate(f"{row.median:,.0f} m", (row.median, i), xytext=(0, 8), textcoords="offset points",
                ha="center", fontsize=8, color="0.25")
ax.set_yticks(y, result["species"])
ax.set_xscale("log")
ax.set_xticks([10, 30, 100, 300, 1000, 3000], ["10", "30", "100", "300", "1,000", "3,000"])
ax.minorticks_off()
ax.set_ylim(-0.6, len(result) - 0.2)
ax.set_xlabel("depth of the sea where they were recorded (m)")
ax.set_title("Dot: median. Bar: middle half of the records", loc="left", fontsize=10)
ax.grid(axis="x", color="0.9")
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.tick_params(axis="y", length=0)
plt.show()

# %% [markdown]
# The order is the one a whale biologist would expect: porpoises and bottlenose
# dolphins in shallow coastal water, sperm and beaked whales over the deep slope.
# The scale is not even: each labelled step is about three times the one before.
#
# This is the depth of the **sea**, not the depth at which the animal was
# swimming.
#
# ## 4. Is it the animals, or the observers?
#
# Most people look for whales from the coast or near it, so there are far more
# records in shallow water than in deep water. To take this into account, ask
# another question:
# **of all the whales and dolphins recorded at a given depth, which share is this
# species?**

# %%
edges = [0, 20, 50, 100, 200, 1000, 2000, 6500]
names = ["0-20", "20-50", "50-100", "100-200", "200-1,000", "1,000-2,000", "over 2,000"]
zone = pd.cut(at_sea["depth_m"], edges, labels=names)
everyone = at_sea.groupby(zone, observed=False)["n"].sum()
everyone.rename("records of all species")

# %%
shown = ["Phocoena phocoena", "Delphinus delphis", "Physeter macrocephalus"]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True, sharex=True)
for ax, name in zip(axes, shown):
    mine = at_sea["taxon_name"] == name
    share = at_sea[mine].groupby(zone[mine], observed=False)["n"].sum() / everyone
    ax.barh(names, 100 * share, color="#2370cd", height=0.75)
    ax.set_title(SPECIES[name], loc="left", fontsize=10)
    ax.set_xticks([0, 20, 40], ["0", "20 %", "40 %"])
    ax.grid(axis="x", color="0.9")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].invert_yaxis()
axes[0].set_ylabel("depth of the sea (m)")
fig.supxlabel("share of all whale, dolphin and porpoise records at that depth", fontsize=10)
fig.tight_layout()
plt.show()

# %% [markdown]
# The pattern holds. Porpoises make up about half of the records in shallow water
# and almost none beyond the edge of the continental shelf, near 200 m. Sperm
# whales are the reverse. Common dolphins are found at every depth.
#
# This removes the effect of *how many* people looked at each depth. It does not
# remove differences in *how* they looked: a small porpoise is harder to see from
# a ship offshore than a sperm whale.
#
# ## 5. Does the size of the cells matter?
#
# A cell of 6.4 km on a steep slope holds both shallow and deep water, and its
# mean depth is neither. The depths are also there on finer cells, and the cube
# can be counted again on them. At level 12, cells are about 1.6 km wide:

# %%
fine = cube.at_level(12, uncertainty=False)
fine["depth_m"] = sea_depth(fine["cell"], 12)
print(f"{fine.loc[fine['depth_m'].notna(), 'n'].sum() / fine['n'].sum():.1%} of the records are in a cell with sea in it")
fine = fine[fine["depth_m"].notna()]
finer = {common: quartiles(fine[fine["taxon_name"] == name])[1] for name, common in SPECIES.items()}
result.assign(**{"median, 1.6 km cells": result["species"].map(finer)})[
    ["species", "median", "median, 1.6 km cells"]].round(0)

# %% [markdown]
# The order hardly changes, but some values do, most of all for species that live
# along the steep edge of the shelf. Treat the depth of those species as "a few
# hundred metres", not as a number to quote.
#
# Finer is not always better. About two thirds of these records do not state how
# exact their position is, and a position that is wrong by 5 km is wrong in any
# cell size.
#
# ## 6. What this does not say
#
# - **Strandings are included.** An animal found dead on a beach is recorded in
#   shallow water, wherever it lived. This is the likely reason for records of
#   deep-water species close to the shore:

# %%
for name in ("Ziphius cavirostris", "Stenella coeruleoalba", "Globicephala melas"):
    t = at_sea[at_sea["taxon_name"] == name]
    print(f"{SPECIES[name]:>24}: {t.loc[t['depth_m'] <= 20, 'n'].sum() / t['n'].sum():.0%} "
          "of the records in less than 20 m of water")

# %% [markdown]
#   The type of record does not separate them, because a stranding seen by a
#   person is also a `HumanObservation`.
# - **Records are not animals.** One animal can be recorded many times.
# - **It describes these records,** not a preference of the species. For that, you
#   need surveys that also note where nothing was seen.
#
# ## 7. Cite the data
#
# - Records: the source datasets in
#   [`datasets.csv`](https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/cubes/european-seas-cetaceans-since-1980/2026-12-30-5/datasets.csv)
#   (the cube is CC-BY-NC, and at a trial address that may move).
# - Depth: GEBCO Compilation Group (2024), GEBCO 2024 Grid,
#   [doi:10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f](https://doi.org/10.5285/1c44ce99-0a0d-5f4f-e063-7086abc0ea0f).
#   Not to be used for navigation.
#
# ## Your turn
#
# Change `SPECIES`, or replace the depth by another HEALPix dataset: the function
# in section 2 is all that depends on it. If you try it, we would like to hear
# about it in an [issue](https://github.com/annefou/healpix-connector/issues).
