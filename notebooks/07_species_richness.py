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
# # Where are the most species, or the most observers?
#
# A map of **species richness**, the number of species in each place, is one of the
# most common maps in ecology, and one of the easiest to get wrong. This notebook
# makes one for whales, dolphins and porpoises in European seas, shows why it
# misleads, and makes a fairer one.
#
# It uses the online cube of tutorial 05. To install what it needs:
#
# ```bash
# pip install "healpix-connector[cube] @ git+https://github.com/annefou/healpix-connector" matplotlib cartopy
# ```
#
# The maps also use `tutorial_plots.py`, which is
# [beside this notebook](https://github.com/annefou/healpix-connector/tree/main/notebooks).

# %%
import sys

import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from healpix_connector import cube_files
from healpix_connector.conventions import cell_area_m2
from healpix_connector.richness import richness, species_name

sys.path.insert(0, ".")
from tutorial_plots import PLATE, draw_cells, equal_area

CUBE = ("https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/"
        "cubes/european-seas-cetaceans-since-1980/2026-12-30-4")
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# %% [markdown]
# ## 1. Choose the records
#
# Leave out what instruments recorded: a microphone that hears one species all day
# would hide the others (tutorial 05). Records identified only as "a dolphin" are
# not used either, because they cannot be counted as a species.

# %%
cube = cube_files.read(CUBE).select(without="MachineObservation")
species = {species_name(name) for name in cube.taxa.values()} - {None}
identified = sum(n for k, n in cube.table.groupby("taxon_id")["n"].sum().items() if species_name(cube.taxa[k]))
print(f"{len(species)} species; {identified / cube.n_records:.0%} of the records are identified to species")

# %% [markdown]
# ## 2. Count the species in each cell
#
# A larger area holds more species, so places can be compared only if their areas
# are the same. HEALPix cells are. On a grid of one degree by one degree, a square
# in the north of Norway would have less than half the area of one in Spain, and
# would seem poorer for that reason alone.

# %%
LEVEL = 6
print(f"each cell: {cell_area_m2(LEVEL) / 1e6:,.0f} km2, everywhere")
table = richness(cube, LEVEL)
table.sort_values("species", ascending=False).head()

# %% [markdown]
# `species` is the number of species recorded. `expected` is explained in section 4.
#
# ## 3. The trap
#
# Plot the number of species in each cell against its number of records:

# %%
fig, ax = plt.subplots(figsize=(6.5, 4))
ax.scatter(table["records"], table["species"], s=14, color="#2370cd", alpha=0.35, linewidth=0)
ax.set_xscale("log")
ax.set_xticks([1, 10, 100, 1000, 10000], ["1", "10", "100", "1,000", "10,000"])
ax.minorticks_off()
ax.set_xlabel("records in the cell")
ax.set_ylabel("species in the cell")
ax.set_title("Each dot is a cell of the same area", loc="left", fontsize=10)
ax.grid(color="0.92")
ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
plt.show()


def rank_correlation(a, b):
    return a.rank().corr(b.rank())


raw = rank_correlation(table["species"], table["records"])
print(f"rank correlation {raw:.2f} (1 would mean: the more records, the more species, always)")

# %% [markdown]
# **The number of species mostly follows the number of records.** A map of it is, to a
# large extent, a map of where people looked.
#
# ## 4. A fairer comparison
#
# Suppose that every cell had only 50 records, drawn at random from the ones it has.
# How many species would they contain, on average? This number is called ES(50), for
# *expected species*. It has an exact formula ([Hurlbert 1971](https://doi.org/10.2307/1934145)),
# so nothing has to be drawn. Cells with fewer than 50 records have no value: there is
# too little to judge them.

# %%
judged = table[table["expected"].notna()]
fair = rank_correlation(judged["expected"], judged["records"])
same = rank_correlation(judged["species"], judged["records"])
print(f"{len(judged)} of {len(table)} cells have 50 records or more. In these cells, the rank correlation with records is")
print(f"  {same:5.2f} for the number of species recorded")
print(f"  {fair:5.2f} for the number expected in 50 records")

# %% [markdown]
# ## 5. The two maps

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 6), subplot_kw={"projection": equal_area(5, 52)}, layout="constrained")
for ax, column, title in ((axes[0], "species", "Species recorded"),
                          (axes[1], "expected", "Species expected in 50 records")):
    ax.set_extent([-27, 32, 28, 74], crs=PLATE)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#d4d4d0", edgecolor="0.5",
                   linewidth=0.4, zorder=3)
    kept = table[table[column].notna()]
    drawn = draw_cells(ax, kept["cell"], LEVEL, values=kept[column], cmap=BLUES, vmin=1, vmax=kept[column].max())
    ax.set_title(title, loc="left", fontsize=11)
    fig.colorbar(drawn, ax=ax, orientation="horizontal", shrink=0.7, label="species")
plt.show()

# %% [markdown]
# Land is drawn over the cells. White sea has no records on the left, and fewer than
# 50 on the right.
#
# On the left, the darkest cells are around the Azores and other places with a great
# many records. On the right, the coast from Belgium to Germany turns pale. The two maps
# have their own scales, so compare the patterns and not the shades. This is the cell
# off the south of the Netherlands:

# %%
from healpix_geo import nested

cell = nested.lonlat_to_healpix(np.array([4.0]), np.array([51.6]), np.uint8(LEVEL), ellipsoid="WGS84")[0]
here = cube.at_depth(LEVEL, uncertainty=False).query("cell == @cell")
porpoises = here.loc[here["taxon_name"].map(species_name) == "Phocoena phocoena", "n"].sum()
print(table[table["cell"] == cell].to_string(index=False))
print(f"\nporpoises are {porpoises / here['n'].sum():.0%} of its records")

# %% [markdown]
# Many species were recorded there at least once, over nearly fifty years and thousands
# of records. But almost every record is a porpoise.
#
# How different are the two answers? Compare the ten highest cells of each:

# %%
top_raw = set(judged.nlargest(10, "species")["cell"])
top_fair = set(judged.nlargest(10, "expected")["cell"])
print(f"{len(top_raw & top_fair)} of the ten cells with the most species recorded "
      "are also among the ten with the most expected")

# %% [markdown]
# ## 6. How far can this be trusted?
#
# ES(50) removes the effect of **how many** records there are. It does not remove the
# effect of **how they were made**:
#
# - It treats records as independent sightings drawn at random. They are not. A survey
#   that notes the same porpoises every day lowers the value of its cell, and a project
#   that studies one rare species changes it too.
# - It says how **evenly** records are shared between species, as much as how many
#   species there are. A cell with 20 species, one of which has nearly all the records,
#   gets a low value.
# - Strandings count as records at the coast, wherever the animal lived (tutorial 06).
# - Some records may be misidentified, and one mistake is enough to add a species.
#
# So read the right-hand map as "a mixed community was recorded here", and not as a
# ranking. Does the size of the sample or of the cells change the picture?

# %%
for level in (5, 6, 7):
    for sample in (20, 50, 100):
        r = richness(cube, level, sample=sample)
        r = r[r["expected"].notna()]
        print(f"cells of {cell_area_m2(level) ** 0.5 / 1000:4.0f} km, sample of {sample:3d}: {len(r):4d} cells, "
              f"correlation with records {rank_correlation(r['expected'], r['records']):5.2f}")

# %% [markdown]
# With every choice, the link with the number of records is far weaker than the 0.8 of
# the plain count.
#
# ## 7. Cite the data
#
# Cite the source datasets in
# [`datasets.csv`](https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/cubes/european-seas-cetaceans-since-1980/2026-12-30-4/datasets.csv).
# The cube is CC-BY-NC, and at a trial address that may move.
#
# ## Your turn
#
# Try another group of species: `examples/species_cube_folder.py` shows how to make a
# cube, and `richness` works on any of them. If something looks wrong to you, please
# tell us in an [issue](https://github.com/annefou/healpix-connector/issues).
