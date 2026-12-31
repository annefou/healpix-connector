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
# # From records to Essential Biodiversity Variables
#
# **Essential Biodiversity Variables** (EBVs) are the measurements that scientists agreed on to
# follow how biodiversity changes ([Pereira et al. 2013](https://doi.org/10.1126/science.1229931)).
# They sit between raw data, such as a list of sightings, and the indicators used by policy.
# [GEO BON](https://geobon.org/ebvs/what-are-ebvs/) groups them in six classes:
#
# | EBV class | An EBV in it | What this library can bring |
# |---|---|---|
# | **Species populations** | **Species distributions** | **built below** |
# | **Community composition** | **Taxonomic diversity** | **built below** |
# | Species traits | Morphology | reads [TRY](https://www.try-db.org) exports of plant traits onto cells |
# | **Ecosystem structure** | **Ecosystem vertical profile** | **opened below**, from satellites |
# | Ecosystem functioning | Primary productivity | puts a satellite product on the same cells, if you have one |
# | Genetic composition | Genetic diversity | nothing yet |
#
# This notebook builds two of them from **one** store, on the **same cells and years**, then
# delivers one on another grid without starting again. It ends with a third, from a published study
# that used this library on satellite data: another class, but the **same way of storing it**.
#
# **What this does, and does not do.** It shows that one store can hold the data for several EBVs, on
# the same cells and years. The result is not a finished EBV. That also needs GEO BON's metadata, and
# an expert to decide whether the records, which depend on where people looked, are good enough.
#
# ```bash
# pip install "healpix-connector[cube] @ git+https://github.com/annefou/healpix-connector" matplotlib cartopy
# ```

# %%
import sys
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from matplotlib.colors import LinearSegmentedColormap

from healpix_connector import cube_files
from healpix_connector.conventions import cell_area_m2
from healpix_connector.dggs_zarr import dggs_attrs
from healpix_connector.reporting import ReportingGrid, build_operator
from healpix_connector.richness import richness, species_name

sys.path.insert(0, ".")
from tutorial_plots import PLATE, basemap, draw_cells

BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cfe5fb", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

# %% [markdown]
# ## 1. The store
#
# The species cube of [tutorial 05](05_species_cubes.ipynb): whales, dolphins and porpoises in
# European seas, from [OBIS](https://obis.org). Leave out what instruments recorded, because
# microphones were added in a few places and would look like a change in nature.

# %%
CUBE = ("https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/"
        "cubes/european-seas-cetaceans-since-1980/2026-12-30-5")
cube = cube_files.read(CUBE).select(without="MachineObservation")
print(f"{cube.n_records:,} records, {len(cube.provenance.get('datasets', []))} source datasets")

# %% [markdown]
# ## 2. Choose where, when and what
#
# An EBV is a cube with three axes: **where** (cells), **when** (periods) and **what** (here,
# species). We use cells of about 100 km and four periods of ten years.

# %%
LEVEL = 6
PERIODS = [(1985, 1994), (1995, 2004), (2005, 2014), (2015, 2024)]
SPECIES = {"Phocoena phocoena": "Harbour porpoise", "Delphinus delphis": "Common dolphin",
           "Lagenorhynchus albirostris": "White-beaked dolphin", "Tursiops truncatus": "Bottlenose dolphin"}
ENOUGH = 50        # fewer records than this in a cell and period: no value

print(f"each cell: {cell_area_m2(LEVEL) / 1e6:,.0f} km2")


def period(first, last):
    years = cube.table["year"].between(first, last)
    return replace(cube, table=cube.table[years].reset_index(drop=True))


# %% [markdown]
# ## 3. EBV 1: species distributions
#
# *Class: species populations.*
#
# A plain count grows when more people look. So for each species we take its **share of all the
# whales, dolphins and porpoises recorded** in the same cell and period. Cells with fewer than 50
# records get no value, which is different from zero.
#
# ## 4. EBV 2: taxonomic diversity
#
# *Class: community composition.*
#
# The number of species expected in 50 records, from the same table.
# [Tutorial 07](07_species_richness.ipynb) explains why this is fairer than the number of species
# recorded.
#
# Both are computed in one pass over the periods:

# %%
shares, diversity, records = [], [], []
for first, last in PERIODS:
    part = period(first, last)
    t = part.at_depth(LEVEL, uncertainty=False)
    t["species"] = t["taxon_name"].map(species_name)
    t = t[t["species"].notna()]
    per_species = t.pivot_table(index="cell", columns="species", values="n", aggfunc="sum", fill_value=0)
    total = per_species.sum(axis=1)
    kept = total >= ENOUGH
    shares.append(per_species.reindex(columns=list(SPECIES), fill_value=0).div(total, axis=0)[kept])
    diversity.append(richness(part, LEVEL, sample=ENOUGH).set_index("cell")["expected"])
    records.append(total)

cells = np.unique(np.concatenate([s.index.to_numpy(np.uint64) for s in shares]))
print(f"{len(cells)} cells have enough records in at least one period, "
      f"{len(set.intersection(*(set(s.index) for s in shares)))} in all four")

# %% [markdown]
# ## 5. One file for both
#
# The two EBVs share their cells and their periods, so they fit in one dataset. It says
# which grid and ellipsoid it uses, the dates, the EBV class and name, the method and the source. This is
# not GEO BON's full metadata.

# %%
start = np.array([f"{a}-01-01" for a, _ in PERIODS], "datetime64[ns]")
end = np.array([f"{b + 1}-01-01" for _, b in PERIODS], "datetime64[ns]")

ebv = xr.Dataset(
    {
        "species_distribution": (
            ("entity", "time", "cells"),
            np.stack([[s[name].reindex(cells) for s in shares] for name in SPECIES]).astype("float32"),
            {"ebv_class": "Species populations", "ebv_name": "Species distributions", "units": "1",
             "long_name": "share of all cetacean records identified to species"}),
        "taxonomic_diversity": (
            ("time", "cells"), np.stack([d.reindex(cells) for d in diversity]).astype("float32"),
            {"ebv_class": "Community composition", "ebv_name": "Taxonomic/phylogenetic diversity",
             "units": "1", "long_name": f"species expected in {ENOUGH} records (Hurlbert 1971)"}),
        "records": (
            ("time", "cells"), np.stack([r.reindex(cells, fill_value=0) for r in records]).astype("int32"),
            {"units": "1", "long_name": "records identified to species, the effort behind the values"}),
        "time_bnds": (("time", "bnds"), np.stack([start, end], axis=1)),
    },
    coords={"cell_ids": ("cells", cells), "entity": list(SPECIES),
            "time": ("time", start, {"bounds": "time_bnds"})},
    attrs={**dggs_attrs(LEVEL), "title": "Two EBVs for cetaceans in European seas",
           "source": f"species cube from OBIS records, {CUBE}",
           "comment": "Records, not abundance. Machine observations left out."},
)
ebv

# %%
fig, ax = plt.subplots(2, 2, figsize=(11, 7.4), subplot_kw={"projection": PLATE},
                       layout="constrained")
name = "Phocoena phocoena"
for row, (variable, title, top) in enumerate([
        (ebv["species_distribution"].sel(entity=name), f"{SPECIES[name]}: share of the records", 1.0),
        (ebv["taxonomic_diversity"], f"Species expected in {ENOUGH} records", 6.0)]):
    for column, k in enumerate((1, 3)):
        values = variable.isel(time=k).to_numpy()
        ok = np.isfinite(values)
        a = basemap(ax[row, column], extent=[-14, 13, 43, 63], title=f"{title}, {PERIODS[k][0]}-{PERIODS[k][1]}")
        drawn = draw_cells(a, cells[ok], LEVEL, values=values[ok], cmap=BLUES, vmin=0, vmax=top)
    fig.colorbar(drawn, ax=ax[row], shrink=0.8, extend="max" if row else "neither")
plt.show()

# %% [markdown]
# Read the two rows together: where porpoises are nearly all of the records, the diversity is low.
# Because both EBVs use the same cells, that comparison needs no further work.
#
# **A difference between two periods is not yet a trend.** The sources change from one period to
# the next, and so do the people who look. A change is only worth studying in cells that have
# enough records every time:

# %%
always = np.isfinite(ebv["taxonomic_diversity"]).all("time").to_numpy()
summary = pd.DataFrame({
    f"{a}-{b}": [ebv["species_distribution"].isel(entity=i, time=k).values[always].mean() for i in range(len(SPECIES))]
    + [ebv["taxonomic_diversity"].isel(time=k).values[always].mean(), ebv["records"].isel(time=k).values[always].sum()]
    for k, (a, b) in enumerate(PERIODS)
}, index=[f"{v}, share" for v in SPECIES.values()] + ["species expected in 50 records", "records behind these"])
print(f"mean over the {always.sum()} cells with enough records in all periods; no weights, as all cells have the same area")
summary.round(2)

# %% [markdown]
# ## 6. The same EBV on another grid
#
# The [EBV Data Portal](https://portal.geobon.org) of GEO BON distributes files with four
# dimensions: `lon`, `lat`, `time` and `entity`. These are rows and columns, not HEALPix cells. So
# compute the same variable again from the store, on the European grid at 100 km:

# %%
grid = ReportingGrid.eea(100_000, (-14.0, 43.0, 13.0, 63.0))
x, y = grid.square_centres()
xs, ys = np.unique(x), np.unique(y)
on_eea = np.full((len(SPECIES), len(PERIODS), len(ys), len(xs)), np.nan, dtype="float32")
for k, (first, last) in enumerate(PERIODS):
    t = period(first, last).on_grid(grid, uncertainty=False)
    t["species"] = t["taxon_name"].map(species_name)
    t = t[t["species"].notna()]
    n = t.pivot_table(index="square", columns="species", values="n", aggfunc="sum", fill_value=0)
    share = n.reindex(columns=list(SPECIES), fill_value=0).div(n.sum(axis=1), axis=0)[n.sum(axis=1) >= ENOUGH]
    square = share.index.to_numpy(int)
    on_eea[:, k, np.searchsorted(ys, y[square]), np.searchsorted(xs, x[square])] = share.to_numpy().T

xr.DataArray(on_eea, dims=("entity", "time", "y", "x"),
             coords={"entity": list(SPECIES), "time": start, "y": ys, "x": xs},
             name="species_distribution", attrs={"crs": grid.crs, "ebv_name": "Species distributions"})

# %% [markdown]
# The HEALPix version and this one come from the same records. If the portal, a ministry or a
# colleague asks for a third grid, only `grid` changes.
#
# To publish it on the portal, this array still has to be written as an EBV netCDF file with its
# metadata, for example with GEO BON's R package [ebvcube](https://cran.r-project.org/package=ebvcube).
# This library does not do that step, and we have not tested it.
#
# ## 7. A third EBV, from satellites
#
# *Class: ecosystem structure.*
#
# [This study of the Beni lowlands](https://annefou.github.io/beni-canopy-height-ebv/) in Bolivia
# ([doi:10.5281/zenodo.23120434](https://doi.org/10.5281/zenodo.23120434)) prepared a dataset for the
# EBV *Ecosystem Vertical Profile*: how high the forest is, and how its leaves and branches are spread
# from the ground to the top. The height comes from ESA's BIOMASS radar and the profile from NASA's
# GEDI laser.
#
# It has nothing in common with whales, except how it is stored: numbered HEALPix cells on WGS84, in
# Zarr. So the same tools read it:

# %%
BENI = ("https://raw.githubusercontent.com/annefou/beni-canopy-height-ebv/v0.1.0/results/"
        "beni_ecosystem_vertical_profile.zarr/measurements/canopy_height/11")
FOREST_LEVEL = 11


def beni(name):
    return zarr.open_array(f"{BENI}/{name}", mode="r")[:]


forest = beni("cell_ids")
height = beni("ecosystem_height")
profile = beni("relative_vertical_profile")
bins = beni("height_bin")
print(f"{len(forest):,} forest cells of {cell_area_m2(FOREST_LEVEL) / 1e6:.0f} km2, "
      f"{np.isfinite(height).sum():,} with a height, {np.isfinite(profile).all(axis=1).sum():,} with a profile")

# %% [markdown]
# And the same step puts it on a local grid, here squares of 10 km in UTM zone 20 South:

# %%
utm = ReportingGrid.from_bounds("EPSG:32720", 10_000, (-67.5, -15.5, -64.5, -12.5))
mean, covered = build_operator(utm, FOREST_LEVEL).apply(height, forest)
mean[covered < 0.1] = np.nan          # too little forest with a height in the square

GREENS = LinearSegmentedColormap.from_list("greens", ["#d9f0d3", "#7fbf7b", "#1b7837", "#00441b"])
fig = plt.figure(figsize=(12, 4.6), layout="constrained")
left, middle, right = fig.add_gridspec(1, 3, width_ratios=[1.1, 1, 0.8])
ax = fig.add_subplot(left, projection=PLATE)
ok = np.isfinite(height)
basemap(ax, extent=[-67.6, -64.4, -15.6, -12.4], title="Forest height, HEALPix cells")
draw_cells(ax, forest[ok], FOREST_LEVEL, values=height[ok], cmap=GREENS, vmin=0, vmax=30)
ax = fig.add_subplot(middle)
km = utm.resolution_m
drawn = ax.imshow(mean.reshape(utm.n_north, utm.n_east), origin="lower", cmap=GREENS, vmin=0, vmax=30)
ax.set(xticks=[], yticks=[])
ax.set_title("The same, UTM squares of 10 km", fontsize=10)
fig.colorbar(drawn, ax=ax, label="height, m", extend="max", shrink=0.8)
ax = fig.add_subplot(right)
ax.barh(bins, np.nanmean(profile, axis=0), height=4.4, color="#1b7837")
ax.set(ylim=(0, 45), xlabel="% of leaves and branches", ylabel="height above ground, m")
ax.set_title("Vertical profile, mean of all cells", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)
plt.show()

# %% [markdown]
# The study says what is still missing: one season of radar, no measurements on the ground, and a
# profile of leaves and branches rather than of biomass. The radar heights are about 3 m lower than the
# laser heights on average.
#
# ## 8. What an expert still has to decide
#
# For the first two EBVs:
#
# - **Is the effort good enough?** The share corrects for *how many* records there are, not for *how*
#   or *by whom* they were made. The variable `records` is in the file so that it can be judged.
# - **Is a share the right measure?** It says how common a species is among cetacean records. It is not
#   the number of animals, nor the probability that the species is there.
# - **Are the cells the right size?** Change `LEVEL` and run the notebook again: nothing else depends on it.
