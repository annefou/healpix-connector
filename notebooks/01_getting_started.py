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
# # Putting occurrence records on the grid
#
# [Tutorial 00](00_store_once.ipynb) shows what the library is for. This one teaches the four things every
# other notebook assumes: what a **depth** is, how to ask for a **region**, what
# a **connector** gives back, and what you have to **cite**.
#
# It uses OBIS because it needs no account and no API key. The same shape works
# for GBIF and for any Darwin Core Archive.
#
# Run it with:
#
# ```bash
# pixi run -e notebooks jupyter lab notebooks/01_getting_started.ipynb
# ```

# %%
from healpix_connector import conventions
from healpix_connector.connectors import obis
from healpix_connector.region import Region

# %% [markdown]
# ## 1. Resolution is a depth, and every cell is the same size
#
# HEALPix divides the sphere into 12 base cells and then splits each into four,
# again and again. The number of splits is the **depth**. There is no `nside`
# argument anywhere in this library: say depth, and remember `nside = 2**depth`
# if you meet one elsewhere.
#
# The property that matters for biodiversity work is that the cells are
# **equal-area** -- not approximately, exactly, and on the WGS84 ellipsoid
# rather than on a sphere. A count per cell is therefore already a density, at
# every latitude, with no correction.

# %%
for depth in (6, 8, 10, 12):
    area_km2 = conventions.cell_area_m2(depth) / 1e6
    n_cells = 12 * 4**depth
    print(f"depth {depth:2d}:  {n_cells:>12,} cells   {area_km2:>10,.2f} km2 each")

# %% [markdown]
# Compare that with the grid most environmental data arrives on. A 0.05 degree
# lon/lat box -- the resolution EMODnet publishes fishing intensity at -- shrinks
# steadily as you go north:

# %%
import numpy as np

R = conventions._AUTHALIC_RADIUS_M
step = 0.05
for lat in (0, 30, 45, 60, 75):
    # area of a lon/lat box = R^2 * dlon * (sin(lat2) - sin(lat1))
    box_km2 = (
        R**2
        * np.radians(step)
        * (np.sin(np.radians(lat + step)) - np.sin(np.radians(lat)))
        / 1e6
    )
    print(f"lat {lat:2d} deg:  {box_km2:6.2f} km2")

# %% [markdown]
# Nearly a factor of four between the equator and 75 degrees. Counting records
# per box and calling it a density is wrong by that factor.
# Equal area is the starting point, not the goal: [tutorial 00](00_store_once.ipynb) shows
# what one common grid makes possible.

# %% [markdown]
# Here is what that looks like on the ground. These are real cell boundaries,
# not a sketch:

# %%
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, ".")  # the tutorials' plotting helpers, not part of the library
from tutorial_plots import basemap, draw_cells

import healpix_geo.nested as hn

demo_lon, demo_lat = np.meshgrid(np.linspace(-9.5, -8.5, 60), np.linspace(42.0, 43.0, 60))
demo_cells = np.unique(
    np.asarray(
        hn.lonlat_to_healpix(demo_lon.ravel(), demo_lat.ravel(), np.uint8(8),
                             ellipsoid=conventions.ELLIPSOID),
        dtype="uint64",
    )
)

ax = basemap(extent=[-9.7, -8.3, 41.9, 43.1],
             title=f"HEALPix cells at depth 8, {conventions.cell_area_m2(8) / 1e6:,.0f} km2 each")
draw_cells(ax, demo_cells, 8, values=np.arange(demo_cells.size),
           cmap="Pastel2", edgecolor="0.3", linewidth=0.7, alpha=0.55)
plt.show()

# %% [markdown]
# Two things to notice. The cells are **not aligned to lines of latitude and
# longitude** -- that tilt is what buys the equal area. And every one of them
# covers the same number of square kilometres, here and at the pole.

# %% [markdown]
# ## 2. Ask for a region
#
# A `Region` is what every connector takes. The simplest is a bounding box, in
# the order west, south, east, north.

# %%
GALICIA = Region.from_bbox(-9.5, 42.0, -8.5, 43.0)
DEPTH = 8

print(f"region: {GALICIA}")
print(f"working at depth {DEPTH}: {conventions.cell_area_m2(DEPTH) / 1e6:,.0f} km2 per cell")

# %% [markdown]
# ## 3. Ask the repository
#
# Two habits worth forming from the start.
#
# **Resolve the name first.** OBIS indexes by WoRMS AphiaID, not by text. Letting
# the connector resolve it means the result records *which* taxonomy answered,
# which is part of what makes the query repeatable.
#
# **Count before you page.** `statistics` tells you how large the answer is
# without downloading it.

# %%
name = obis.match_name("Delphinus delphis")
print(f"{name['query']} -> AphiaID {name['aphia_id']}  ({name['backbone']}, rank {name['rank']})")

counts = obis.statistics(GALICIA)
print(f"the whole region holds {counts['records']:,} records, "
      f"{counts['species']} species, {counts['datasets']} datasets, years {counts['year_range']}")

# %%
res = obis.search(GALICIA, aphia_id=name["aphia_id"])
print(f"{len(res.records)} records returned")
print(f"first record keys: {sorted(res.records[0])[:8]} ...")

# %% [markdown]
# Nothing was mirrored. The records were read from OBIS on request and live only
# in this notebook's memory.

# %% [markdown]
# ## 4. Put them on the grid
#
# `to_cells` adds three fields to each record: the `cell` that contains it, the
# `footprint_cells` its stated positional uncertainty could place it in, and
# `footprint_known`, which is `False` when the record never stated an
# uncertainty.
#
# That last flag matters more than it looks. A footprint of one cell means one of
# two very different things: either the record stated a small uncertainty, or it
# stated nothing at all. Always read `footprint_known` rather than inferring
# precision from the footprint's size.
#
# How often an uncertainty is stated varies a great deal between queries. Here
# it is about half; a query over the same box without the species filter gave
# 23 records in 200. Never assume.

# %%
rows = obis.to_cells(res.records, DEPTH)
occupied = {r["cell"] for r in rows}
known = [r for r in rows if r["footprint_known"]]

print(f"{len(rows)} records on {len(occupied)} cells at depth {DEPTH}")
print(f"{len(known)} of {len(rows)} records state a positional uncertainty "
      f"({100 * len(known) / len(rows):.1f} %)")

# %%
example = next(r for r in rows if r["footprint_known"])
print(f"cell              {example['cell']}")
print(f"uncertainty       {example['coordinateUncertaintyInMeters']} m")
print(f"footprint         {len(example['footprint_cells'])} cell(s)")
print(f"eventDate         {example['eventDate']}")
print(f"taxonomy          {example['taxonomy']}")

# %% [markdown]
# ## 5. What you have to cite
#
# Citing this library does not cite the data. Every connector returns a
# `provenance` dictionary with what the repository asks for.
#
# OBIS mints no DOI for a query, so a result is pinned by the datasets it drew
# on plus the date it was retrieved. GBIF is different: for anything you publish,
# make a download and cite its DOI.

# %%
for key, value in sorted(res.provenance.items()):
    shown = f"{len(value)} items" if isinstance(value, list) and len(value) > 3 else value
    print(f"  {key:28s} {shown}")

# %% [markdown]
# ## 6. A first look
#
# Cell centres, scaled by how many records fell in each. Because the cells are
# equal-area, the size of a dot is directly comparable anywhere on the map --
# which is exactly what you cannot do on a lon/lat grid.

# %%
import collections

per_cell = collections.Counter(r["cell"] for r in rows)
cell_ids = np.array(sorted(per_cell), dtype="uint64")
n = np.array([per_cell[int(c)] for c in cell_ids])

ax = basemap(extent=[-9.7, -8.3, 41.9, 43.1],
             title=f"{name['query']}: {len(rows)} records on {len(occupied)} cells")
draw_cells(ax, cell_ids, DEPTH, values=n, cmap="viridis",
           label="records per cell", edgecolor="0.3", linewidth=0.5)
plt.show()

# %% [markdown]
# Because the cells are equal-area, **the colour is already a density**. On a
# lon/lat grid the same picture would need every cell divided by its own area
# first, and tutorial 02 measures what happens when you forget.
#
# One trap worth meeting now: `healpix_to_lonlat` and `vertices` return
# longitude in `[0, 360)`, not `[-180, 180)`. Anything expecting the latter --
# a matplotlib axis, a bounding box, a shapefile -- silently drops everything
# west of Greenwich. `tutorial_plots.wrap180` does it here; do it yourself in
# your own code. It is the most common mistake made with this grid.

# %% [markdown]
# ## What comes next
#
# - **02** -- why equal-area cells change what a map of records means.
# - **03** -- changing scale exactly, with `coarsen`.
# - **04** -- serving the same store onto the EEA reference grid, UTM and ICES
#   rectangles.
#
# Those teach the library. Questions answered *with* the library -- whether a
# hotspot is real, whether a pattern survives a change of scale -- live in their
# own repositories, one per study, so each carries its own data, environment and
# citable release.
