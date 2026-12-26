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
# # Changing scale, exactly
#
# Ecologists rarely want one resolution. The same question gets asked at 1 km
# for a site, 10 km for a region and 100 km for a continent, and the usual way
# to answer it is to rebuild the dataset at each scale from the source.
#
# On HEALPix you do not have to. A cell's parent is a **bit shift of its id**,
# so going coarser needs no coordinates, no reprojection and no spatial join.
# This notebook measures the two claims that rests on: that it is **exact**, and
# that it is **much cheaper**.
#
# It also shows the two ways to get it wrong, both of which are easy and
# neither of which raises an error.

# %%
import time

import numpy as np

from healpix_connector.binning import bin_to_cells, coarsen, needed_oversample
from healpix_connector.conventions import cell_size_m
from healpix_connector.sources import chelsa
from healpix_connector.sources.geotiff import read_window

# %% [markdown]
# ## 1. For counts, it is one line
#
# If you are counting records per cell, the whole operation is `cell >> 2` per
# level. Nothing in this library is needed for it.

# %%
cell = np.uint64(218804)          # a depth 8 cell, from tutorial 01
for levels in range(4):
    print(f"depth {8 - levels}: {int(cell >> np.uint64(2 * levels))}")

# %% [markdown]
# The children of a cell are exactly the four ids that shift down to it, and
# they partition it with nothing left over. So a count at the parent is the sum
# of the counts of its children -- exactly, by construction, with no geometry
# involved at all.
#
# Everything interesting happens when the quantity is a **mean** rather than a
# count, because then the parts have to be weighted.

# %% [markdown]
# ## 2. A real field
#
# CHELSA's maximum temperature of the warmest month, over the Celtic Sea, at
# about 1 km. Only the bytes covering the window are fetched.
#
# One thing to know before reading the maps. CHELSA is a *land* climatology,
# but these layers ship no nodata mask, and the window comes back 100 percent
# finite: the field is continuous across the sea as well as the land. The
# tutorial uses it purely as a smooth continuous field to show how the grid
# behaves, so treat the values over water as filling the frame, not as a
# marine variable.

# %%
BBOX = (-11.0, 48.0, -5.0, 52.0)
FINE = 11

window = read_window(chelsa.url(5), BBOX)
print(f"source {window.values.shape} at {window.res_deg:.6f} deg "
      f"(~{window.res_deg * 111_320:,.0f} m)")

# %% [markdown]
# `bin_to_cells` assigns each source sample to the cell containing it. That is
# only accurate when cells are much larger than the source pixels, so the
# library refuses the call when they are not, and tells you the oversample
# needed to fix it. Take its advice rather than guessing:

# %%
OVERSAMPLE = needed_oversample(FINE, window.res_deg, lat=50.0)
print(f"depth {FINE}: cell {cell_size_m(FINE):,.0f} m vs pixel "
      f"~{window.res_deg * 111_320:,.0f} m -> oversample {OVERSAMPLE}")

fine = bin_to_cells(window.values, window.lon, window.lat, FINE,
                    window.res_deg, oversample=OVERSAMPLE)
print(f"{fine.cell_ids.size:,} cells at depth {FINE}")

# %% [markdown]
# ## 3. Is the roll-up exact?
#
# Compare coarsening the depth-11 store against binning the source directly at
# each coarser depth. To isolate the hierarchy, both sides must see the **same
# samples** -- so the direct binning uses the same oversample, not its own.

# %%
print(f"{'depth':>6} {'cells':>8} {'max |diff| mean':>17} {'max |diff| std':>16}")
for depth in (10, 9, 8, 7):
    rolled = coarsen(fine, depth)
    direct = bin_to_cells(window.values, window.lon, window.lat, depth,
                          window.res_deg, oversample=OVERSAMPLE)
    shared = np.intersect1d(rolled.cell_ids, direct.cell_ids)
    a = rolled.mean[np.searchsorted(rolled.cell_ids, shared)]
    b = direct.mean[np.searchsorted(direct.cell_ids, shared)]
    sa = rolled.std[np.searchsorted(rolled.cell_ids, shared)]
    sb = direct.std[np.searchsorted(direct.cell_ids, shared)]
    print(f"{depth:>6} {rolled.cell_ids.size:>8,} "
          f"{np.max(np.abs(a - b)):>17.2e} {np.max(np.abs(sa - sb)):>16.2e}")

# %% [markdown]
# Between $10^{-13}$ and $10^{-12}$ degrees Celsius, growing slowly as more
# children are summed into each parent. That is floating-point noise, not
# approximation: the answers are the same number.
#
# Note the second column. The **standard deviation survives too**, because the
# variance is pooled rather than recomputed:
#
# $$\mathrm{var}_p = \frac{\sum_i w_i\left(\mathrm{var}_i + (\mu_i - \mu_p)^2\right)}{\sum_i w_i}$$
#
# So the spread inside a cell -- the part of the signal a single mean hides --
# is still available after the roll-up.

# %% [markdown]
# ### What that looks like
#
# The same field, rolled up from the one depth-11 store. Nothing is re-read and
# nothing is re-projected between these panels: each is a bit shift of the one
# before it.

# %%
import sys

import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from tutorial_plots import PLATE, basemap, draw_cells

levels = [11, 10, 9, 8]
stores = {11: fine} | {d: coarsen(fine, d) for d in levels[1:]}

fig, axes = plt.subplots(2, 2, figsize=(11, 9),
                         subplot_kw={"projection": PLATE})
vmin = float(np.nanmin(fine.mean))
vmax = float(np.nanmax(fine.mean))

for ax, depth in zip(axes.ravel(), levels):
    store = stores[depth]
    basemap(ax=ax, extent=[-11.3, -4.7, 47.7, 52.3],
            title=f"depth {depth}: {store.cell_ids.size:,} cells, "
                  f"{cell_size_m(depth) / 1000:.1f} km")
    draw_cells(ax, store.cell_ids, depth, values=store.mean,
               cmap="RdYlBu_r", vmin=vmin, vmax=vmax)

fig.suptitle("Max temperature of the warmest month, one store rolled up by bit shift")
fig.tight_layout()
plt.show()

# %% [markdown]
# Reading left to right, top to bottom, four cells become one each time, and
# the value of the parent is the area-weighted mean of its four children. The
# colour scale is shared, so the panels are directly comparable: the pattern
# coarsens, it does not drift.

# %% [markdown]
# ## 4. The first easy mistake: changing the lattice too
#
# That comparison held the sampling fixed on purpose. If you instead let each
# depth choose its own oversample, which is what a user following the library's
# advice at each depth separately would get, the answers stop matching:

# %%
print(f"{'depth':>6} {'its own oversample':>20} {'max |diff| mean':>17}")
for depth in (10, 9, 8, 7):
    rolled = coarsen(fine, depth)
    own = needed_oversample(depth, window.res_deg, lat=50.0)
    direct = bin_to_cells(window.values, window.lon, window.lat, depth,
                          window.res_deg, oversample=own)
    shared = np.intersect1d(rolled.cell_ids, direct.cell_ids)
    a = rolled.mean[np.searchsorted(rolled.cell_ids, shared)]
    b = direct.mean[np.searchsorted(direct.cell_ids, shared)]
    print(f"{depth:>6} {own:>20} {np.max(np.abs(a - b)):>17.2e}")

# %% [markdown]
# About $10^{-2}$ degrees: eleven orders of magnitude worse, and nothing warns
# you.
#
# **This is not the hierarchy failing.** It is two different sets of samples
# being compared. The parentage is still exact; the two sides simply looked at
# the source in different places. Worth knowing because it is exactly the
# experiment someone does to "check" the roll-up, and the number they get back
# looks like an error in it.

# %% [markdown]
# ## 5. The second easy mistake: dropping the weights
#
# A cell's weight is the amount of source that actually fell in it, carried as
# `coverage`. Average the children equally instead -- which looks perfectly
# reasonable -- and the answer is simply wrong:

# %%
DEPTH = 9
rolled = coarsen(fine, DEPTH)
direct = bin_to_cells(window.values, window.lon, window.lat, DEPTH,
                      window.res_deg, oversample=OVERSAMPLE)

parents = fine.cell_ids >> np.uint64(2 * (FINE - DEPTH))
ids, inverse = np.unique(parents, return_inverse=True)
total = np.zeros(ids.size)
n = np.zeros(ids.size)
np.add.at(total, inverse, fine.mean)
np.add.at(n, inverse, 1.0)
unweighted = total / n

shared = np.intersect1d(ids, direct.cell_ids)
u = unweighted[np.searchsorted(ids, shared)]
w = rolled.mean[np.searchsorted(rolled.cell_ids, shared)]
b = direct.mean[np.searchsorted(direct.cell_ids, shared)]

print(f"weighted (coarsen):    max |diff| {np.max(np.abs(w - b)):.2e} degC")
print(f"unweighted:            max |diff| {np.max(np.abs(u - b)):.2e} degC")

# %% [markdown]
# Edge cells are the reason, and the map says where they are: a rim around the
# window we asked for, and nothing inside it.

# %%
error = np.full(shared.size, np.nan)
error = np.abs(u - b)

ax = basemap(extent=[-11.3, -4.7, 47.7, 52.3],
             title="error from unweighted averaging")
draw_cells(ax, shared, DEPTH, values=error, cmap="inferno_r",
           label="|difference| (degC)")
plt.show()

# %% [markdown]
# A cell half-covered by the source carries half the weight, and counting it
# equally with a full one tilts the parent toward it. Away from the rim every
# child is full, the weights are all equal, and the error is zero -- which is
# why dropping them looks harmless until the edge of the data is somewhere that
# matters. Here the edge is the box we requested; in real work it is a
# coastline, a national border, or the end of a satellite swath.
#
# `coarsen` carries the weights for you, which is the main reason to use it
# rather than writing the bit shift yourself.

# %% [markdown]
# ## 6. What it costs

# %%
print(f"{'depth':>6} {'coarsen':>10} {'rebuild':>10} {'cheaper by':>12}")
for depth in (10, 9, 8, 7):
    t0 = time.perf_counter()
    coarsen(fine, depth)
    t_roll = time.perf_counter() - t0

    t0 = time.perf_counter()
    bin_to_cells(window.values, window.lon, window.lat, depth,
                 window.res_deg, oversample=OVERSAMPLE)
    t_build = time.perf_counter() - t0

    print(f"{depth:>6} {t_roll:>9.4f}s {t_build:>9.3f}s {t_build / t_roll:>11.0f}x")

# %% [markdown]
# And that is against rebuilding from a source already in memory. Against
# re-reading it from disk or from object storage, which is the realistic
# comparison, the gap is far wider.

# %% [markdown]
# ## 7. Why the other grids cannot do this
#
# | grid | nests? | |
# |---|---|---|
# | HEALPix NESTED | yes, 4x, everywhere | equal-area children, so the weights are the coverage alone |
# | lon/lat | yes, 2x2 | but every step needs a cos(lat) weight, and forgetting it is silent |
# | EEA reference grid | yes, 10x | only inside Europe, and only on its three rungs: 1, 10, 100 km |
# | UTM | no | there is no parentage at all across a zone boundary |
#
# This is the property the equal-area work in tutorial 02 depends on, and it is
# what makes a multi-scale analysis cheap enough to actually do: the same
# question at every scale, from one store, with the differences between scales
# attributable to scale rather than to the regridding.
#
# Next: **04** serves one store onto the EEA reference grid, UTM and ICES
# statistical rectangles.
