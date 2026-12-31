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
# # Equal area, and what it changes about a map of records
#
# Tutorial 01 said HEALPix cells are equal-area and that this makes a count a
# density for free. This one shows what that is worth on real data, and -- just
# as important -- what it is *not* worth.
#
# The honest summary, which you will see measured below: correcting for area
# usually does **not** reorder your map. It changes **how far apart** the values
# are, by more than 40 % over the latitudes in this example. Rankings are robust;
# magnitudes are not. If your conclusion is "A is richer than B" you may be
# fine. If it is "A is twice as rich as B" you are not.

# %%
import collections

import matplotlib.pyplot as plt
import numpy as np

from healpix_connector import conventions
from healpix_connector.connectors import obis
from healpix_connector.region import Region

# %% [markdown]
# ## The data
#
# Harbour porpoise in the northeast Atlantic for one year. The region spans a
# wide latitude band on purpose: that is where the geometry bites.
#
# This cell takes about half a minute. Nothing is mirrored; the records are read
# from OBIS on request.

# %%
REGION = Region.from_bbox(-12.0, 44.0, 12.0, 72.0)
STEP = 0.5          # the lon/lat grid we are comparing against, in degrees
LEVEL = 7           # HEALPix, 2,594 km2 per cell

name = obis.match_name("Phocoena phocoena")
res = obis.search(
    REGION,
    aphia_id=name["aphia_id"],
    filters={"startdate": "2024-01-01", "enddate": "2024-12-31"},
)
lon = np.array([r["decimalLongitude"] for r in res.records])
lat = np.array([r["decimalLatitude"] for r in res.records])

print(f"{len(res.records):,} records, latitude {lat.min():.1f} to {lat.max():.1f}")
print(f"from {len(res.provenance['datasets'])} datasets, retrieved {res.provenance['retrieved_at'][:10]}")

# %% [markdown]
# ## The geometry, before touching the data
#
# A lon/lat box of fixed degree size shrinks toward the pole. Its exact area is
#
# $$A = R^2 \,\Delta\lambda\, \left(\sin\phi_2 - \sin\phi_1\right)$$
#
# so the shrinkage is a property of the grid, known before any record arrives.
# A HEALPix cell's area is the same number everywhere.

# %%
R = conventions._AUTHALIC_RADIUS_M


def box_area_km2(south_deg, step=STEP):
    """Exact area of a lon/lat box whose southern edge is at `south_deg`."""
    return (
        R**2
        * np.radians(step)
        * (np.sin(np.radians(south_deg + step)) - np.sin(np.radians(south_deg)))
        / 1e6
    )


hp_km2 = conventions.cell_area_m2(LEVEL) / 1e6
print(f"HEALPix level {LEVEL}: {hp_km2:,.0f} km2 per cell, at every latitude\n")
print(f"{'latitude':>10} {'box km2':>10} {'vs 46N':>8}")
ref = box_area_km2(46.0)
for south in (46.0, 50.0, 54.0, 58.0, 62.0, 66.0, 70.0):
    a = box_area_km2(south)
    print(f"{south:>8.0f}N {a:>10.0f} {a / ref:>8.2f}")

# %% [markdown]
# ### Seeing it
#
# Two things have to be right for this picture to mean anything. It must be
# drawn on an **equal-area projection**, because on the usual lon/lat plot a
# box at 70N is drawn exactly as wide as one at 40N, which hides the whole
# point. And the two shapes must **start the same size**, or the comparison is
# between a big thing and a small thing rather than between two grids.
#
# So the box size is solved for, not chosen: the degree width whose area at
# the southern end equals one level-5 HEALPix cell.

# %%
import sys

sys.path.insert(0, ".")
from tutorial_plots import basemap, draw_boxes, draw_cells, equal_area

import healpix_geo.nested as hn
from healpix_connector.conventions import ELLIPSOID, box_area_m2, cell_area_m2

DEMO_LEVEL = 5
LAT0, LON_BOX, LON_CELL = 44.0, -8.0, 6.0
target = cell_area_m2(DEMO_LEVEL)

# solve for the box width that matches a cell's area at LAT0
lo, hi = 0.1, 20.0
for _ in range(60):
    mid = 0.5 * (lo + hi)
    if box_area_m2(LON_BOX, LAT0, LON_BOX + mid, LAT0 + mid) < target:
        lo = mid
    else:
        hi = mid
side = 0.5 * (lo + hi)
print(f"a level-{DEMO_LEVEL} cell is {target / 1e6:,.0f} km2")
print(f"at {LAT0:.0f}N that is a {side:.2f} x {side:.2f} degree box\n")

lats = np.arange(LAT0, 73.0, 7.0)
print(f"{'latitude':>9} {'box km2':>10} {'cell km2':>10} {'box vs 44N':>11}")
# NB: not `lat` -- this notebook already has a `lat` array of record
# latitudes, and a loop variable of that name would quietly replace it.
for phi in lats:
    box = box_area_m2(LON_BOX, phi, LON_BOX + side, phi + side) / 1e6
    cell = cell_area_m2(DEMO_LEVEL) / 1e6
    ref = box_area_m2(LON_BOX, LAT0, LON_BOX + side, LAT0 + side) / 1e6
    print(f"{phi:>8.0f}N {box:>10,.0f} {cell:>10,.0f} {box / ref:>10.2f}x")

# %%
fig = plt.figure(figsize=(12, 6.5))
ax = fig.add_subplot(1, 2, 1, projection=equal_area(central_lon=0.0, central_lat=58.0))
basemap(ax=ax, extent=[-20, 22, 41, 76], title="drawn on an equal-area projection")

draw_boxes(ax, west=np.full_like(lats, LON_BOX), south=lats, step_deg=side,
           edgecolor="tab:red", linewidth=1.6)

# one cell per latitude, looked up individually: np.unique would silently drop
# any two probes that landed in the same cell and leave gaps in the column
cells = np.array(
    [hn.lonlat_to_healpix(np.array([LON_CELL]), np.array([phi + side / 2]),
                          np.uint8(DEMO_LEVEL), ellipsoid=ELLIPSOID)[0]
     for phi in lats], dtype="uint64")
draw_cells(ax, cells, DEMO_LEVEL, edgecolor="tab:blue", linewidth=1.6)

ax.plot([], [], color="tab:red", lw=1.6, label=f"lon/lat box, {side:.2f} deg square")
ax.plot([], [], color="tab:blue", lw=1.6, label=f"HEALPix level {DEMO_LEVEL}")
ax.legend(loc="lower left", fontsize=9)

# The map alone is hard to read, because equal *area* in two different shapes
# does not look equal: the eye compares width and height, not area. So the
# claim goes in a second panel, where it cannot be misread.
fine = np.arange(40.0, 75.0, 0.5)
box_km2 = np.array([box_area_m2(LON_BOX, phi, LON_BOX + side, phi + side) / 1e6
                    for phi in fine])

ax2 = fig.add_subplot(1, 2, 2)
ax2.plot(fine, box_km2, color="tab:red", lw=2,
         label=f"lon/lat box, {side:.2f} deg square")
ax2.axhline(cell_area_m2(DEMO_LEVEL) / 1e6, color="tab:blue", lw=2,
            label=f"HEALPix level {DEMO_LEVEL} (every cell)")
ax2.scatter(lats, [box_area_m2(LON_BOX, p, LON_BOX + side, p + side) / 1e6
                   for p in lats], color="tab:red", zorder=5, s=28)
ax2.set_xlabel("latitude (deg N)")
ax2.set_ylabel("area (km2)")
ax2.set_title("the same two shapes, measured")
ax2.set_ylim(0, None)
ax2.grid(alpha=0.3)
ax2.legend(fontsize=9)

fig.suptitle(f"equal in area at {LAT0:.0f}N: what happens further north")
fig.tight_layout()
plt.show()

# %% [markdown]
# The right panel is the one that carries the claim. The red curve falls
# steadily, because a degree of longitude is shorter nearer the pole; the blue
# line does not move, because every HEALPix cell at a level has the same area
# by construction. They cross at 44N, which is where the box was built to
# match.
#
# The map is there for context, and it is worth saying why it is the weaker of
# the two panels: the shapes have **equal area in different shapes**, and the
# eye compares width and height rather than area, so a tilted cell does not
# look equal to an upright box even when it is. Measured in the projection the
# two agree to 0.03 percent at 44N and differ by 2.4 times at 72N. That is the
# kind of claim a chart should make and a map should not.
#
# The tilt is the price of the grid. The flat blue line is what it buys, and it
# is why a count per red box is not a density and a count per blue cell is.

# %% [markdown]
# ## Does it reorder the map?
#
# Bin the records into lon/lat boxes, then rank them two ways: by raw count, and
# by count divided by each box's own area.

# %%
bi = np.floor(lon / STEP).astype(int)
bj = np.floor(lat / STEP).astype(int)
counts = collections.Counter(zip(bi.tolist(), bj.tolist()))

boxes = [
    {"south": j * STEP, "count": c, "area_km2": box_area_km2(j * STEP), "ij": (i, j)}
    for (i, j), c in counts.items()
]
for b in boxes:
    b["per_km2"] = b["count"] / b["area_km2"]

areas = [b["area_km2"] for b in boxes]
print(f"{len(boxes)} occupied boxes, {min(areas):.0f} to {max(areas):.0f} km2 "
      f"(a factor of {max(areas) / min(areas):.2f})")

top_count = {b["ij"] for b in sorted(boxes, key=lambda b: -b["count"])[:10]}
top_density = {b["ij"] for b in sorted(boxes, key=lambda b: -b["per_km2"])[:10]}
print(f"top ten by count and by density differ in "
      f"{len(top_count ^ top_density) // 2} of 10 boxes")

# %% [markdown]
# Zero. Not one box moves.
#
# That is a real result and it is worth sitting with, because the opposite is
# often implied. The reason is visible in the data: this species' records are
# concentrated between 51 and 54 degrees, so almost every box in contention sits
# at a similar latitude and takes almost the same correction. A correction
# applied nearly uniformly cannot reorder anything.
#
# **Do not generalise it.** It is a property of this distribution, not of the
# method. A dataset spread evenly over the same latitudes would reorder.

# %% [markdown]
# ## What it does change
#
# Group the boxes into latitude bands and compare each band against the
# southernmost, first as a raw count per box and then as records per km2.

# %%
BAND = 4
bands: dict[int, list[dict]] = {}
for b in boxes:
    bands.setdefault(int(b["south"] // BAND * BAND), []).append(b)

rows = []
ref_count = ref_density = None
for south in sorted(bands):
    group = bands[south]
    mean_count = float(np.mean([b["count"] for b in group]))
    mean_density = float(np.mean([b["per_km2"] for b in group]))
    if ref_count is None:
        ref_count, ref_density = mean_count, mean_density
    rows.append({
        "band": f"{south}-{south + BAND}N",
        "boxes": len(group),
        "count_ratio": mean_count / ref_count,
        "density_ratio": mean_density / ref_density,
    })
    rows[-1]["understated_pct"] = 100 * (rows[-1]["density_ratio"] / rows[-1]["count_ratio"] - 1)

print(f"{'band':>10} {'boxes':>6} {'count x':>9} {'density x':>10} {'understated':>12}")
for r in rows:
    print(f"{r['band']:>10} {r['boxes']:>6} {r['count_ratio']:>9.2f} "
          f"{r['density_ratio']:>10.2f} {r['understated_pct']:>11.1f} %")

# %% [markdown]
# Reading a count per box as a density **understates the northern bands**, and
# the error grows with latitude: a few per cent in the south, over 40 % by
# 60-64 degrees. The ordering of the bands is untouched; the distances between
# them are not.
#
# Two cautions on that table. The reference band holds very few boxes, so its
# mean is noisy -- the *pattern* across bands is the result, not any single
# number. And the understatement is purely geometric: it is the ratio of the
# reference band's box area to this band's, which you could have written down
# before seeing a single record.

# %% [markdown]
# ## On HEALPix you do not do any of this
#
# Bin the same records to cells and the count *is* the density, up to one
# constant that is the same everywhere. There is no per-cell area to look up and
# no correction to forget.

# %%
import healpix_geo.nested as hn

cells = hn.lonlat_to_healpix(lon, lat, np.uint8(LEVEL), ellipsoid=conventions.ELLIPSOID)
per_cell = collections.Counter(np.asarray(cells).tolist())
print(f"{len(res.records):,} records on {len(per_cell):,} cells at level {LEVEL}")
print(f"densest cell: {max(per_cell.values()):,} records = "
      f"{max(per_cell.values()) / hp_km2:.3f} per km2")
print(f"every cell is {hp_km2:,.0f} km2, so ranking by count and by density "
      f"are the same ordering by construction")

# %% [markdown]
# ## The picture

# %%
fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)

ax = axes[0]
sc = ax.scatter([b["south"] for b in boxes], [b["count"] for b in boxes],
                c=[b["area_km2"] for b in boxes], cmap="plasma", s=18)
ax.set_yscale("log")
ax.set_xlabel("latitude of box (deg N)")
ax.set_ylabel("records in box")
ax.set_title(f"lon/lat {STEP} deg: box area varies")
fig.colorbar(sc, ax=ax, label="box area (km2)")
ax.grid(alpha=0.3)

ax = axes[1]
cell_ids = np.array(sorted(per_cell), dtype="uint64")
clon, clat = hn.healpix_to_lonlat(cell_ids, np.uint8(LEVEL), ellipsoid=conventions.ELLIPSOID)
clat = np.asarray(clat)
n = np.array([per_cell[int(c)] for c in cell_ids])
ax.scatter(clat, n, c="tab:blue", s=18)
ax.set_yscale("log")
ax.set_xlabel("latitude of cell (deg N)")
ax.set_title(f"HEALPix level {LEVEL}: every cell {hp_km2:,.0f} km2")
ax.grid(alpha=0.3)

fig.suptitle(f"Phocoena phocoena, 2024, {len(res.records):,} records")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## What to take away
#
# - A lon/lat grid makes you carry a per-cell area. HEALPix does not.
# - On real, clustered data the area correction often leaves the **ranking**
#   alone. Do not assume it will; check, as above, with a set difference.
# - It does change **magnitudes**, systematically and with latitude. Any claim
#   of the form "twice as many" needs the correction even when "more than" does
#   not.
# - The correction is geometric, so you can state its size before looking at
#   any data. If it is large for your latitudes, the grid choice is already
#   decided.
#
# Next: **03** changes scale exactly, with `coarsen`.
