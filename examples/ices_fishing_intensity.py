"""Fishing intensity on equal-area cells, and what the c-square grid hides.

EMODnet publishes ICES's yearly fishing intensity as *average MW fishing hours
per c-square*, a box of 0.05 degree. A c-square is not a unit of area: over the
transect used here, 44N to 76N, one runs from about 19 km2 to 7 km2. So the
published number is a quantity per box, and a box in the Barents Sea is a third
of a box in the Bay of Biscay.

That is harmless as long as nobody compares boxes. The moment the product is read
as a map of *intensity*, or summarised per region, latitude enters silently. This
measures how much, and whether it changes any answer.

Three things are reported.

1. **The area spread** of the c-squares actually present.
2. **Does correcting for area change the ranking of ICES ecoregions by fishing
   intensity?** Each c-square carries its ecoregion, so no geometry is needed:
   the published figure averaged per ecoregion, against the area-correct density.
   A reordering would mean the published product, read naively, misranks them.
3. **Which gear dominates each cell**, from three gear layers reduced to class
   fractions, which is a categorical reduction on real data rather than a vote.

Data: EMODnet Human Activities, produced by ICES from VMS and logbook data,
harmonised by Cogea. No limitations on public access, CC-BY 4.0. The required
attribution is in ``sources.emodnet.ATTRIBUTION`` and is printed at the end.

Run: pixi run -e test python examples/ices_fishing_intensity.py
     (add --cache <dir> to reuse downloaded GeoJSON between runs)
"""

import argparse
import json
from pathlib import Path

import numpy as np

from healpix_geo import nested

from healpix_connector import ices
from healpix_connector.binning import bin_categories_to_cells, needed_oversample
from healpix_connector.conventions import ELLIPSOID, cell_area_m2
from healpix_connector.sources import emodnet

OUT = Path(__file__).parent / "results"

# A transect crossing six ICES ecoregions, from Biscay to the Barents Sea.
TRANSECT = (-6.0, 44.0, 14.0, 76.0)
# A smaller box for the gear comparison, to keep the number of requests down.
GEAR_BOX = (-2.0, 54.0, 6.0, 58.0)
GEARS = ["bottom otter trawls", "beam trawls", "static gears"]
DEPTH = 11


def _load(gear, bbox, cache: Path | None, tag: str):
    """Read a layer, reusing a cached GeoJSON document when one is given."""
    path = cache / f"{tag}.json" if cache else None
    if path is not None and path.exists():
        return emodnet.read(gear, bbox, document=json.loads(path.read_text()))
    intensity = emodnet.read(gear, bbox)
    return intensity


def ecoregion_ranking(intensity):
    """Rank ecoregions by the published figure and by the area-correct density.

    The published figure is per c-square, so averaging it over a region averages
    quantities attached to boxes of different size. The density divides each by
    its own box's area first, which is the comparison the published number cannot
    support.
    """
    names = sorted(set(intensity.ecoregion.tolist()))
    rows = []
    for name in names:
        m = intensity.ecoregion == name
        rows.append({
            "ecoregion": name,
            "c_squares": int(m.sum()),
            "mean_box_km2": round(float(intensity.box_area_km2[m].mean()), 3),
            "published_mean_mw_hours_per_square": round(float(intensity.value[m].mean()), 4),
            "area_correct_mean_mw_hours_per_km2": round(float(intensity.density[m].mean()), 6),
        })
    published = [r["ecoregion"] for r in sorted(
        rows, key=lambda r: -r["published_mean_mw_hours_per_square"])]
    corrected = [r["ecoregion"] for r in sorted(
        rows, key=lambda r: -r["area_correct_mean_mw_hours_per_km2"])]
    moved = [n for n in published if published.index(n) != corrected.index(n)]

    # The ranking may well survive, because the intensity range is far wider than
    # the area range. What does not survive is how different two regions look:
    # that ratio is what a comparison actually turns on, so measure it.
    top = max(rows, key=lambda r: r["area_correct_mean_mw_hours_per_km2"])
    for r in rows:
        pub = r["published_mean_mw_hours_per_square"] / top[
            "published_mean_mw_hours_per_square"]
        cor = r["area_correct_mean_mw_hours_per_km2"] / top[
            "area_correct_mean_mw_hours_per_km2"]
        r["share_of_most_intense_published"] = round(float(pub), 4)
        r["share_of_most_intense_corrected"] = round(float(cor), 4)
        r["understated_by_pct"] = round(float(100 * (cor / pub - 1)), 2)
    return rows, published, corrected, moved


# ICES's own reference layer spells it "Norwegean Sea"; EMODnet, and everyone
# else, spells it "Norwegian Sea". Anyone joining the two on the name silently
# loses every c-square in it, which is 918 of them here. Kept as an explicit
# mapping rather than normalised away, because the misspelling is upstream and a
# reader should see it.
ECOREGION_SPELLING = {"Norwegean Sea": "Norwegian Sea"}


def ecoregion_agreement(intensity, depth):
    """Do our cell-derived ecoregions agree with the ones EMODnet already carries?

    EMODnet tags every c-square with an `ecoregn` attribute. We can now derive the
    same answer independently: take the c-square's position, find its HEALPix cell,
    and look the cell up in the ecoregion boundaries converted from ICES's own
    polygons. Two routes from different inputs to the same label, so disagreement
    is measurable rather than assumed away.

    Perfect agreement is not expected and would be suspicious. A c-square is
    0.05 degrees and a depth-10 cell is about 6 km, so near a boundary the two
    carve the sea slightly differently, and a cell on a shared boundary belongs to
    both neighbours while this has to pick one.
    """
    cells = np.asarray(
        nested.lonlat_to_healpix(
            np.asarray(intensity.lon, dtype=float),
            np.asarray(intensity.lat, dtype=float),
            np.uint8(depth), ellipsoid=ELLIPSOID,
        ),
        dtype="uint64",
    )
    ours = ices.cells_to_ecoregions(cells, depth)
    theirs = np.asarray(intensity.ecoregion, dtype=str)

    respelled = np.array([ECOREGION_SPELLING.get(x, x) for x in ours.tolist()], dtype=str)

    assigned = ours != ""
    agree_raw = assigned & (ours == theirs)
    agree = assigned & (respelled == theirs)
    disagree = assigned & (respelled != theirs)

    pairs = {}
    for a, b in zip(respelled[disagree].tolist(), theirs[disagree].tolist()):
        pairs[f"{b} -> {a}"] = pairs.get(f"{b} -> {a}", 0) + 1

    # Do not merely claim the rest are boundary cases: ask whether each
    # disagreeing cell actually touches more than one ecoregion.
    touching = ices.units_touching(cells[disagree], depth, "ecoregions")
    on_a_boundary = sum(1 for t in touching if len(t) > 1)

    n = max(int(assigned.sum()), 1)
    return {
        "depth": depth,
        "c_squares": int(theirs.size),
        "assigned_by_us": int(assigned.sum()),
        "unassigned_by_us": int((~assigned).sum()),
        "agree": int(agree.sum()),
        "disagree": int(disagree.sum()),
        "agreement_pct": round(float(100 * agree.sum() / n), 3),
        "agreement_pct_before_respelling": round(float(100 * agree_raw.sum() / n), 3),
        "lost_to_the_spelling_alone": int(agree.sum() - agree_raw.sum()),
        "disagreements": dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:6]),
        "disagreeing_cells_on_a_boundary": int(on_a_boundary),
    }


def rectangle_delivery(intensity, depth):
    """Serve the density store onto ICES statistical rectangles."""
    stats = emodnet.to_cells(intensity, depth)
    names, mean, coverage = ices.aggregate(stats)
    answered = np.isfinite(mean)
    return stats, {
        "depth": depth,
        "cells": int(stats.cell_ids.size),
        "cell_area_km2": round(cell_area_m2(depth) / 1e6, 3),
        "rectangles": int(answered.sum()),
        "median_coverage": round(float(np.median(coverage[answered])), 4),
        "density_min": round(float(np.nanmin(mean)), 6),
        "density_max": round(float(np.nanmax(mean)), 6),
    }


def gear_fractions(cache, depth):
    """Which gear dominates each cell, as class fractions rather than a vote."""
    layers = {}
    for i, gear in enumerate(GEARS):
        layers[gear] = _load(gear, GEAR_BOX, cache, f"gear_{i}")

    # one lattice shared by all three gears, so a cell's fractions are comparable
    lon_min = min(l.lon.min() for l in layers.values())
    lon_max = max(l.lon.max() for l in layers.values())
    lat_min = min(l.lat.min() for l in layers.values())
    lat_max = max(l.lat.max() for l in layers.values())
    step = emodnet.C_SQUARE_DEG
    lon_axis = np.arange(lon_min, lon_max + step / 2, step)
    lat_axis = np.arange(lat_max, lat_min - step / 2, -step)

    best = np.full((lat_axis.size, lon_axis.size), np.nan)
    codes = np.full((lat_axis.size, lon_axis.size), -1, dtype=np.int32)
    for code, (gear, layer) in enumerate(layers.items()):
        j = np.rint((layer.lon - lon_axis[0]) / step).astype(int)
        i = np.rint((lat_axis[0] - layer.lat) / step).astype(int)
        ok = (i >= 0) & (i < lat_axis.size) & (j >= 0) & (j < lon_axis.size)
        here = layer.density[ok]
        rows, cols = i[ok], j[ok]
        current = best[rows, cols]
        win = ~np.isfinite(current) | (here > current)
        best[rows[win], cols[win]] = here[win]
        codes[rows[win], cols[win]] = code

    oversample = needed_oversample(depth, step, (lat_min + lat_max) / 2)
    stats = bin_categories_to_cells(
        codes, lon_axis, lat_axis, depth, step, oversample=oversample, nodata=-1
    )
    shares = {}
    for k, gear in enumerate(GEARS):
        if k in stats.classes:
            f = stats.fraction_of(k)
            shares[gear] = round(float(np.average(f, weights=stats.coverage)), 4)
        else:
            shares[gear] = 0.0
    # dominant() returns (class, fraction) per cell, in that order
    dominant_class, dominant_fraction = stats.dominant()
    counts = {GEARS[int(c)]: int((dominant_class == c).sum())
              for c in np.unique(dominant_class)}
    return {
        "depth": depth,
        "cells": int(stats.n_cells),
        "gears": GEARS,
        "mean_area_share": shares,
        "cells_where_each_gear_dominates": counts,
        "mixed_cells": int((stats.richness > 1).sum()),
        "single_gear_cells": int((stats.richness == 1).sum()),
        "median_dominant_fraction": round(float(np.median(dominant_fraction)), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, help="directory of saved GeoJSON documents")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    intensity = _load("bottom otter trawls", TRANSECT, args.cache, "transect")
    print(f"EMODnet fishing intensity, {intensity.gear}, "
          f"year {intensity.year} (averaging {intensity.averaged_over})")
    print(f"  {intensity.n} c-squares, {intensity.lat.min():.2f}N to "
          f"{intensity.lat.max():.2f}N")
    print(f"  c-square area {intensity.box_area_km2.min():.2f} to "
          f"{intensity.box_area_km2.max():.2f} km2, "
          f"ratio {intensity.box_area_km2.max()/intensity.box_area_km2.min():.3f}")

    rows, published, corrected, moved = ecoregion_ranking(intensity)
    print("\necoregions by fishing intensity:")
    print(f"  {'ecoregion':38s} {'box km2':>8s} {'published':>10s} {'per km2':>10s}")
    for r in sorted(rows, key=lambda r: -r["area_correct_mean_mw_hours_per_km2"]):
        print(f"  {r['ecoregion']:38s} {r['mean_box_km2']:8.2f} "
              f"{r['published_mean_mw_hours_per_square']:10.3f} "
              f"{r['area_correct_mean_mw_hours_per_km2']:10.5f}")
    if moved:
        print(f"  ranking CHANGES when corrected for area: {', '.join(moved)}")
        print(f"    published: {' > '.join(published)}")
        print(f"    corrected: {' > '.join(corrected)}")
    else:
        print("  the ranking is UNCHANGED by the area correction: the intensity")
        print("  range here is far wider than the area range, so the order holds.")
    print("\n  but how different the regions look does change, relative to the"
          " most intense:")
    for r in sorted(rows, key=lambda r: -r["share_of_most_intense_corrected"]):
        print(f"    {r['ecoregion']:38s} "
              f"{100*r['share_of_most_intense_published']:6.1f}% -> "
              f"{100*r['share_of_most_intense_corrected']:6.1f}%  "
              f"({r['understated_by_pct']:+.1f}%)")

    agreement = ecoregion_agreement(intensity, DEPTH)
    print(f"\nour ecoregion per c-square, against the one EMODnet ships:")
    print(f"  {agreement['assigned_by_us']:,} of {agreement['c_squares']:,} "
          f"c-squares fall in an ecoregion we hold")
    print(f"  agreement {agreement['agreement_pct']}% "
          f"({agreement['agree']:,} agree, {agreement['disagree']:,} differ)")
    print(f"  before fixing one spelling: "
          f"{agreement['agreement_pct_before_respelling']}% -- ICES's own layer says")
    print(f"  \"Norwegean Sea\", so a join on the name drops "
          f"{agreement['lost_to_the_spelling_alone']:,} c-squares with no error")
    if agreement["disagreements"]:
        print("  what is left, and it is geography rather than spelling:")
        for k, v in agreement["disagreements"].items():
            print(f"    {v:>6,}  {k}")
        print(f"  {agreement['disagreeing_cells_on_a_boundary']:,} of "
              f"{agreement['disagree']:,} sit on a cell that really does touch more")
        print("  than one ecoregion, which is checked rather than assumed: a c-square")
        print("  is 0.05 degrees, a depth-10 cell about 6 km, and a cell on a shared")
        print("  boundary belongs to both sides, so one of them has to be picked.")

    stats, delivery = rectangle_delivery(intensity, DEPTH)
    print(f"\nserved onto ICES statistical rectangles from depth {DEPTH} "
          f"({delivery['cell_area_km2']} km2 cells):")
    print(f"  {delivery['cells']} cells -> {delivery['rectangles']} rectangles, "
          f"median coverage {delivery['median_coverage']}")

    print("\ngear composition, three layers reduced to class fractions:")
    gears = gear_fractions(args.cache, DEPTH)
    for gear, share in gears["mean_area_share"].items():
        print(f"  {gear:22s} mean area share {100*share:5.1f}%, "
              f"dominates {gears['cells_where_each_gear_dominates'].get(gear, 0)} cells")
    print(f"  {gears['mixed_cells']} cells hold more than one gear, "
          f"{gears['single_gear_cells']} hold one")

    report = {
        "source": {
            "service": emodnet.WFS,
            "layer_gear": intensity.gear,
            "year": intensity.year,
            "averaging_window": intensity.averaged_over,
            "licence": "CC-BY 4.0, no limitations on public access",
            "attribution": emodnet.ATTRIBUTION,
        },
        "c_squares": {
            "count": intensity.n,
            "lat_min": round(float(intensity.lat.min()), 3),
            "lat_max": round(float(intensity.lat.max()), 3),
            "area_km2_min": round(float(intensity.box_area_km2.min()), 3),
            "area_km2_max": round(float(intensity.box_area_km2.max()), 3),
            "area_ratio": round(float(
                intensity.box_area_km2.max() / intensity.box_area_km2.min()), 4),
        },
        "ecoregions": rows,
        "ranking_published": published,
        "ranking_area_correct": corrected,
        "ecoregions_that_move": moved,
        "ecoregion_agreement": agreement,
        "rectangle_delivery": delivery,
        "gear_composition": gears,
    }
    path = OUT / "ices_fishing_intensity.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\nwrote {path}")
    print(f"\n{emodnet.ATTRIBUTION}")


if __name__ == "__main__":
    main()
