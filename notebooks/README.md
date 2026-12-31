# Tutorials

These notebooks teach **the library**. Each one is short, runs end to end, and
needs nothing but a network connection: no account, no API key, no credentials.

| | | teaches |
|---|---|---|
| 00 | `00_store_once.py` | **start here**: store once, then report, compute, combine and feed EBVs, digital twins and AI |
| 01 | `01_getting_started.py` | level and equal area, regions, connectors, provenance |
| 02 | `02_equal_area.py` | equal area on real data: what it changes, and what it does not |
| 03 | `03_changing_scale.py` | exact roll-up by the parent relation, and the two ways to get it wrong |
| 04 | `04_reporting_grids.py` | one store served onto the EEA grid, UTM and ICES rectangles |
| 05 | `05_species_cubes.py` | use a species cube that is already online: maps, EEA grid, what a count is worth |
| 06 | `06_sea_depth.py` | combine a species cube with another HEALPix dataset, the depth of the sea |
| 07 | `07_species_richness.py` | where are the most species, and is it only because more people looked? |
| 08 | `08_records_to_ebvs.py` | two Essential Biodiversity Variables from one store, and a third from satellites stored the same way |
| 09 | `09_any_grid.py` | European, global, polar and national grids from one store, and how long each takes |
| 10 | `10_digital_twin.py` | species records beside the DestinE Climate DT, past and 2040s, and the step from a sphere to WGS84 |

```bash
pixi run -e notebooks jupyter lab notebooks/00_store_once.ipynb
```

Start with 00, which shows what the library is for, then 09 for grids, 08 if you work with EBVs, and 10 for digital twins. 01, 03 and 04
teach the library itself. 02 is background, for readers who want to see what equal area is
worth. 05 stands alone, and is the one to send to somebody who only wants to use the data.

## Figures

These are read by biologists before they are read by programmers, so every
claim that can be a picture is one. `tutorial_plots.py` holds the map
boilerplate: a coastline basemap, real HEALPix cell polygons via
`healpix_geo.nested.vertices`, lon/lat boxes, and an equal-area projection for
figures that are *about* area (on a plain lon/lat plot a box at 70N is drawn as
wide as one at 40N, which hides exactly what tutorial 02 is showing).

It is deliberately not part of the library. GRID4EARTH has `healpix-plot` for
serious rendering; this is only here so a notebook can draw a map in three
lines instead of twenty.

It is a plain module rather than a notebook, which is why the `notebooks` task
globs `notebooks/0*.py` and `notebooks/1*.py`, and not `notebooks/*.py`.

## Data kept here

`extracts/climate-dt-sea-temperature.zarr` (about 300 KB) is what tutorial 10 reads. It holds only averages
over 10 or 25 years, made by `examples/climate_dt_sea_temperature.py`: the DestinE terms do not allow
passing on the original data. *This data is created based on data of the European Commission but has
been modified by LifeWatch ERIC.*

## How these are authored

The **`.py` is the source of truth** and the `.ipynb` is generated from it by
jupytext. That way a diff shows the prose and the code rather than cell ids and
base64-encoded images, and a committed notebook cannot show output its code no
longer produces.

```bash
pixi run -e notebooks notebooks     # regenerate and execute every .ipynb
```

Edit the `.py`. If you edit the `.ipynb` instead, run
`jupytext --to py:percent notebooks/<name>.ipynb` before committing.

## What does not belong here

A tutorial teaches an API. A **use case answers a question**, and those live in
their own repositories, one per study:

- [`coastal-dggs-replication`](https://github.com/annefou/coastal-dggs-replication)
  — a replication of Bousquin (2021) on DGGS for coastal environments.

The split is deliberate and worth keeping. A study needs things a library
tutorial must not take on: its own pinned data, often credentials, a Snakemake
pipeline, a Zenodo release with its own DOI, and in the FORRT case a
nanopublication chain recording the claim it tests. Putting one of those in
`notebooks/` would make every user of the library install and carry it.

It also keeps the honesty straight. A tutorial may use a small, convenient
example and say so. A study has to defend its data, its scope and its
limitations, and be citable as the thing that did. Those are different
contracts, and mixing them lets a demonstration get quoted as a finding.

So: if it shows you **how to use `healpix-connector`**, it goes here. If it
claims something **about the world**, it gets a repository.
