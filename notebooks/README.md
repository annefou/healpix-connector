# Tutorials

These notebooks teach **the library**. Each one is short, runs end to end, and
needs nothing but a network connection: no account, no API key, no credentials.

| | | teaches |
|---|---|---|
| 01 | `01_getting_started.py` | depth and equal area, regions, connectors, provenance |
| 02 | `02_equal_area.py` | equal area on real data: what it changes, and what it does not |
| 03 | `03_changing_scale.py` | exact roll-up by the parent relation, and the two ways to get it wrong |
| 04 | `04_reporting_grids.py` | one store served onto the EEA grid, UTM and ICES rectangles |

```bash
pixi run -e notebooks jupyter lab notebooks/01_getting_started.ipynb
```

Read them in order: 02 and 03 establish the two properties 04 relies on.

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
