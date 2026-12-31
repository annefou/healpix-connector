# healpix-connector

Connect existing data repositories to the [HEALPix](https://healpix.sourceforge.io/) discrete global grid, the way the [GRID4EARTH](https://grid4earth.eu) project uses it: NESTED ordering on the WGS84 ellipsoid.

Every value it returns states its **support** (HEALPix level), its **valid time** and its **uncertainty**, together with the identifiers needed to cite and reproduce it.

## Why it exists

**Store once, then report, compute and combine on any grid.** A report to the European Union wants
the EEA grid, fisheries advice wants ICES rectangles, and a climate model has a grid of its own.
Instead of one copy of the data for each, healpix-connector keeps one, on HEALPix cells:

| From one store | How |
|---|---|
| **Report** | count again on the EEA grid, UTM, ICES rectangles or inside a protected site |
| **Compute** | go from local to global scale by adding cells, exactly for counts |
| **Combine** | join species, climate, sea depth and fishing by cell number, once each is on the grid |
| **Feed** | Essential Biodiversity Variables, digital twins and AI, which all need many sources organised in one way |

It solves how data is **organised and stored**. It does not add the metadata, quality checks or expert
judgement that those last uses also need. See it work in
[`00_store_once`](notebooks/00_store_once.ipynb).

Biodiversity studies combine species records with environmental data, and the two rarely share a
grid. Joining them by hand hides choices that change the result: a record known to within 5 km is
read against a 1 km pixel, a 2020 observation is matched to a 1981-2010 climate, or cells that
shrink towards the poles are counted as if they were equal.

The package puts both on one equal-area grid and keeps those choices visible in the result.
It is for ecologists and biodiversity data scientists who work in Python, and for people who
report areas or indicators on official grids such as the EEA reference grid or ICES rectangles.

It does not correct for where people looked: equal-area cells remove area bias, not sampling bias.

## Installation

The package needs Python 3.11 or later. It is not on PyPI yet, so install it from GitHub:

```bash
pip install "healpix-connector[biodiversity] @ git+https://github.com/annefou/healpix-connector"
```

| Extra | Adds |
|---|---|
| none | regions, sites, area indicators, ICES units, TRY trait exports |
| `biodiversity` | the GBIF, OBIS and Darwin Core Archive connectors |
| `cube` | species cubes, on any HEALPix level or the EEA grid, saved as Zarr v3 |
| `geoparquet` | optional: an extra copy of a species cube for QGIS and other table tools (Zarr is the main format) |
| `convert` | environmental sources, matching and reporting grids (installs PyTorch, a large download) |

Combine extras with a comma: `[biodiversity,convert]`. On Linux, `convert` installs the GPU build of
PyTorch, which takes several GB. If you have no GPU, install the smaller CPU build first:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`. To install a release, add its tag to the
address, for example `@v0.8.0`.

To get the exact versions we test with, use [pixi](https://pixi.sh) from a clone of the repository:

```bash
git clone https://github.com/annefou/healpix-connector
cd healpix-connector
pixi run -e test test
```

Climate DT also needs a DestinE account and the `climatedt` pixi environment.

## What it does

- **Occurrence connectors.** Read records from GBIF, OBIS and any Darwin Core Archive for a
  region (bounding box, polygon or HEALPix cells), and return each record with its cell, the
  cells its positional uncertainty covers, the download DOI and the taxonomy used. Records are
  read from the repository on request, never mirrored.
  - GBIF states the taxonomy (`checklistKey`) on every query, because GBIF.org now defaults to
    the Catalogue of Life while its API still defaults to the legacy backbone, and it retries
    when GBIF rate-limits. OBIS uses WoRMS AphiaIDs, cursor paging, region counts before paging,
    and passes the repository's own quality flags through rather than filtering on them; since
    OBIS mints no DOI for a query, a result is pinned by its dataset ids and retrieval date.
- **Environmental sources.** Any dataset published as Zarr following
  [zarr-conventions/dggs](https://github.com/zarr-conventions/dggs) and described by a STAC item
  can be used as a source. Converters: CHELSA climatologies (~1 km), EMODnet Human Activities,
  GeoTIFF and any regular lon/lat grid. Climate DT (DestinE) is read through GRID4EARTH's own
  [healpix-convert](https://github.com/GRID4EARTH/healpix-convert).
- **Matching.** Attach environmental values to records at a declared level, with the record's
  date checked against the dataset's period, and uncertainty kept as separate components. Level
  differences are reconciled explicitly: a coarser source is *inherited*, a finer one
  *aggregated*, and the result says which.
- **Reporting grids.** Serve any projected grid from one HEALPix store rather than storing a
  dataset once per grid it is asked for: the EEA reference grid (ETRS89-LAEA) at 1, 10 and
  100 km, UTM, and ICES statistical rectangles. Agreement with aggregating the source directly
  is 0.001 degC at 10 km, on 2,016 squares.
- **Species cubes.** Count records per species, year and cell, store the cube once at the finest
  HEALPix level, and compute coarser cells or the EEA grid from it on request, with a lowest and
  highest count where positions are uncertain. Saved as Zarr v3 with its source datasets,
  licence, STAC item and RO-Crate. Each count keeps its type of record, so that what instruments
  recorded can be left out: `cube.select(without="MachineObservation")`. Counts are records, not
  abundance. Tested with 2.4 million records.
- **Sightings published twice.** `cube.overlaps` lists the datasets that seem to hold the same
  sightings, so that you can leave a copy out of a cube.
- **Species richness.** The number of species per equal-area cell, and the number expected for the
  same number of records everywhere (Hurlbert's ES50), so that a map does not only show where
  people looked.
- **Protected areas and indicators.** Read site boundaries (Natura 2000, EUNIS or any GeoJSON),
  tag the records inside them, and compute the share of one area that lies in another, with
  bounds for the cells on the boundary, or what changed between two dates.
- **Plant traits.** Read a [TRY](https://www.try-db.org) export and place its measurements on cells.
- **Regions, classes and scale.** A region becomes a set of cells with its area bracketed rather
  than guessed; a categorical layer reduces to the share of each cell's area per class, not a
  majority vote, so minority habitats survive; and a store coarsens by the NESTED parent
  relation, which is exact because four children partition their parent.

## Quick start

```python
from healpix_connector import conventions
from healpix_connector.connectors import obis
from healpix_connector.region import Region

LEVEL = 8  # 649 km2 cells, equal-area everywhere on WGS84

name = obis.match_name("Delphinus delphis")
res = obis.search(Region.from_bbox(-9.5, 42.0, -8.5, 43.0), aphia_id=name["aphia_id"])
rows = obis.to_cells(res.records, LEVEL)

print(f"{len(rows)} records on {len({r['cell'] for r in rows})} cells")
print(f"each cell {conventions.cell_area_m2(LEVEL) / 1e6:,.0f} km2, at every latitude")
print(f"taxonomy {name['backbone']}, datasets {len(res.provenance['datasets'])}, "
      f"retrieved {res.provenance['retrieved_at'][:10]}")
```

```
327 records on 16 cells
each cell 649 km2, at every latitude
taxonomy WoRMS, datasets 10, retrieved 2026-12-30
```

### A species cube

With the extras `[biodiversity,cube]`, the same kind of request becomes a cube of counts, on
HEALPix cells or on the official European grid:

```python
from healpix_connector import cube
from healpix_connector.connectors import obis
from healpix_connector.region import Region
from healpix_connector.reporting import ReportingGrid

box = (-9.5, 42.0, -8.5, 43.0)
found = obis.search(Region.from_bbox(*box), aphia_id=2688)  # whales, dolphins and porpoises
c = cube.build(found.records, provenance=found.provenance)

cells = c.at_level(8)                                  # counts on 649 km2 HEALPix cells
squares = c.on_grid(ReportingGrid.eea(10_000.0, box))  # the same cube on the 10 km EEA grid

print(f"{c.n_records} records of {len(c.taxa)} taxa, {c.table['year'].min()} to {c.table['year'].max()}")
print(f"counted on the EEA grid: {squares['n'].sum()}")
```

```
714 records of 17 taxa, 1943 to 2026
counted on the EEA grid: 714
```

`cube_files.write` saves it as a folder to share, with its sources and licence;
[`examples/species_cube_folder.py`](examples/species_cube_folder.py) does this for whales, dolphins
and porpoises in European seas. **See the result on a map:**
[all species since 1980](https://grid4earth.eu/gridlook-preview/#https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/cubes/european-seas-cetaceans-since-1980/2026-12-30-5/cube.zarr/counts/10::varname=records_total::lat=55::lon=0::alt=9000000::boundlow=0::boundhigh=32::layers=coastlines) or
[harbour porpoise in 2021](https://grid4earth.eu/gridlook-preview/#https://data.grid4earth.eu/trials/annefou-2026-12-30-european-cetaceans/cubes/european-seas-cetaceans-since-1980/2026-12-30-5/cube.zarr/counts/10::varname=records::dimIndices_taxon=43::dimIndices_time=41::lat=55::lon=0::alt=9000000::boundlow=0::boundhigh=20::hidelowerbound=true::layers=coastlines)
(a trial copy, so the address may change; zoom out to see all of Europe).

A cube counts per year, so its time step "1 January 2021" means
the whole of 2021. More records in a year can mean more observers, not more animals.

## Tutorials

Rendered at **<https://annefou.github.io/healpix-connector/>**, with an
[API reference](https://annefou.github.io/healpix-connector/api) generated from the code.

`notebooks/` teaches the library, one short notebook at a time, each needing nothing but a
network connection. Start with
[`00_store_once`](notebooks/00_store_once.ipynb): one store, reported on four grids, computed at any
scale, and combined with sea depth and fishing.
[`09_any_grid`](notebooks/09_any_grid.ipynb) then makes European, global, polar and national grids from
one store, each in about a second, and
[`08_records_to_ebvs`](notebooks/08_records_to_ebvs.ipynb) prepares Essential Biodiversity Variables.
[`10_digital_twin`](notebooks/10_digital_twin.ipynb) puts species records beside the DestinE Climate DT, for
the past and the 2040s. To read records yourself, go to
[`01_getting_started`](notebooks/01_getting_started.ipynb): level, regions, connectors, and what a
result obliges you to cite. To use a species cube that is already
online, go straight to [`05_species_cubes`](notebooks/05_species_cubes.ipynb);
[`06_sea_depth`](notebooks/06_sea_depth.ipynb) then combines it with the depth of the sea,
and [`07_species_richness`](notebooks/07_species_richness.ipynb) maps the number of species, with and
without the effect of how many people looked.

```bash
pixi run -e notebooks jupyter lab notebooks/00_store_once.ipynb
```

Questions answered *with* the library, rather than demonstrations *of* it, live in their own
repositories, one per study. See [`notebooks/README.md`](notebooks/README.md) for why the split
is kept.

## Examples

`examples/` holds worked demonstrations. Most write their result to
`examples/results/*.json`, so the numbers are re-runnable rather than quoted, and most need
nothing but a network connection:

```bash
pixi run -e test python examples/obis_region_records.py
```

| | |
|---|---|
| `eea_reporting_grid`, `bmd_celtic_sea_grids` | one store, many reporting grids |
| `hierarchy_exactness` | exact roll-up by the parent relation, ~300x cheaper than rebuilding |
| `grid_area_errors`, `grid_adjacency`, `seamlessness` | HEALPix against the alternatives |
| `celtic_sea_cross_source` | occurrences and a climate predictor on one integer index |
| `ices_rectangles`, `ices_fishing_intensity` | fisheries reporting units, and area bias in a published product |
| `site_habitat_composition` | a protected site's habitat classes, with exact roll-up |
| `coastal_connectivity` | open water, passages and basins across the land-sea interface |
| `species_cube_folder`, `compare_with_waggitt` | a species cube ready to share, and its check against survey-based maps |
| `grid_compromise` | how much a global climate layer changes on other grids, and what plain averages give |
| `verify_chelsa_scaling` | checking a published dataset's undeclared scaling |

### Results worth singling out

**Rerunning a published study four times.**
[sdm-hotspot-spatial-effort](https://github.com/annefou/sdm-hotspot-spatial-effort) was rerun with
only its covariates changed: as declared-support cell means instead of centre pixels, from ERA5
for the records' own period instead of a 1981-2010 climatology, and from a Climate DT projection,
one decade against another. Its *Contradicted* verdict survives all of them; misidentification
moves between 94.3 % and 96.7 %, against a 47.8-68.6 % reference range, and every effect measured
is the size of the 0.57 percentage point gap between our baseline and the published number. See
`examples/results/test1_verdict.json`, `test3_verdict.json` and `test4_verdict.json`.

**Record counts against surveys.** OBIS records of 12 whale and dolphin species were compared with
the density maps that [Waggitt et al. (2020)](https://doi.org/10.1111/1365-2664.13525) made from
standardised surveys, in 50 km blocks of the North-East Atlantic. A species' share of the records
follows its share of the modelled density (rank correlation 0.84 for harbour porpoise, 0.81 for
common dolphin, 0.26 to 0.64 for the others), and does so better than its raw count for all 12.
Some surveys may be in both. The method was committed before the results:
`examples/results/compare_with_waggitt.json`.

**An undeclared scaling in CHELSA.** `bio4` is 100x the standard deviation, which neither its file
specification nor the GeoTIFF's own GDAL tags say, and `bio15` is a percentage documented as
kg m-2. Both were checked against CHELSA's own monthly layers:
`examples/verify_chelsa_scaling.py`.

**A published product's area bias.** EMODnet publishes fishing intensity per 0.05 degree c-square,
so reading it as a density understates the Barents Sea by 85 % relative to the Bay of Biscay.
Correcting for area does not change the ranking of ICES ecoregions, but it does change how far
apart they are: `examples/results/ices_fishing_intensity.json`.

## Design principles

- **Library first.** Everything is a Python function, and nothing requires an LLM.
- **Built on GRID4EARTH tools**: [healpix-geo](https://github.com/GRID4EARTH/healpix-geo), [healpix-resample](https://github.com/GRID4EARTH/healpix-resample), [healpix-convert](https://github.com/GRID4EARTH/healpix-convert). Generic improvements go upstream to them; what is held here temporarily, and the issues asking for it, are listed in [`docs/upstream-issues.md`](docs/upstream-issues.md).

## Contributing and support

Questions, bug reports and pull requests are welcome: see [`CONTRIBUTING.md`](CONTRIBUTING.md).
Changes between versions are listed in [`CHANGELOG.md`](CHANGELOG.md).

## How to cite

### This software

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22904850.svg)](https://doi.org/10.5281/zenodo.22904850)

Cite the **version you used**. Every result carries it as `producer` (e.g. `"healpix-connector 0.8.0"`) in its provenance.

> Fouilloux, A., & LifeWatch ERIC (2026). *healpix-connector: connect existing data repositories to the HEALPix grid, with declared support, valid time and uncertainty* (Version 0.8.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25831424

```bibtex
@software{healpix_connector_0_8_0,
  author    = {Fouilloux, Anne and {LifeWatch ERIC}},
  title     = {healpix-connector: connect existing data repositories to the HEALPix grid,
               with declared support, valid time and uncertainty},
  version   = {0.8.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25831424},
  url       = {https://doi.org/10.5281/zenodo.25831424}
}
```

| Release | DOI |
|---|---|
| all versions (concept DOI, resolves to the latest) | [10.5281/zenodo.22904850](https://doi.org/10.5281/zenodo.22904850) |
| v0.8.0 | [10.5281/zenodo.25831424](https://doi.org/10.5281/zenodo.25831424) |
| v0.7.1 | [10.5281/zenodo.25805094](https://doi.org/10.5281/zenodo.25805094) |
| v0.7.0 | [10.5281/zenodo.25802052](https://doi.org/10.5281/zenodo.25802052) |
| v0.6.0 | [10.5281/zenodo.25793318](https://doi.org/10.5281/zenodo.25793318) |
| v0.5.1 | [10.5281/zenodo.25791938](https://doi.org/10.5281/zenodo.25791938) |
| v0.5.0 | [10.5281/zenodo.25786465](https://doi.org/10.5281/zenodo.25786465) |
| v0.4.0 | [10.5281/zenodo.25767325](https://doi.org/10.5281/zenodo.25767325) |
| v0.3.0 | [10.5281/zenodo.25657881](https://doi.org/10.5281/zenodo.25657881) |
| v0.2.0 | [10.5281/zenodo.23603498](https://doi.org/10.5281/zenodo.23603498) |
| v0.1.0 | [10.5281/zenodo.22904851](https://doi.org/10.5281/zenodo.22904851) |

The metadata is in [`CITATION.cff`](CITATION.cff); GitHub's *Cite this repository* button reads it and exports APA and BibTeX.

### The data behind a result

Citing this library does not cite the data. Each repository has its own rules, and every connector and source returns what they ask for in its provenance, so a result can be cited without looking anything up again.

| Data | What to cite | Where healpix-connector puts it |
|---|---|---|
| **GBIF**, published results | The **download DOI**, as GBIF requires; also state the taxonomy (`checklistKey`). Make a download for anything you publish: search results have no DOI. | `gbif.download_records(...).provenance`: `doi`, `checklist_key`, `download_created`, `predicate` |
| GBIF, exploration | Not citable as it stands (no DOI). | `gbif.search(...).provenance`: `params`, `checklist_key`, `retrieved_at` |
| **OBIS** | OBIS mints no DOI for a query: cite **each dataset**, plus the retrieval date. | `obis.search(...).provenance`: `datasets`, `retrieved_at`; then `obis.dataset_metadata(id)` for each dataset's `citation` and `doi` (`None` when it has none) |
| **Species cubes** | The cube's DOI if it has one, and its source datasets. The licence is the most restrictive of theirs. | the cube's folder: `datasets.csv` (citation and licence of each), `README.md`, `ro-crate-metadata.json` |
| **Darwin Core Archive** (IPT, OBIS export) | The archive's DOI where its EML states one, otherwise its title and package id. | `dwca.read(...).provenance`: `archive_doi`, `archive_title`, `retrieved_at` |
| **CHELSA** v2.1 | Karger et al., CHELSA v2.1, EnviDat, [10.16904/envidat.228](https://doi.org/10.16904/envidat.228) (CC0-1.0), and the CHELSA paper: Karger et al. (2017), *Scientific Data* 4, 170122, [10.1038/sdata.2017.122](https://doi.org/10.1038/sdata.2017.122). | `sample.provenance(src, level)`: `dataset_doi`, `license`; the STAC item has a `cite-as` link |
| **Climate DT** (Destination Earth) | No DOI. Name the model, experiment, generation, resolution and period, and follow the terms of use of your DestinE access. | `climatedt.SOURCE`, `climatedt_gen2.json`; the dataset's `source`, `source_access` and `resampling_method` attributes |
| Any other DGGS dataset (e.g. ERA5) | Its own DOI and licence. Set them when you write the dataset, or the result cannot carry them. | the dataset's `source_doi` and `license` attributes (e.g. `CoarseSample.to_dataset(..., source_doi=, license=)`) → `sample.provenance`: `dataset_doi`, `license` |

When values were resampled or aggregated onto the grid, `sample.provenance` also states `source_level`, `sampled_at_level`, `resampling_method` and `period`. Report these in the methods section: the same cell id at a different level, or from a different resampler, is a different number.

### The GRID4EARTH tools it builds on

If the grid handling matters to your result, cite these too: [healpix-resample](https://github.com/GRID4EARTH/healpix-resample) ([10.5281/zenodo.21723671](https://doi.org/10.5281/zenodo.21723671)), [healpix-geo](https://github.com/GRID4EARTH/healpix-geo) and [healpix-convert](https://github.com/GRID4EARTH/healpix-convert).

## Credits

Developed by [LifeWatch ERIC](https://www.lifewatch.eu) within GRID4EARTH, an ESA Digital Twin Earth project.

## Licence

[MIT](LICENSE).
