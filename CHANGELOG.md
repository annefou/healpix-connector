# Changelog

Versions follow [semantic versioning](https://semver.org). Before 1.0, a minor
version may change the public API.

## Unreleased

### Changed
- The size of HEALPix cells is now called `level` everywhere, instead of `depth`, as agreed in GRID4EARTH: `Cube.at_level`, `cell_area_m2(level=8)`, `cube.level`, `MAX_LEVEL`, `indicators.to_level`.
- The old names of functions, arguments and attributes still work, with a `DeprecationWarning`. They will be removed in 1.0.
- Keys in results have changed without an old name: `"level"` instead of `"depth"` in the rows of `to_cells`, and `source_level` and `sampled_at_level` in the provenance.
- Cubes and stores written by earlier versions still open. The other way round, version 0.8 cannot read a cube written from now on.

### Fixed
- Example `natura2000_site_counts.py`: the three 10 km squares around the site hold 47,896 GBIF records, not 29,576. The records read did not cover those squares completely. GBIF is now asked for their total. The counts in the site and in the 1 km squares were complete.

## 0.8.0 (2026-12-31)

### Added
- Tutorial 00, *Store once, use everywhere*: one store reported on four grids, computed at any scale, and combined with sea depth and fishing.
- Tutorial 08, *From records to Essential Biodiversity Variables*: species distributions and taxonomic diversity from one store, and a published forest dataset stored the same way.
- Tutorial 09, *Any grid, in a second*: one cube counted on European, global, polar and national grids, with the time each takes.
- Tutorial 10, *Species records beside a digital twin*: whales, dolphins and porpoises with the sea temperature of the DestinE Climate DT, for the past and the 2040s. Its small dataset of long averages is made by `examples/climate_dt_sea_temperature.py`.
- `ReportingGrid.cell_codes` accepts the squares to name.

### Changed
- The README and the website start with what one common store makes possible. Equal area is now background reading.
- `Cube.on_grid` is much faster on fine grids. It named every square of the grid, over 40 million for Europe at 1 km; it now names only those with records.

## 0.7.1 (2026-12-30)

### Added
- `Cube.in_site`: records per taxon and year inside one site, such as a Natura 2000 site, with the lowest and highest count that the stated uncertainties allow.
- Example `natura2000_site_counts.py`: GBIF records in a small Natura 2000 site, and in the EEA squares that it touches.
- Example `grid_compromise.py`: a global CHELSA layer moved to HEALPix and to two projected grids, with the same measures for each.

### Fixed
- CHELSA moved its files in October 2026, and the old address refuses requests. `sources.chelsa` uses the new one. The tutorials give the same values with it. Annual precipitation (BIO12) differs slightly in the new files: 690.8 instead of 691.2 kg m-2 in the window of `verify_chelsa_scaling.py`.

## 0.7.0 (2026-12-30)

### Added
- `richness`: species per HEALPix cell, and the number expected in an equal sample of records (Hurlbert 1971, ES50), with tutorial 07.
- Tutorial 06: combine a species cube with the depth of the sea (GEBCO 2024 on HEALPix).
- `cube.overlaps`: lists the datasets that seem to hold the same sightings, and `cube.build(..., without_datasets=...)` leaves out a copy and counts it.

### Fixed
- `obis.match_name` and `gbif.match_name` raise an error for an unknown name. They returned no identifier, and a search with none reads every taxon.

### Changed
- The example cubes of European whales, dolphins and porpoises leave out a dataset that is nearly all in another one.
- Tutorial 05 shows how to leave out what instruments recorded, with a cube that has the types of record.

## 0.6.0 (2026-12-30)

### Added
- Tutorial 05: use a species cube at a web address, without downloading it.
- Species cubes keep the type of each record (Darwin Core `basisOfRecord`), written one way for GBIF and OBIS. `Cube.record_types` counts them, and `Cube.select` leaves some out, such as what instruments recorded. Cubes written by earlier versions can still be read, but do not have it.

### Fixed
- The `cube` extra installs `fsspec` and `aiohttp`. Without them, opening a cube at a web address failed after a normal installation.

## 0.5.1 (2026-12-30)

### Added
- Example: a cube of whales, dolphins and porpoises in European seas (`examples/species_cube_folder.py`), compared with the survey-based density maps of Waggitt et al. 2020 (`examples/compare_with_waggitt.py`). A second cube starts in 1980.

### Changed
- `cube_files`: the labels and the README of a cube say that each time step is a whole year. Viewers show only its first day, 1 January.

### Fixed
- `cube_files`: the points of the GeoParquet file, and the STAC bounding box when none is given, had longitudes from 0 to 360, so places west of Greenwich could be drawn in the wrong place. They now run from -180 to 180.

## 0.5.0 (2026-12-30)

### Added
- `cube`: occurrence counts per taxon, year and cell, stored once at the finest HEALPix level and converted on request to coarser cells or the EEA grid, with a lowest and highest count for uncertain positions. Records dated in the future are left out and counted, like other unusable dates. Tested with 2.4 million records.
- `cube_files`: write a cube as a folder: the cube as Zarr v3 (GeoParquet on request), source datasets and licences, STAC item and RO-Crate, and read it back.
- `sample.open_source` reads stores from a web address, and one level of a store with several.
- `obis.dataset_metadata` returns the dataset's licence.
- The `cube` and `geoparquet` extras.

### Fixed
- `obis`: a record without `eventDate` gets its year from the publisher's `year` field. OBIS fills its own year from `eventDate` only, so such records looked undated.

### Changed
- Uncertainty circles are drawn more precisely: about 2 % of the cells listed are not really touched, against 19 % before. None was or is missed. `footprint_cells` lists slightly fewer cells.
- The `convert` extra needs xarray 2025.1.2 or later.

## 0.4.0 (2026-12-29)

### Added
- `indicators`: the share of one area that lies in another, with bounds, and the change between two states.
- `traits`: read a TRY plant trait export onto the grid.
- `ices`: ICES areas and ecoregions as ready-made cell sets.
- `Site.centre` and `Site.area_km2`: a single area estimate, from the cells whose centre is inside.
- Four tutorials, published at <https://annefou.github.io/healpix-connector/>.
- An API reference, a contributing guide and this changelog.

### Fixed
- `sites`: an island inside a hole is part of the site again. It was dropped, so areas were too small.
- `sample`: a record date that cannot be read is reported in `time_status` instead of stopping the run, and a date range is compared with the period as a whole (`partly outside`).
- `sites`: holes are subtracted across all parts of a geometry, and a hole smaller than a cell no longer removes it.
- `reporting`: UTM zones follow the published exceptions for Norway and Svalbard.
- `ices.rectangle_name` accepts longitudes in either convention.
- `__version__` is read from the package metadata. Version 0.3.0 reports itself as 0.2.0.

### Changed
- The `convert` extra needs healpix-resample 2026.10.2 or later.

### Removed
- The `h3` dependency.

## 0.3.0 (2026-12-26)

### Added
- `reporting`: fill the EEA reference grid or a UTM grid from one HEALPix store.
- `ices`: ICES statistical rectangles.
- `sites`: named areas as cell sets, with bounded area.
- `sources.emodnet`: EMODnet fishing intensity by gear type.
- `connectors.dwca`: Darwin Core Archives.
- `binning.coarsen` and `binning.bin_categories_to_cells`.
- `conventions.cell_area_m2` and `resampling.take_by_cell`.

### Changed
- DGGS-Zarr output follows the zarr-conventions/dggs profile, so the attributes differ from earlier versions.
- STAC items state a unit, scale and nodata value for every band.

### Fixed
- `ices.cells_to_rectangles` no longer loses cells west of Greenwich.

## 0.2.0 (2026-10-23)

### Added
- `sources.climatedt_monthly`: Climate DT generation 2 monthly means.
- `resampling.BilinearConservative`: sphere-to-WGS84 resampling.
- GBIF records keep `countryCode`, `year`, `occurrenceStatus` and `issues`.

## 0.1.0 (2026-09-22)

First release: the GBIF connector, CHELSA and Climate DT sources, and matching of
records to environmental values.
