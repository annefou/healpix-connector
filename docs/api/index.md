# API reference

Generated from the docstrings by `scripts/build_api_docs.py`.

## Regions and records

- [`region`](region.md): Regions: a bounding box, a polygon, or a set of HEALPix cells.
- [`connectors.gbif`](connectors-gbif.md): GBIF occurrence connector.
- [`connectors.obis`](connectors-obis.md): OBIS occurrence connector.
- [`connectors.dwca`](connectors-dwca.md): Darwin Core Archives: occurrence records from a download, as core records.
- [`connectors._common`](connectors-common.md): What every occurrence connector shares: HTTP retries, the result type, the exact region filter, cell assignment, and the core record every connector returns.
- [`traits`](traits.md): TRY plant trait exports on the HEALPix grid.
- [`cells`](cells.md): Records to HEALPix cells, with positional-uncertainty footprints.

## Environmental sources

- [`sources.chelsa`](sources-chelsa.md): CHELSA v2.1 bioclimatic climatologies (1981-2010, ~1 km) on HEALPix.
- [`sources.emodnet`](sources-emodnet.md): EMODnet Human Activities fishing intensity, as HEALPix cells.
- [`sources.geotiff`](sources-geotiff.md): Windowed reads of cloud-hosted GeoTIFFs (EPSG:4326), with scale/offset applied.
- [`sources.gridded`](sources-gridded.md): A coarse regular grid sampled onto HEALPix cells.
- [`sources.climatedt`](sources-climatedt.md): Climate DT (DestinE, IFS-NEMO) as a source of cell values.
- [`sources.climatedt_monthly`](sources-climatedt_monthly.md): Climate DT generation 2 monthly means (stream `clmn`) as a source of cell values.
- [`dggs_zarr`](dggs_zarr.md): GRID4EARTH DGGS-Zarr metadata, matching healpix-convert's output.

## Matching and scale

- [`sample`](sample.md): Attach environmental values to cells and records, with their support, valid time and uncertainty components.
- [`binning`](binning.md): Area-weighted binning of a fine lon/lat grid into HEALPix cells.
- [`resampling`](resampling.md): Conservative bilinear resampling onto a fixed set of WGS84 cells.

## Areas and reporting

- [`sites`](sites.md): Protected sites and other named areas, as sets of HEALPix cells.
- [`indicators`](indicators.md): Area-based indicators: the share of one area that lies in another.
- [`reporting`](reporting.md): HEALPix cells onto a projected reporting grid (the EEA reference grid, and the like).
- [`ices`](ices.md): ICES statistical rectangles: the reporting unit for North Atlantic fisheries.

## Conventions

- [`conventions`](conventions.md): GRID4EARTH conventions, stated once so no module can drift from them.
