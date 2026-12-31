# CLAUDE.md — healpix-connector

Package that connects existing data repositories (GBIF, OBIS, Darwin Core archives, STAC
sources) to HEALPix. **Living Atlases is deliberately not a connector**: NBN Atlas *is* the
UK's GBIF node, so 90,097 of its 102,269 `Lutra lutra` records reach GBIF already (measured
2026-12-29), and of five European portals probed that day only NBN answered at all. A second
route to records `gbif` already returns is not worth the maintenance surface.

Design note: "GRID4EARTH HEALPix data service, with a biodiversity extension"
(shared Claude Doc; ask Anne for the link).

## Conventions (break these and results are silently wrong)

- NESTED ordering only; parent = cell >> 2.
- Always pass `ellipsoid="WGS84"` to healpix-geo: its default is `"sphere"`.
  Use `healpix_connector.conventions.ELLIPSOID`.
- Say *level* in code and prose (changed from *depth* on 2026-12-31, to follow healpix-geo #147 and
  #266). It is `refinement_level` in CF and Zarr metadata, and still `depth` in `healpix_geo.nested`: map
  at the boundary. Keep *depth* for the sea. Old names (`depth=`, `.depth`, `at_depth`) work until 1.0
  through `conventions._was_depth`; new functions do not need it.
- Occurrences are read on request, never mirrored. Large requests use a GBIF
  download (record-level, with DOI), read by `gbif.download_records` (archive deleted after
  reading unless `keep_archive`). Any Darwin Core Archive (IPT, OBIS export) goes through
  `connectors.dwca.read`, which joins Event-core occurrences to their (parent) events.
- GBIF: always send `checklistKey` and record the taxonomy + version used. GBIF.org
  defaults to Catalogue of Life XR; the occurrence API still defaults to the legacy
  backbone. Use `gbifID` for record identity.
- OBIS: taxonomy is **WoRMS** (AphiaID), paging is a **cursor** (`after`), and there is
  **no DOI for a query** - pin a result by its dataset ids plus the retrieval date. Pass
  OBIS's own `flags` (ON_LAND, NO_DEPTH, DEPTH_EXCEEDS_BATH, NO_ACCEPTED_NAME) through
  rather than filtering on them. Count with `/statistics` before paging, and give it the
  same taxon and filters as the search or the count describes a different query.
- Time matching keys on `eventDate`, never on publication date; report both.
- Every connector's `normalise` returns `connectors._common.CORE_FIELDS` (plus its repository's
  native fields) and reuses `_common`'s `get_json`, `Result`, `TooManyRecords`, `keep_in_region`
  and `to_cells`. A new connector is added to `CONNECTORS` in `tests/test_connector_contract.py`.
- Every environmental source ends as a DGGS dataset (`dggs_zarr.cell_dataset`, a `to_dataset`
  method on live sources) read by `sample.from_dataset` / `open_source`. A time axis is CF
  (`time` + `bounds` → `time_bnds`, exclusive end). A record is sampled at the one step that
  contains its whole `eventDate`; a date spanning several steps gets NaN, never the nearest step.
- Library first: CLI and MCP only wrap library functions. No LLM in any pipeline.

## Commands

- Tests: `pixi run -e test test`

## Git

- Commit as `Anne Fouilloux <anne.fouilloux@lifewatch.eu>`. Claude may add its
  Co-Authored-By trailer (Anne's decision, 2026-11-04).

## Temporary code (to move upstream once test 1 settles the method)

- `binning.py` **stays here** (settled 2026-12-29). healpix-resample >= 2026.12.0 has `std`/`var`
  and `sample_count` on `GroupByResampler` (#63, PR #136), but unweighted, with NaN propagating and
  counted, and it needs torch. Ours weights by area, skips NaN and reports coverage.
- `sources/chelsa.py` (and a future WorldClim converter): **stays here for now.** healpix-convert
  answered (#11, 2026-10-05): a shared core plus built-in or third-party *settings*, not one
  converter per dataset; its ERA5/CAMS/Climate DT converters are temporary and will be rebuilt on
  the core. Built-in only if the source is public and stable, fits a small CI-run notebook, and
  needs no dependency beyond the core's (CHELSA needs rasterio). Revisit when third-party settings
  exist (healpix-convert #18).
- `sources/climatedt.MonthConverter` → healpix-convert: `ClimateDTConverter` takes a single
  date and builds its cache name from it, so a MARS date range (which Polytope accepts, and
  which turns 7,305 requests for a decade into 120) cannot be cached. Ask for a date range
  plus a filename-safe cache tag; everything else there is used unchanged.
- `PSFResampler` rings into negative values on precipitation (114 of 480 Iberian cells, a
  January mean; `lam` up to 0.1 only reduces it to 71). **Fixed upstream** (healpix-resample
  #72, in releases >= 2026.10.2): `resample(..., clip=(0.0, None))`, a bounded fit, not a clip
  after it. We require >= 2026.10.2; `sources/climatedt` uses it for `LOWER_BOUND` variables.
- Status of every upstream request is at the top of `docs/upstream-issues.md`; keep it there,
  not here. After the upstream PRs land, delete the local converter; the connector reads
  converted data through STAC.

## Measured limits (do not rediscover)

- GBIF search: deep paging collapses, with or without a geometry filter. Measured
  2026-09-22: 0.5 s per page at offset 0, 0.4 s at 6,000, **361 s at 12,000**
  (394 s for the same query without geometry). Hence
  `gbif.PRACTICAL_PAGING_LIMIT = 5,000`; beyond that use a download.
- Climate DT **generation 1** (what healpix-convert requests): **no monthly stream** (`clmn`, `mnth`
  return 400); only hourly `clte`. Served for **2020-2039** only (2018 and 2040 are
  refused). `tp` is an hourly accumulation, too large for decadal work; use param
  **260048 `tprate`** (instantaneous rate, kg m-2 s-1). Date ranges and several
  params in one request work (a month, 2 params, 2 times ~ 46 MB in seconds).
  The GRIB is native `gridType=healpix, Nside=128, orderingConvention=nested`,
  i.e. level 7 **on a sphere** - look study cells up with `ellipsoid="sphere"`
  rather than assuming ids match WGS84 ones.
  Measured 2026-09-22.
- Climate DT **generation 2** (measured 2026-10-23, IFS-FESOM on LUMI, IFS-NEMO on MareNostrum 5):
  monthly stream `clmn` exists at `high` (level 10) and `standard` (level 7), hist 1990-2014 and
  SSP3-7.0 2015-2049; it has `avg_2t`, `avg_tprate`, `avg_2d` but **no monthly max/min temperature**,
  and **short names can resolve to other fields** (`mx2t24` returned `avg_snswrfcs`): request by
  numeric id and check `paramId` of every message. MareNostrum 5 drops ~500 MB transfers; ask for
  one parameter and half a year. Source: `sources/climatedt_monthly.py`; the service facts are in
  `sources/climatedt_gen2.json` (update that file, not the code).
- Sphere -> WGS84 for same-size grids: `resampling.BilinearConservative` (healpix-resample bilinear,
  conservative mode, normalised) differs from an exact polygon overlap by 0.07 degC on average at
  level 10; taking the same id instead is off by 0.80 degC (6.7 at the 99th percentile). Never PSF.
- CHELSA's published bio layers, checked against its **own** monthly layers (a 1-degree
  window at 39N 6W, `examples/verify_chelsa_scaling.py`): `bio4` = **100 x the population
  standard deviation** (ratio 100.00; ddof=1 gives 95.74), which is WorldClim's convention
  and is stated nowhere: the file specification says degC, and the GeoTIFFs carry only
  scale 0.1 / offset 0, no unit and no nodata (checked 2026-11-04). `bio15` is a **coefficient of variation in percent**, not
  kg m-2 as documented (ratio 1.000). `bio12` matches the sum of the 12 monthly layers
  exactly. The specification lives on EnviDat, not chelsa-climate.org, whose spec URLs 404.
- **DestinE terms** (upgraded access, v1.0, 18 October 2024; read 2026-12-31). Never commit, upload or
  attach original Climate DT fields, reprojected or cut out ones included (art. 2.5). Results from which the
  original cannot be recovered, such as averages over many years, may be shared (2.3), with the credit
  sentence of art. 3.4 beside them. Climate DT gen 2 DOI: 10.21957/79c6af3105.
- The polytope client calls `sys.exit` on a refused request: catch `SystemExit`.
- Climate DT is **not** ours to re-implement: the request, endpoint, conventions and the
  sphere→WGS84 resampling come from healpix-convert (public, PyPI, byte-identical to the
  private GRID4EARTH `legacy-converters`). `healpix_resample.NearestResampler(ellipsoid=
  "WGS84")` - healpix-convert's declared resampler for these fields - reproduces a manual
  spherical-cell lookup exactly (max diff 0 K), so use it rather than hand-rolled indexing.
- healpix-convert pulls `torch`; the CUDA wheels do not fit on a normal working disk, so the
  `climatedt` feature pins the CPU wheel via the PyTorch CPU index.
- GBIF answers 429 to bursts; `_get` retries on 429 and 5xx, honouring `Retry-After`.
- Polygon holes, measured against ICES's published areas 2026-12-29. Two rules that look
  like details and are not. **Holes belong to the geometry, not to their part**: ICES area
  27.1.b arrives as 151 parts whose shells total 1,654,007 km2 and whose inner rings total
  106,669 km2, Novaya Zemlya and Franz Josef Land being filed under parts whose own shells
  come to 12 km2 between them. Subtracting per part leaves the islands in. **Touched is not
  contained**: drop only cells a hole *contains* from the covering set, and cells a hole
  *touches* from the interior set. At level 10 a cell is 41 km2, so the other way an islet of
  0.5 km2 takes all of it, and 27.3.d.29's 9,654 holes gave 29,267-36,442 km2 against a true
  47,083. Both bugs were in `sites`, so Natura 2000 and EUNIS were affected too, and both
  showed up as bounds on the wrong side of a published figure rather than as an exception.
- ICES's own ecoregion layer spells it **"Norwegean Sea"**. A join on the name silently drops
  every c-square in it (961 of 34,038 in `examples/ices_fishing_intensity.py`) and raises
  nothing. ICES's published `Area_km2` is otherwise reliable: a signed shoelace in
  (lon, authalic_sin(lat)) reproduces it to 1.0000 for every area checked.
- ICES reference layers refuse bulk geometry: `f=geojson` over a whole layer answers HTTP 500
  and Esri JSON answers zero features, because one ecoregion is 7.3 MB, 2,152 rings and
  178,098 points. Fetch one feature at a time; `maxRecordCount` is 2,000.
- Area indicators (`indicators.py`, 2026-12-29). The GBF, the EU Nature Restoration
  Regulation and OSPAR/MSFD all report **a ratio of two areas**, and on equal-area cells a
  ratio of cell counts is that ratio with no weighting step to get wrong. Two rules:
  **`share_bounds` varies the subset and holds the region fixed.** The region's own boundary
  uncertainty moves the denominator and is reported separately as `region_area_bounds_km2`,
  not folded in: smallest-numerator over largest-denominator gives an interval so wide it
  says nothing, and a policy figure has to be one somebody can defend rather than one nobody
  can contradict.
  **Bounds collapse to a point for a plain cell array, and that is correct.** An array of ids
  does not know where its boundary is ambiguous; only a `Site` carries interior, centre and
  covering. Widening a bare array's interval would invent an uncertainty nobody measured.
  **Coarsening a change set is not net-preserving.** `Change.at_level` coarsens gained, lost
  and retained independently, so a gained cell and a neighbouring lost one roll up into the
  same parent and it appears in both. Measured: Greater North Sea against ICES area 27.4.b
  nets -387,730 km2 at level 10 and -501,354 km2 at level 8, with 3 parents in both
  directions. Always report the level beside the number. `to_level` refuses to refine, since
  a coarse cell does not say which children were in the set.
  Equal-area cells make **area** statistics unbiased and do nothing about **sampling** bias,
  so an indicator built on occurrence records inherits that bias undiminished. Do not claim
  otherwise.
- TRY plant traits (measured 2026-12-29 on `rtry`'s bundled requests 15160 and 15161).
  **No API**: register, choose trait ids, request through the portal, get a request id,
  download a file. So `traits.read` is a reader, not a connector, and nothing is mirrored.
  Data is **CC-BY-4.0** and each trait record carries its own `Reference` the licence
  obliges you to cite. The portal is **offline until 2027-01-05** ("security issues").
  An export is **mostly not traits**: 150 trait rows in 1,782 and 107 in 4,627. The rest is
  ancillary, and that is where the coordinates are -- a trait value and its latitude,
  longitude, altitude and biome are separate rows sharing an `ObservationID`.
  **A coordinate comes from `StdValue` and nothing else.** 14 of request 15160's 98 Latitude
  rows have no `StdValue` and hold `OrigValueStr` `0`, which is a missing value written as a
  number: a fallback puts 14 measurements at 0N 0E and raises nothing. Where `OrigValueStr`
  *is* populated it is the original text, often a range in degrees and minutes
  ("38d41' - 39d7' N"), and `StdValue` is TRY's standardised midpoint. 87 of 150 and 62 of
  107 trait rows place on a cell.
  `ErrorRisk` (distance to the trait mean in standard deviations) is **not rare**: 13 of 150
  and 15 of 107 exceed 3 SD, so 9 and 14 per cent. Pass it through, as with OBIS's flags.
  `UncertaintyName` **is empty in both requests** -- the column exists but carries nothing
  there, so do not claim TRY always declares uncertainty.
  Parse with `csv.QUOTE_NONE`: values carry unbalanced quote characters and a reader that
  honours them swallows following rows into one field. `rtry` reads with `quote=""` likewise.
- OBIS (measured 2026-09-22): `size` caps at 10,000 (10,001 -> HTTP 400); `after` cursor
  paging works; `fields=` trims the 68-field record; `/statistics` returns records, species,
  taxa, datasets and yearrange for a region without paging. Positional uncertainty is
  usually absent - 23 of 200 records in a Galician box stated it.
