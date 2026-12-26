# healpix-connector: issues to file before the HORIZON-NATURE-2027-02-02 deadline (DRAFT)

Drafts only; nothing has been filed. Each issue is written to stand on its own: a reader should not need to
know about the PROOF proposal to act on it. Part B v3 (T4.1, §1.2.6, §1.2.11, §3.2) says the GBIF connector
and healpix-connector "will be operational before PROOF starts"; issues 1–2 make that claim checkable, and
issues 3–5 implement features Part B already describes.

Checked 2026-11-08: v0.2.0 (Zenodo concept DOI 10.5281/zenodo.22904850); not on PyPI or conda-forge;
repository at `annefou/healpix-connector`.

---

## 1. Move to the GRID4EARTH organisation and publish on PyPI and conda-forge

**Why.** The package is cited as a GRID4EARTH output but lives under a personal account and installs only from
source. Users who follow the DOI should land on an institutional repository and be able to `pip install` it.

**Proposal.**
- Transfer the repository to `GRID4EARTH/healpix-connector` once the partners have reviewed it (GitHub keeps a redirect
  from the old URL; update `CITATION.cff`, `codemeta.json`, README badges and the Zenodo integration).
- Publish the core (`healpix-geo`, `numpy`) and the `biodiversity` extra on PyPI with trusted publishing from a release
  workflow; add a conda-forge feedstock.
- Keep the Climate DT extra install-from-lock until `healpix-convert` exposes the public API it needs (see
  `docs/upstream-issues.md`, "What we rely on that may go").

**Done when.** `pip install healpix-connector[biodiversity]` works on a clean machine; the Zenodo record lists the
GRID4EARTH repository; the old URL redirects.

---

## 2. Define and document "operational"

**Why.** "Operational" needs a definition a reviewer or user can check, not just a version number.

**Proposal.** Add `docs/operational.md` stating, and CI enforcing where possible:
- semantic versioning and a changelog; a deprecation policy for public functions;
- a scheduled CI job (weekly) that runs the GBIF and OBIS connectors against the live APIs on a small fixed region
  and fails loudly on schema or behaviour changes (GBIF's checklist default has already changed once);
- supported Python versions and platforms;
- named maintainers (LifeWatch ERIC) and a response target for issues;
- documentation on Read the Docs with every example in `examples/` executed in CI.

**Done when.** The document exists, the scheduled job is green, and the README links to both.

---

## 3. Export results and their provenance as RO-Crate

**Why.** Every result already carries what is needed to cite and reproduce it (download DOI, `checklistKey`,
`source_depth`, `sampled_at_depth`, `resampling_method`, period, producer version). Today that sits in Python
dicts. Writing it as an RO-Crate lets downstream FAIR Digital Object workflows (e.g. a LifeWatch ERIC Metadata
Catalogue record, a nanopublication) consume it without re-deriving anything.

**Proposal.**
- `healpix_connector.rocrate.write(result, path)` producing `ro-crate-metadata.json` (RO-Crate 1.2) with: the data file;
  each input dataset as a `Dataset` with its DOI/identifier and licence; the software (`SoftwareApplication`, version,
  DOI); a `CreateAction` linking inputs, instrument and output; spatial coverage as the HEALPix cell set (depth,
  NESTED, ellipsoid WGS84) and its bounding box in WGS84 (EPSG:4326); temporal coverage.
- Map GBIF exploration results (no DOI) to a clearly marked non-citable entity, so a crate cannot silently cite a search.
- Validate output with `rocrate-validator` in CI.

**Done when.** `examples/` writes a valid crate for a GBIF download and for a Climate DT sample, and the validator passes.

---

## 4. Generalise sensitive locations to a coarser depth before publication

**Why.** Occurrence and site data on private land or for sensitive species must not be published at full
precision. HEALPix NESTED makes generalisation exact: the parent at depth *d* of a cell at depth *D* is
`cell >> 2*(D-d)`.

**Proposal.**
- `generalise(records, depth, *, fields=...)`: replace each record's cell with its parent at `depth`, drop or round
  coordinates to the parent cell centre, widen the stated positional uncertainty to cover the parent cell, and record
  `generalised_to_depth` in provenance.
- Respect GBIF's own generalisation flags where present (do not "un-generalise"; keep the coarser of the two).
- Optional: aggregate counts per parent cell when individual records must not be released at all.

**Done when.** Tests show that no generalised output can be mapped back below the requested depth and that
provenance states the generalisation.

---

## 5. Regions from files and site identifiers (GeoJSON, shapefile, Natura 2000 code)

**Why.** `Region` takes a bounding box, a single polygon as vertices, or a cell list. Real study regions are
multipolygons with holes: Natura 2000 sites, river catchments, burned-area perimeters.

**Proposal.**
- `Region.from_file(path, *, layer=None, where=None)` for GeoJSON and shapefile (MultiPolygon, holes), reading
  coordinates as WGS84 and refusing other CRSs unless a transform is requested explicitly.
- `Region.from_natura2000(site_code)` using the EEA Natura 2000 spatial dataset (cache the download; record the
  dataset version in provenance).
- `Region.to_cells(depth)` via the coverage queries of `healpix-geo` (MOC), so a region can be passed straight to a
  source or a connector.

**Done when.** The Kras (SI3000276) and Doñana (ES0000024) sites can be loaded by code and queried in GBIF and a DGGS
source in one call each.

---

## Later, as PROOF tasks (not before the call)

- Hazard and condition sources: EFFIS burnt areas and fire danger, European Drought Observatory indicators, EFAS,
  ERA5-Land soil moisture, Copernicus Land Monitoring Service layers, SoilGrids (soil carbon for CRCF co-benefits).
- Matched reference cells: propose reference cells similar to restored ones on climate, terrain, land cover and
  baseline condition (supports PROOF's matched restored/reference design).
- The labs' own data: field and citizen-science observations published to GBIF through IPT and read back with a DOI
  (Darwin Core Archive reader exists); a sensor time-series connector (e.g. eLTER sites); registration of outputs in
  the LifeWatch ERIC Metadata Catalogue.
