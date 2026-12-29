# `healpix_connector.connectors.gbif`

GBIF occurrence connector.

Rules (see CLAUDE.md): always send `checklistKey` and record the taxonomy
used; identify records by `gbifID`; up to `PRACTICAL_PAGING_LIMIT` records via
the search API by default, beyond that a GBIF download (record-level, with a DOI). Nothing is mirrored.

## `normalise`

```python
normalise(rec: dict, checklist_key: str) -> dict
```

Flatten one search-API record, keeping identity, position, time, taxonomy and the
fields filters need: country, GBIF's own issue flags (passed through, not acted on)
and `occurrenceStatus`, so that absence records are never read as presences.

Returns the core record (`_common.CORE_FIELDS`) plus GBIF's native fields.

## `match_name`

```python
match_name(name: str, *, checklist_key: str=COL_XR, session=None) -> dict
```

Resolve a scientific name to a taxon key under `checklist_key` (GBIF v2 match).

Returns the key, the matched name, its rank and GBIF's match type. Callers
should treat anything other than an EXACT match as needing review, as GBIF
Alert does, rather than guess.

## `search`

```python
search(region: Region, *, checklist_key: str=COL_XR, taxon_key: str | None=None, filters: dict | None=None, pad_deg: float=0.05, session=None, max_records: int=PRACTICAL_PAGING_LIMIT) -> Result
```

Records in `region` via the search API, filtered exactly to the region.

`max_records` bounds the work. It defaults to `PRACTICAL_PAGING_LIMIT`,
well below the API's own ceiling, because deep paging becomes pathologically
slow (see that constant). Raise it deliberately, or use a download.

## `download_metadata`

```python
download_metadata(key: str, session=None) -> dict
```

Metadata of an existing GBIF download: DOI, request, record count, taxonomy.

## `download_records`

```python
download_records(key: str, region: Region | None=None, *, session=None, keep_archive: str | Path | None=None, keep_terms: tuple[str, ...]=()) -> Result
```

Records of an existing GBIF download (record-level, with its DOI), as core records.

The way past `PRACTICAL_PAGING_LIMIT`: make the download on GBIF.org or with
the download API (an account is needed for that), then read it here. The
archive is fetched to a temporary file and deleted after reading, since
records are never mirrored; pass `keep_archive` (a file path) to keep it, in
which case an archive already there is read without fetching it again.
