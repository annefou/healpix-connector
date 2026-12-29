# `healpix_connector.connectors.dwca`

Darwin Core Archives: occurrence records from a download, as core records.

A Darwin Core Archive (DwC-A) is how repositories hand over record-level data in
bulk: a GBIF download (with its DOI), an IPT resource, an OBIS export. It is a
zip holding data tables, a `meta.xml` that says which column is which Darwin
Core term, and usually an `eml.xml` with the dataset's metadata. GBIF's
`SIMPLE_CSV` download is the same idea without `meta.xml`: one tab-separated
table whose header row holds the term names; it is read too.

Two layouts are handled:

* **Occurrence core** (GBIF downloads, most IPT occurrence datasets): one row per
  record.
* **Event core with an Occurrence extension** (sampling-event datasets, common in
  OBIS): an occurrence often states no position or date of its own. Each one
  inherits the fields it lacks from its event, and an event from its parent
  events (`parentEventID`), the way the archive defines them.

The archive is read in chunks and filtered to the region chunk by chunk, so a
download of millions of records never has to fit in memory. Nothing is mirrored:
`healpix_connector.connectors.gbif.download_records` deletes the archive
after reading it unless asked to keep it.

## `layout`

```python
layout(z: zipfile.ZipFile) -> dict
```

The archive's core and extensions as reading recipes (from `meta.xml`, or guessed
from a single header-row table such as a GBIF `SIMPLE_CSV` download).

## `eml_summary`

```python
eml_summary(z: zipfile.ZipFile, lay: dict | None=None) -> dict
```

Title, DOI and package id from the archive's EML, where it has one.

## `read`

```python
read(path, region: Region | None=None, *, source: str | None=None, taxonomy: str | None=None, taxonomy_key: str | None=None, keep_terms: tuple[str, ...]=(), chunk_rows: int=CHUNK_ROWS) -> Result
```

Occurrence records of a Darwin Core Archive, as core records.

`region` keeps only the records inside it (exact test); records without
coordinates are dropped and counted either way, since they have no cell.
A GBIF archive (it has `gbifID`) gets the same native fields as a search-API
record; any other gets `record_id` = `occurrenceID`. `taxonomy` names
the taxonomy its taxon ids belong to: an archive does not say, so say it when
you know (a GBIF download's `checklistKey`, WoRMS for OBIS); otherwise it is
reported as `"as published"`. `keep_terms` keeps further Darwin Core terms.
