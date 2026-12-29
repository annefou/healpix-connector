# `healpix_connector.connectors.obis`

OBIS occurrence connector.

Same contract as the GBIF connector: records are read from OBIS on request and
never mirrored, each one keeps its own identifier, and the taxonomy it was
grouped by is part of the result.

Three things differ from GBIF and are visible in the API here:

* **Taxonomy is WoRMS**, not the Catalogue of Life, so a name resolves to an
  AphiaID. Reconciling the two is the caller's job (ChecklistBank), and
  `match_name` states which backbone it used.
* **Paging is a cursor**, not an offset: `after` takes the last record id
  seen, so deep paging does not collapse the way GBIF's does.
* **There is no per-query DOI.** GBIF mints one for a download; OBIS does not,
  so a published analysis pins its records by listing the dataset ids and the
  retrieval date, which `search` records in its provenance.

## `normalise`

```python
normalise(rec: dict) -> dict
```

Keep identity, position, time, taxonomy and OBIS's own quality flags.

`flags` is passed through rather than acted on: `ON_LAND` on a marine
record, or `NO_ACCEPTED_NAME`, is the repository's own judgement and
belongs in the result, not in a filter we invent.

Returns the core record (`_common.CORE_FIELDS`) plus OBIS's native fields.

## `match_name`

```python
match_name(name: str, session=None) -> dict
```

Resolve a scientific name to an AphiaID through OBIS's taxon endpoint.

## `statistics`

```python
statistics(region: Region, *, aphia_id: int | None=None, filters: dict | None=None, pad_deg: float=0.05, session=None) -> dict
```

Counts for a region without paging through it: records, species, datasets, years.

Takes the same taxon and filters as `search`, so the count describes
the query that will actually be paged.

## `search`

```python
search(region: Region, *, aphia_id: int | None=None, filters: dict | None=None, pad_deg: float=0.05, session=None, max_records: int=50000) -> Result
```

Records in `region`, filtered exactly to it after the repository query.

The query polygon is padded, because HEALPix cell edges are not straight in
longitude and latitude; the padding is then removed by an exact test, so it
never leaks into the result.

## `dataset_metadata`

```python
dataset_metadata(dataset_id: str, session=None) -> dict
```

Title, citation, publisher and DOI of one OBIS dataset.

Many datasets carry no DOI; the field is then `None` rather than a guess.
