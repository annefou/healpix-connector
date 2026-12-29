# `healpix_connector.connectors._common`

What every occurrence connector shares: HTTP retries, the result type, the exact
region filter, cell assignment, and the core record every connector returns.

The core record is Darwin Core position, time and identity, plus the fields that
make records from different repositories comparable: which repository it came
from (`source`), its identifier there (`record_id`), the dataset, the taxon and
the taxonomy that taxon belongs to, and the repository's own quality flags. Each
connector keeps its repository's native fields beside these (`gbifID`,
`aphia_id`, ...), so nothing a caller already reads goes away.

## `TooManyRecords`

The query matches more records than this call was allowed to fetch.

## `Result`

Records from one query, with the provenance needed to cite and repeat it.

**Fields**

- `records`: `list[dict]`
- `provenance`: `dict`

## `get_json`

```python
get_json(session, url, params=None, retries=6, sleep=time.sleep)
```

GET with retries on rate limiting (429) and server errors (5xx).

Repositories answer 429 when requests come too fast and 503 during backend
hiccups; both are retried with exponential backoff, honouring `Retry-After`
when given. Any other error status is raised at once.

## `fetch_file`

```python
fetch_file(session, url, target, chunk_bytes: int=1 << 20) -> None
```

Stream `url` to `target` (written under a temporary name, then renamed).

## `keep_in_region`

```python
keep_in_region(records: list[dict], region: Region) -> list[dict]
```

Records with coordinates that lie inside `region` (the exact test after a padded query).

## `missing_core_fields`

```python
missing_core_fields(record: dict) -> list[str]
```

Core fields absent from `record` (an empty list means it conforms).

## `to_cells`

```python
to_cells(records: list[dict], depth: int, *, footprints: bool=True) -> list[dict]
```

Add each record's cell and, optionally, the cells its uncertainty disc covers.
