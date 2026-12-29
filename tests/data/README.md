# Test data

## `try_request_15160_sample.tsv`

47 rows (4 trait, 43 ancillary) taken verbatim from **TRY request 15160**, as
bundled with the R package [`rtry`](https://cran.r-project.org/package=rtry)
(`data/data_TRY_15160.rda`). The columns and values are unchanged; only the four
observations below were selected, so that each case the reader must handle is
present and small enough to read.

| observation | why it is here |
|---|---|
| 208061 | a usable coordinate pair, so it places on a cell |
| 1125847 | `ErrorRisk` 3.09, above three standard deviations |
| 210128 | a `Latitude` row with **no `StdValue`** and `OrigValueStr` `0` |
| 94068 | **no `Latitude` row at all** |

The third is the one worth keeping. A latitude of zero with no standardised value
is a missing value written as a number, and treating `OrigValueStr` as a fallback
would place the measurement at 0N 0E instead of leaving it unplaced.

TRY data is **CC-BY-4.0**. The licence obliges attribution, and each trait record
carries its own `Reference` field naming the work to cite, which `traits.read`
keeps on the record rather than discarding.

> Kattge, J., Bönisch, G., Díaz, S., et al. (2020). TRY plant trait database -
> enhanced coverage and open access. *Global Change Biology*, 26(1), 119-188.
> https://doi.org/10.1111/gcb.14904

TRY is hosted by the Max Planck Institute for Biogeochemistry, Jena.
