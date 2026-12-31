"""How many species are recorded in each cell, and how many would be for equal effort.

The number of species in a cell grows with the number of records in it, so a map of
it is mostly a map of where people looked. :func:`richness` gives it, and beside it
the number expected if every cell had the same, small number of records: Hurlbert's
(1971, doi:10.2307/1934145) expected number of species in a sample, called ES(50)
for a sample of 50, which OBIS uses for its own maps.

ES treats the records of a cell as a random draw of independent sightings. They are
not: a survey logs one school many times, and an instrument the same animal for hours.
It takes away the effect of *how many* records there are, not of how they were made.

A species count also depends on the size of the area. HEALPix cells of one level all
have the same, so cells in the south and the north can be compared directly. Counts of
different levels cannot, and the count of a large cell is not the sum of its parts.
"""

from __future__ import annotations

import re

import numpy as np

from healpix_connector.conventions import _was_depth
from healpix_connector.cube import Cube

# "Genus species ...", also with a subgenus, "Genus (Subgenus) species". What follows,
# a subspecies or an author, is not needed.
_BINOMIAL = re.compile(r"([A-Z][a-z-]+)(?: \([A-Z][a-z-]+\))? ([a-z][a-z-]{2,})(?![\w.])")
_NOT_AN_EPITHET = {"indet", "cf", "aff", "spp", "von", "van", "der", "del", "and", "var", "subsp"}


def species_name(taxon_name: str | None) -> str | None:
    """``Genus species`` from a taxon name, or None if it is not identified that far.

    A subspecies gives its species. A name such as ``Delphinidae``, ``Mesoplodon sp.``
    or ``Tursiops cf. truncatus`` gives None.
    """
    m = _BINOMIAL.match(taxon_name or "")
    return f"{m[1]} {m[2]}" if m and m[2] not in _NOT_AN_EPITHET else None


def expected_species(counts, sample: int = 50) -> np.ndarray:
    """Species expected in ``sample`` records drawn at random from each row of ``counts``.

    ``counts`` has one row per place and one column per species. A row with fewer
    records than ``sample`` gives NaN: it cannot say what a larger sample would hold.
    """
    counts = np.atleast_2d(np.asarray(counts))
    if sample < 1:
        raise ValueError(f"sample must be at least 1, got {sample}")
    if counts.size and (np.any(counts < 0) or np.any(counts != np.floor(counts))):
        raise ValueError("counts must be whole numbers, not negative")
    counts = counts.astype(np.int64)
    total = counts.sum(axis=1)
    log_factorial = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, total.max(initial=0) + 1)))])

    def log_choose(n):  # of ``sample`` out of n, where n >= sample
        n = np.maximum(n, sample)
        return log_factorial[n] - log_factorial[n - sample] - log_factorial[sample]

    out = np.full(len(counts), np.nan)
    enough = total >= sample
    if enough.any():
        others = total[enough, None] - counts[enough]  # records of every other species
        missed = np.where(others >= sample, np.exp(log_choose(others) - log_choose(total[enough])[:, None]), 0.0)
        out[enough] = (1.0 - missed).sum(axis=1)
    return out


@_was_depth
def richness(cube: Cube, level: int, *, sample: int = 50):
    """Species per HEALPix cell at ``level``, over all the years of ``cube``, as a DataFrame.

    One row per cell with a record identified to species:

    - ``cell``: the cell, NESTED.
    - ``records``: records identified to species. The others are not used.
    - ``species``: number of species among them.
    - ``expected``: species expected in ``sample`` of these records, or NaN when there
      are fewer (:func:`expected_species`).

    Leave out types of record with :meth:`~healpix_connector.cube.Cube.select` first:
    an instrument that records one species all day hides the others.
    """
    names = {k: s for k, v in cube.taxa.items() if (s := species_name(v))}
    t = cube.at_level(level, uncertainty=False)
    t = t[t["taxon_id"].isin(names)]
    if t.empty:
        return t[["cell"]].reset_index(drop=True).assign(records=0, species=0, expected=np.nan)
    table = (t.assign(species=t["taxon_id"].map(names))
             .pivot_table(index="cell", columns="species", values="n", aggfunc="sum", fill_value=0))
    counts = table.to_numpy(dtype=np.int64)
    out = table.index.to_frame(index=False)
    out["records"] = counts.sum(axis=1)
    out["species"] = (counts > 0).sum(axis=1)
    out["expected"] = expected_species(counts, sample)
    return out
