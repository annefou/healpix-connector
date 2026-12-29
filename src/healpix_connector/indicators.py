"""Area-based indicators: the share of one area that lies in another.

The Kunming-Montreal Global Biodiversity Framework, the EU Nature Restoration
Regulation and OSPAR/MSFD assessment all report the same arithmetic: **a ratio of
two areas**. What share of an ecosystem is protected, what share of a country is
under restoration measures, what share of a habitat is in good condition.

That ratio is what an unequal-area grid gets wrong, and the error is not small.
Measured in this package: ICES statistical rectangles vary from 0.19 to 1.68 times
the area of the median one, and counting fishing effort per rectangle rather than
per equal-area cell understates the Barents Sea by 85 per cent. On equal-area
cells a ratio of cell counts *is* a ratio of areas, with no weighting step to get
wrong.

**What the bounds bound.** A share has two separate uncertainties and they are not
interchangeable:

- The *subset* boundary. A cell on the edge of a protected area is partly in and
  partly out. ``share_bounds`` holds the region fixed and varies the subset
  between the cells certainly inside it and every cell it touches.
- The *region* boundary, which moves the denominator. That is reported
  separately as ``region_area_bounds_km2`` rather than folded in, because
  dividing the smallest possible numerator by the largest possible denominator
  gives an interval so wide it says nothing useful, and policy reporting needs a
  figure somebody can defend rather than one nobody can contradict.

Both narrow as depth rises, because a boundary's ambiguity is the cells it
crosses and those get smaller.

**This module says nothing about sampling bias.** Equal-area cells make *area*
statistics unbiased. They do nothing about where people looked, so an indicator
built on occurrence records inherits that bias undiminished.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conventions import cell_area_m2

#: Which of a site's three cell sets stands for "the region" in a ratio.
#: ``centre`` is the measured-best area estimator (see ``sites.Site.area_km2``).
BASES = ("interior", "centre", "covering")


@dataclass(frozen=True)
class AreaShare:
    """The share of ``region`` that lies in ``subset``, with bounds.

    Counts are cells, so every area is an exact multiple of the cell area at
    ``depth``. ``share`` is the best estimate; ``share_bounds`` is the interval
    the subset's own boundary allows.
    """

    region: str
    subset: str
    depth: int
    basis: str
    n_region: int
    n_in: int
    n_in_lower: int
    n_in_upper: int
    n_region_interior: int
    n_region_covering: int

    @property
    def cell_area_km2(self) -> float:
        """Area of one cell at ``depth``, in km2."""
        return cell_area_m2(self.depth) / 1e6

    @property
    def region_area_km2(self) -> float:
        """Area of the region on the chosen basis: the denominator of the share."""
        return self.n_region * self.cell_area_km2

    @property
    def region_area_bounds_km2(self) -> tuple[float, float]:
        """The denominator's own uncertainty, reported rather than folded in."""
        a = self.cell_area_km2
        return self.n_region_interior * a, self.n_region_covering * a

    @property
    def area_km2(self) -> float:
        """Best estimate of the area of the region that lies in the subset."""
        return self.n_in * self.cell_area_km2

    @property
    def area_bounds_km2(self) -> tuple[float, float]:
        """That area for the subset's certain cells, and for every cell it touches."""
        a = self.cell_area_km2
        return self.n_in_lower * a, self.n_in_upper * a

    @property
    def share(self) -> float:
        """Best estimate of the share, from 0 to 1; NaN for an empty region."""
        return self.n_in / self.n_region if self.n_region else float("nan")

    @property
    def share_bounds(self) -> tuple[float, float]:
        """Varying the subset's boundary, with the region held fixed.

        Clamped to [0, 1]: the upper count cannot exceed the region, since the
        numerator is an intersection *with* it, but clamping is kept so the
        property cannot return something outside the unit interval whatever the
        inputs.
        """
        if not self.n_region:
            return float("nan"), float("nan")
        lo = self.n_in_lower / self.n_region
        hi = self.n_in_upper / self.n_region
        return max(0.0, min(1.0, lo)), max(0.0, min(1.0, hi))

    @property
    def percent(self) -> float:
        """``share`` as a percentage."""
        return 100.0 * self.share

    @property
    def percent_bounds(self) -> tuple[float, float]:
        """``share_bounds`` as percentages."""
        lo, hi = self.share_bounds
        return 100.0 * lo, 100.0 * hi

    def as_dict(self) -> dict:
        """A flat record, for writing a result file or a report row."""
        lo, hi = self.percent_bounds
        alo, ahi = self.area_bounds_km2
        rlo, rhi = self.region_area_bounds_km2
        return {
            "region": self.region,
            "subset": self.subset,
            "depth": self.depth,
            "basis": self.basis,
            "cell_area_km2": self.cell_area_km2,
            "region_area_km2": self.region_area_km2,
            "region_area_lower_km2": rlo,
            "region_area_upper_km2": rhi,
            "area_km2": self.area_km2,
            "area_lower_km2": alo,
            "area_upper_km2": ahi,
            "percent": self.percent,
            "percent_lower": lo,
            "percent_upper": hi,
            "n_region": self.n_region,
            "n_in": self.n_in,
        }


def _triple(x, basis: str):
    """(certain, best, possible) cell sets, and the depth, from a Site or array.

    A bare array carries no boundary information, so all three are the same set
    and the bounds collapse onto the estimate. That is honest rather than
    convenient: the interval is only wider than a point when something in the
    input actually knows where the boundary is ambiguous.
    """
    if hasattr(x, "cell_ids") and hasattr(x, "interior") and hasattr(x, "centre"):
        best = {"interior": x.interior, "centre": x.centre, "covering": x.cell_ids}[basis]
        return np.asarray(x.interior), np.asarray(best), np.asarray(x.cell_ids), int(x.depth)
    if isinstance(x, (list, tuple)) and x and hasattr(x[0], "cell_ids"):
        depths = {int(s.depth) for s in x}
        if len(depths) != 1:
            raise ValueError(f"sites are at different depths: {sorted(depths)}")
        cat = lambda attr: np.unique(np.concatenate([np.asarray(getattr(s, attr)) for s in x]))
        best = {"interior": cat("interior"), "centre": cat("centre"),
                "covering": cat("cell_ids")}[basis]
        return cat("interior"), best, cat("cell_ids"), depths.pop()
    a = np.unique(np.asarray(x, dtype=np.uint64))
    return a, a, a, -1


def area_share(region, subset, *, depth: int | None = None, basis: str = "centre",
               region_name: str = "region", subset_name: str = "subset") -> AreaShare:
    """What share of ``region`` lies in ``subset``.

    Each argument is a ``sites.Site``, a list of them, or a plain array of cell
    ids. ``depth`` is required only when both are plain arrays, which carry none.
    """
    if basis not in BASES:
        raise ValueError(f"basis must be one of {BASES}, got {basis!r}")

    r_lo, r_best, r_hi, r_depth = _triple(region, basis)
    s_lo, _s_best, s_hi, s_depth = _triple(subset, basis)

    depths = {d for d in (r_depth, s_depth, depth) if d is not None and d >= 0}
    if not depths:
        raise ValueError(
            "depth is unknown: pass depth= when both region and subset are plain "
            "cell arrays, since an array of ids does not say which depth it is at"
        )
    if len(depths) > 1:
        raise ValueError(
            f"region, subset and depth disagree: {sorted(depths)}. Cell ids at "
            f"different depths are different index spaces and must not be mixed"
        )
    d = depths.pop()

    return AreaShare(
        region=region_name,
        subset=subset_name,
        depth=d,
        basis=basis,
        n_region=int(r_best.size),
        # Best estimate: the region's chosen basis against the subset's.
        n_in=int(np.intersect1d(r_best, _s_best, assume_unique=True).size),
        # Certainly in both, and possibly in both, with the region held fixed.
        n_in_lower=int(np.intersect1d(r_best, s_lo, assume_unique=True).size),
        n_in_upper=int(np.intersect1d(r_best, s_hi, assume_unique=True).size),
        n_region_interior=int(r_lo.size),
        n_region_covering=int(r_hi.size),
    )


def to_depth(cell_ids, from_depth: int, to_depth_: int) -> np.ndarray:
    """The same area at a coarser depth, by bit shift.

    ``parent = cell >> 2 * (from_depth - to_depth)`` in NESTED order, which needs
    no coordinates and no lookup. Coarsening a *set* is not lossless: a parent
    appears if any one of its children does, so the coarse set covers at least
    the fine one. Refining is refused, because the children a coarse cell would
    gain were never in the set.
    """
    if to_depth_ > from_depth:
        raise ValueError(
            f"cannot refine a cell set from depth {from_depth} to {to_depth_}: "
            f"a coarse cell does not say which of its children are in the set"
        )
    a = np.asarray(cell_ids, dtype=np.uint64)
    if to_depth_ == from_depth:
        return np.unique(a)
    return np.unique(a >> np.uint64(2 * (from_depth - to_depth_)))


@dataclass(frozen=True)
class Change:
    """What changed between two states of the same area, in cells and km2."""

    depth: int
    before_name: str
    after_name: str
    gained: np.ndarray
    lost: np.ndarray
    retained: np.ndarray

    @property
    def cell_area_km2(self) -> float:
        """Area of one cell at ``depth``, in km2."""
        return cell_area_m2(self.depth) / 1e6

    @property
    def net_cells(self) -> int:
        """Cells gained minus cells lost."""
        return int(self.gained.size) - int(self.lost.size)

    @property
    def net_km2(self) -> float:
        """Area gained minus area lost, in km2, at this depth."""
        return self.net_cells * self.cell_area_km2

    def as_dict(self) -> dict:
        """A flat record of counts and areas, for a result file or a report row."""
        a = self.cell_area_km2
        return {
            "depth": self.depth,
            "before": self.before_name,
            "after": self.after_name,
            "gained_cells": int(self.gained.size),
            "lost_cells": int(self.lost.size),
            "retained_cells": int(self.retained.size),
            "gained_km2": self.gained.size * a,
            "lost_km2": self.lost.size * a,
            "retained_km2": self.retained.size * a,
            "net_km2": self.net_km2,
        }

    def at_depth(self, depth: int) -> "Change":
        """The same change reported at a coarser depth.

        Each of the three sets is coarsened independently, so a parent can appear
        in more than one of them: a cell gained and a neighbouring cell lost roll
        up into the same parent, which is then both gained and lost. That is the
        truthful answer -- something changed in both directions inside that
        parent -- and it is why ``net_km2`` at a coarse depth is not the net at a
        fine one. Report the depth alongside the number.
        """
        return Change(
            depth=depth,
            before_name=self.before_name,
            after_name=self.after_name,
            gained=to_depth(self.gained, self.depth, depth),
            lost=to_depth(self.lost, self.depth, depth),
            retained=to_depth(self.retained, self.depth, depth),
        )


def change(before, after, *, depth: int | None = None, basis: str = "centre",
           before_name: str = "before", after_name: str = "after") -> Change:
    """Cells gained, lost and retained between two states of the same area.

    Both arguments are a ``Site``, a list of them, or a plain array, as for
    :func:`area_share`. The comparison is on the chosen ``basis`` only: a cell is
    in a state or it is not, so nothing is partly gained.
    """
    _, b, _, b_depth = _triple(before, basis)
    _, a, _, a_depth = _triple(after, basis)
    depths = {d for d in (b_depth, a_depth, depth) if d is not None and d >= 0}
    if not depths:
        raise ValueError("depth is unknown: pass depth= when both states are plain arrays")
    if len(depths) > 1:
        raise ValueError(f"the two states are at different depths: {sorted(depths)}")
    d = depths.pop()
    return Change(
        depth=d,
        before_name=before_name,
        after_name=after_name,
        gained=np.setdiff1d(a, b, assume_unique=True),
        lost=np.setdiff1d(b, a, assume_unique=True),
        retained=np.intersect1d(a, b, assume_unique=True),
    )
