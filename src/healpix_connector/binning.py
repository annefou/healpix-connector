"""Area-weighted binning of a fine lon/lat grid into HEALPix cells.

Each source pixel is assigned to the WGS84 HEALPix cell that contains its
centre, and per-cell statistics are computed with the pixel's area as weight.
This is accurate when source pixels are much smaller than the target cells:
the only error is at cell edges, where a pixel is counted wholly in one cell.
``MIN_CELL_TO_PIXEL_RATIO`` enforces that; below it, either raise
``oversample`` or use the exact overlap method, healpix-resample's
``OverlapConservativeResampler(..., ellipsoid="WGS84")``. That resampler was
sphere-only until healpix-resample 2026.12.0, which is why this module once
told you to hand-correct its latitude bounds; since PR #133 it transforms
geodetic to authalic latitudes itself, so its cells match healpix-geo's WGS84
cells natively. ``test_oversampled_binning_converges_to_exact_wgs84_overlap``
checks the two agree, and that refining ``oversample`` closes the gap.

Why this module bins rather than delegating. That resampler returns a mean per
cell and nothing else, so the spread below would be lost. healpix-resample's
``GroupByResampler`` does give ``std``, ``var`` and a sample count since
2026.12.0 (#63, PR #136), but it counts every sample equally instead of by its
area, one NaN makes the whole cell NaN, and its count includes NaNs, so it cannot
state coverage. Both also pull in torch, which the core path here deliberately
does not require. If you only need the mean and already have torch, prefer
``OverlapConservativeResampler``: it is exact.

One trap if you do. Its default ``normalization="destination"`` divides by the
whole cell area, so a cell a regional source only partly covers comes back
scaled down by its covered fraction rather than averaged over it. Pass
``normalization="covered"`` for a regional extract.

Unlike a conservative mean alone, binning also yields the spread of the source
field inside each cell: the part of the signal that one number per cell hides.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from healpix_connector.conventions import (
    _AUTHALIC_RADIUS_M as AUTHALIC_RADIUS_M,
    ELLIPSOID,
    cell_area_m2,
    cell_size_m,
    _was_depth,
)

# A cell must be at least this many source pixels wide for centre-binning.
MIN_CELL_TO_PIXEL_RATIO = 10.0

# The authalic radius, from conventions so there is one copy. Pixel areas here
# are relative weights, but the cell area below is a true area, and the two must
# rest on the same figure.
_R = AUTHALIC_RADIUS_M


@_was_depth
@dataclass(frozen=True)
class CellStats:
    """Per-cell statistics, all arrays aligned on ``cell_ids`` (sorted)."""

    level: int
    cell_ids: np.ndarray  # uint64
    mean: np.ndarray
    std: np.ndarray  # area-weighted population standard deviation
    minimum: np.ndarray
    maximum: np.ndarray
    pixel_count: np.ndarray  # valid source samples in the cell (see ``oversample``)
    coverage: np.ndarray  # valid source area / cell area (1.0 = fully covered)
    oversample: int = 1  # samples per pixel axis; pixel_count / oversample**2 = pixels


def pixel_size_m(res_deg: float, lat: float = 0.0) -> float:
    """Equivalent square width (sqrt of area) of a ``res_deg`` pixel at ``lat``, in metres."""
    return np.radians(res_deg) * _R * np.cos(np.radians(lat)) ** 0.5


@_was_depth
def check_binning_valid(level: int, res_deg: float, lat: float = 0.0, oversample: int = 1) -> None:
    """Raise if ``level`` cells are too small for the source's sample spacing.

    ``oversample`` divides the spacing: an s-fold lattice inside each pixel puts
    s**2 samples in it, so cells s times smaller are resolved just as well.
    """
    if oversample < 1:
        raise ValueError(f"oversample must be >= 1, got {oversample}")
    ratio = cell_size_m(level) / pixel_size_m(res_deg / oversample, lat)
    if ratio < MIN_CELL_TO_PIXEL_RATIO:
        needed = math.ceil(MIN_CELL_TO_PIXEL_RATIO / (ratio / oversample))
        raise ValueError(
            f"level {level} cells are only {ratio:.1f} source samples wide "
            f"(< {MIN_CELL_TO_PIXEL_RATIO:.0f}); centre-binning would be inaccurate. "
            f"Pass oversample={needed} to sample each pixel on a lattice, or use an "
            "exact overlap-conservative remap."
        )


@_was_depth
def needed_oversample(level: int, res_deg: float, lat: float = 0.0) -> int:
    """The smallest ``oversample`` that :func:`check_binning_valid` will accept.

    Ask for it rather than guessing: the guard refuses a level whose cells are
    under ten source samples wide, and a caller that hard-codes a factor will
    either waste work or trip the guard when the resolution or the latitude
    changes.
    """
    ratio = cell_size_m(level) / pixel_size_m(res_deg, lat)
    return max(1, math.ceil(MIN_CELL_TO_PIXEL_RATIO / ratio))


def _samples(values, lon, lat, res_deg, oversample, keep):
    """Expand a pixel grid into samples carrying a value and a share of the area.

    ``oversample`` s > 1 represents each pixel by an s x s lattice of points
    instead of by its centre alone; s == 1 is exactly the pixel centre, the
    offsets being symmetric about it. The source is piecewise constant, so as s
    grows this converges on the exact overlap of pixel rectangles with cells.

    Shared by the continuous and the categorical reductions so that the two see
    the same samples with the same weights.
    """
    LON, LAT = np.meshgrid(np.asarray(lon, dtype=np.float64),
                           np.asarray(lat, dtype=np.float64))
    v, lo, la = values[keep], LON[keep], LAT[keep]

    s = int(oversample)
    if s > 1:
        d = (np.arange(s) + 0.5) / s - 0.5
        dlon, dlat = (a.ravel() * res_deg for a in np.meshgrid(d, d))
        v = np.repeat(v, dlon.size)
        lo = (lo[:, None] + dlon[None, :]).ravel()
        la = (la[:, None] + dlat[None, :]).ravel()

    # Area of the patch each sample stands for: (res/s)^2 * cos(lat).
    area = (np.radians(res_deg / s) * _R) ** 2 * np.cos(np.radians(la))
    return v, lo, la, area


@_was_depth
def bin_to_cells(
    values: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    level: int,
    res_deg: float,
    oversample: int = 1,
) -> CellStats:
    """Bin a regular lon/lat grid into HEALPix cells at ``level``.

    ``values`` has shape (len(lat), len(lon)); ``lon``/``lat`` are pixel-centre
    coordinates in degrees; ``res_deg`` is the pixel size. NaN pixels are
    ignored and reduce ``coverage``.

    ``oversample`` s > 1 represents each pixel by an s x s lattice of points
    carrying the pixel's value and a share of its area, instead of by its centre
    alone. The source raster is piecewise constant, so as s grows this converges
    on the exact overlap of pixel rectangles with cells; it is what lets cells
    near or below the pixel size be filled at all, at a cost of s**2 in time and
    memory. It is an approximation of an overlap-conservative remap, not a
    substitute for one: healpix-resample's
    ``OverlapConservativeResampler(..., ellipsoid="WGS84")`` is the real thing.
    """
    from healpix_geo import nested

    values = np.asarray(values, dtype=np.float64)
    if values.shape != (lat.size, lon.size):
        raise ValueError(f"values shape {values.shape} != (lat, lon) {(lat.size, lon.size)}")
    check_binning_valid(level, res_deg, float(np.mean(lat)), oversample)

    v, lo, la, area = _samples(values, lon, lat, res_deg, oversample, np.isfinite(values))

    cells = nested.lonlat_to_healpix(lo, la, np.uint8(level), ellipsoid=ELLIPSOID)
    ids, inv = np.unique(cells, return_inverse=True)

    wsum = np.bincount(inv, weights=area)
    mean = np.bincount(inv, weights=area * v) / wsum
    var = np.bincount(inv, weights=area * (v - mean[inv]) ** 2) / wsum
    count = np.bincount(inv).astype(np.int64)
    vmin = np.full(ids.size, np.inf)
    vmax = np.full(ids.size, -np.inf)
    np.minimum.at(vmin, inv, v)
    np.maximum.at(vmax, inv, v)
    cell_area = cell_area_m2(level)

    return CellStats(
        level=level,
        cell_ids=ids.astype(np.uint64),
        mean=mean,
        std=np.sqrt(np.maximum(var, 0.0)),
        minimum=vmin,
        maximum=vmax,
        pixel_count=count,
        coverage=wsum / cell_area,
        oversample=int(oversample),
    )


@_was_depth
def coarsen(stats: CellStats, level: int) -> CellStats:
    """Aggregate ``stats`` to a coarser ``level`` by NESTED parentage.

    ``parent = cell >> 2 * (stats.level - level)``, which needs no coordinates, no
    reprojection and no spatial join: the cell id *is* the position, and the
    parentage is a bit shift.

    The result is exact, not an approximation. Each cell's weight is the source
    area that fell in it, recovered as ``coverage * cell_area`` - constant per
    level - and a weighted mean is associative, so regrouping the same samples
    under their parents gives the same answer as binning them to ``level``
    directly, to floating point. The variance is pooled the same way, which is
    why ``std`` survives the aggregation rather than having to be recomputed:

        var_p = sum_i w_i (var_i + (mean_i - mean_p)^2) / sum_i w_i

    This holds because HEALPix cells of one level partition their parent exactly
    and all have equal area. It does not hold for a lon/lat grid without carrying
    a cos(lat) weight, and there is no parentage at all across UTM zones.
    """
    if level > stats.level:
        raise ValueError(f"coarsen only goes to a coarser level: {level} > {stats.level}")
    if level == stats.level:
        return stats
    shift = np.uint64(2 * (stats.level - level))
    parents = stats.cell_ids >> shift
    ids, inv = np.unique(parents, return_inverse=True)

    # the weight is the source area in the cell; cell_area is a common factor per
    # level, so coverage alone is a correct relative weight
    w = np.asarray(stats.coverage, dtype=float)
    wsum = np.bincount(inv, weights=w, minlength=ids.size)
    mean = np.bincount(inv, weights=w * stats.mean, minlength=ids.size) / wsum
    spread = (stats.mean - mean[inv]) ** 2 + np.asarray(stats.std, dtype=float) ** 2
    var = np.bincount(inv, weights=w * spread, minlength=ids.size) / wsum

    minimum = np.full(ids.size, np.inf)
    maximum = np.full(ids.size, -np.inf)
    np.minimum.at(minimum, inv, stats.minimum)
    np.maximum.at(maximum, inv, stats.maximum)

    return CellStats(
        level=int(level),
        cell_ids=ids.astype(np.uint64),
        mean=mean,
        std=np.sqrt(var),
        minimum=minimum,
        maximum=maximum,
        pixel_count=np.bincount(inv, weights=stats.pixel_count, minlength=ids.size),
        # the children's area summed, over the larger parent cell
        coverage=wsum / 4.0 ** (stats.level - level),
        oversample=stats.oversample,
    )


@_was_depth
@dataclass(frozen=True)
class CategoryStats:
    """Per-cell composition of a categorical field, as area fractions.

    A class code is a label, so it is never averaged, interpolated or compared
    for size. What a cell gets is the *share of its area* each class covers,
    which is the only reduction of a categorical field that keeps the
    information and survives aggregation.

    Sparse by construction: a cell carries only the classes present in it, as
    ``(cell_index, class_index, fraction)`` triples aligned with one another,
    indexing ``cell_ids`` and ``classes``. A dense table would be
    ``len(cell_ids) x len(classes)``, which for a European habitat map is
    hundreds of classes over millions of cells.

    ``fraction`` is a share of the cell's *valid* source area and sums to 1 per
    cell; multiply by ``coverage`` for a share of the whole cell.
    """

    level: int
    cell_ids: np.ndarray  # uint64, sorted
    classes: np.ndarray  # the distinct class codes, sorted
    cell_index: np.ndarray  # int64, into cell_ids
    class_index: np.ndarray  # int64, into classes
    fraction: np.ndarray  # share of the cell's valid area; sums to 1 per cell
    coverage: np.ndarray  # valid source area / cell area, per cell
    oversample: int = 1

    @property
    def n_cells(self) -> int:
        """Number of cells that received a value."""
        return int(self.cell_ids.size)

    @property
    def richness(self) -> np.ndarray:
        """How many distinct classes each cell holds."""
        return np.bincount(self.cell_index, minlength=self.n_cells).astype(np.int64)

    def dominant(self) -> tuple[np.ndarray, np.ndarray]:
        """The largest class in each cell, and its fraction.

        Ties go to the larger class code, so the answer is deterministic rather
        than dependent on input order.
        """
        order = np.lexsort((self.class_index, self.fraction, self.cell_index))
        ci = self.cell_index[order]
        last = np.searchsorted(ci, np.arange(self.n_cells), side="right") - 1
        pick = order[last]
        return self.classes[self.class_index[pick]], self.fraction[pick]

    def fraction_of(self, code) -> np.ndarray:
        """Dense per-cell share of one class, 0 where the class is absent."""
        k = int(np.searchsorted(self.classes, code))
        out = np.zeros(self.n_cells)
        if k < self.classes.size and self.classes[k] == code:
            hit = self.class_index == k
            out[self.cell_index[hit]] = self.fraction[hit]
        return out


@_was_depth
def bin_categories_to_cells(
    codes: np.ndarray,
    lon: np.ndarray,
    lat: np.ndarray,
    level: int,
    res_deg: float,
    *,
    oversample: int = 1,
    nodata=None,
) -> CategoryStats:
    """Bin a categorical lon/lat raster into per-cell class fractions.

    ``codes`` has shape (len(lat), len(lon)) and holds class labels - habitat
    types, land cover, a legend's integer keys. They are grouped, never
    averaged: taking the mean of two class codes, or interpolating between them,
    would invent a class that is not in the legend.

    Fractional cover rather than a majority vote, for three reasons: a vote
    discards everything but the winner, a vote cannot be rolled up the hierarchy
    (the majority of four majorities is not the majority of the whole), and a
    fraction is what habitat-suitability and reporting work actually asks for.
    The dominant class is still available, from the fractions, through
    :meth:`CategoryStats.dominant`.

    ``nodata`` is excluded, as are NaN entries of a floating-point array; both
    reduce ``coverage`` rather than becoming a class of their own.
    """
    from healpix_geo import nested

    codes = np.asarray(codes)
    if codes.shape != (lat.size, lon.size):
        raise ValueError(f"codes shape {codes.shape} != (lat, lon) {(lat.size, lon.size)}")
    check_binning_valid(level, res_deg, float(np.mean(lat)), oversample)

    keep = np.ones(codes.shape, dtype=bool)
    if codes.dtype.kind == "f":
        keep &= np.isfinite(codes)
    if nodata is not None:
        keep &= codes != nodata
    if not keep.any():
        raise ValueError("every pixel is nodata; nothing to bin")

    v, lo, la, area = _samples(codes, lon, lat, res_deg, oversample, keep)

    cells = nested.lonlat_to_healpix(lo, la, np.uint8(level), ellipsoid=ELLIPSOID)
    ids, cell_inv = np.unique(cells, return_inverse=True)
    classes, class_inv = np.unique(v, return_inverse=True)

    # one group per (cell, class) pair
    key = cell_inv.astype(np.int64) * classes.size + class_inv.astype(np.int64)
    pairs, pair_inv = np.unique(key, return_inverse=True)
    pair_area = np.bincount(pair_inv, weights=area, minlength=pairs.size)
    cell_of_pair = (pairs // classes.size).astype(np.int64)
    class_of_pair = (pairs % classes.size).astype(np.int64)

    cell_area_sum = np.bincount(cell_inv, weights=area, minlength=ids.size)
    cell_area = cell_area_m2(level)

    return CategoryStats(
        level=int(level),
        cell_ids=ids.astype(np.uint64),
        classes=classes,
        cell_index=cell_of_pair,
        class_index=class_of_pair,
        fraction=pair_area / cell_area_sum[cell_of_pair],
        coverage=cell_area_sum / cell_area,
        oversample=int(oversample),
    )


@_was_depth
def coarsen_categories(stats: CategoryStats, level: int) -> CategoryStats:
    """Aggregate class fractions to a coarser ``level``, exactly.

    Same parentage and same weights as :func:`coarsen`: a parent's share of a
    class is its children's shares averaged by the source area each child
    carried. Because that is a weighted mean, it is associative, so this equals
    binning the source to ``level`` directly.

    Note what this does *not* do: it does not take a majority of the children's
    dominant classes. That would be a different, wrong answer - a class can be
    the largest in no child and still the largest in the parent. The dominant
    class of the result is recomputed from the rolled-up fractions.
    """
    if level > stats.level:
        raise ValueError(f"coarsen only goes to a coarser level: {level} > {stats.level}")
    if level == stats.level:
        return stats

    shift = np.uint64(2 * (stats.level - level))
    ids, cell_inv = np.unique(stats.cell_ids >> shift, return_inverse=True)

    w = np.asarray(stats.coverage, dtype=float)
    parent_of_child = cell_inv.astype(np.int64)
    n_classes = int(stats.classes.size)

    key = parent_of_child[stats.cell_index] * n_classes + stats.class_index
    pairs, pair_inv = np.unique(key, return_inverse=True)
    num = np.bincount(pair_inv, weights=stats.fraction * w[stats.cell_index],
                      minlength=pairs.size)
    den = np.bincount(parent_of_child, weights=w, minlength=ids.size)
    cell_of_pair = (pairs // n_classes).astype(np.int64)

    return CategoryStats(
        level=int(level),
        cell_ids=ids.astype(np.uint64),
        classes=stats.classes,
        cell_index=cell_of_pair,
        class_index=(pairs % n_classes).astype(np.int64),
        fraction=num / den[cell_of_pair],
        coverage=den / 4.0 ** (stats.level - level),
        oversample=stats.oversample,
    )
