"""Conservative bilinear resampling onto a fixed set of WGS84 cells.

healpix-resample's ``BilinearResampler`` in ``conservative=True`` mode spreads each
source sample over its four nearest target cells with weights that sum to one per
sample, so a field's integral is preserved exactly. For an *intensive* field
(temperature, a rate, a reflectance) the conservative result is a sum of
``value x area``; the cell mean is that sum divided by the same operator applied to
the valid samples' areas. Missing samples (NaN: land, cloud, a gap) are excluded
from both, so the mean is over the valid samples only, and the valid share is
reported per cell.

Why this one: when source and target cells are about the same size (Climate DT at
level 7 or 10 onto WGS84 cells of the same level, a 0.05 deg grid onto level 10),
binning by sample centre (``ConservativeResampler``, ``GroupByResampler``) leaves
some cells with two samples and others with none, and ``nearest`` copies one
sample. PSF is a deconvolution and rings below zero on non-negative fields. Tested
against an exact polygon overlap (2026-10-23, Anatolia, level 10): mean absolute
difference 0.07 degC for Climate DT 2 m temperature (sphere -> WGS84), 0.09 degC and
0.05 mm for WorldClim bio9 and bio14, regional means preserved, every cell filled;
taking the Climate DT value of the cell with the same id instead (no correction)
gives 0.80 degC on average and 6.7 degC at the 99th percentile.
"""

from __future__ import annotations

import numpy as np

from healpix_connector.conventions import ELLIPSOID, _was_depth


def take_by_cell(values, have, want) -> np.ndarray:
    """``values`` (..., len(have)) placed onto the cells ``want``, NaN where absent.

    A join **by cell id**, not by position. A resampler is free to return a set of
    cells that is not the ``out_cell_ids`` it was given: ordered differently, or
    short of the cells its kernel could not compute. A bare ``searchsorted`` would
    then hand back the neighbouring cell's value, which is wrong and silent,
    whereas a cell that is genuinely absent must read NaN.
    """
    have = np.asarray(have, dtype=np.uint64)
    want = np.asarray(want, dtype=np.uint64)
    values = np.asarray(values, dtype=float)
    out = np.full(values.shape[:-1] + want.shape, np.nan)
    if have.size == 0 or want.size == 0:
        return out
    order = np.argsort(have, kind="stable")
    sorted_have = have[order]
    pos = np.clip(np.searchsorted(sorted_have, want), 0, sorted_have.size - 1)
    hit = sorted_have[pos] == want
    out[..., hit] = values[..., order[pos[hit]]]
    return out


@_was_depth
class BilinearConservative:
    """Operator from fixed source samples (geodetic lon/lat) onto fixed WGS84 cells.

    ``area`` is each sample's footprint (1 for equal-area cells such as a HEALPix
    source; ``cos(lat)`` for a regular lon/lat grid). Build once, apply to many
    fields: ``mean, valid_share = op(values)``; ``values`` may be ``(N,)`` or
    ``(B, N)``.
    """

    def __init__(self, lon, lat, cell_ids, level: int, *, area=None):
        from healpix_resample import BilinearResampler

        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)
        self.cell_ids = np.asarray(cell_ids, dtype=np.uint64)
        if np.any(np.diff(self.cell_ids.astype(np.int64)) <= 0):
            raise ValueError("cell_ids must be sorted and unique")
        self.level = int(level)
        self.area = np.ones(lon.size) if area is None else np.asarray(area, dtype=float)
        self._op = BilinearResampler(lon_deg=lon, lat_deg=lat, level=self.level, nest=True,
                                     ellipsoid=ELLIPSOID, verbose=False, area=self.area)
        self._full = self._place(self._op.resample(np.ones(lon.size), conservative=True))

    def _place(self, res) -> np.ndarray:
        return take_by_cell(res.cell_data, res.cell_ids, self.cell_ids)

    def __call__(self, values) -> tuple[np.ndarray, np.ndarray]:
        v = np.asarray(values, dtype=float)
        ok = np.isfinite(v)
        num = self._place(self._op.resample(np.where(ok, v, 0.0), conservative=True))
        den = self._place(self._op.resample(ok.astype(float), conservative=True))
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den, den / self._full
