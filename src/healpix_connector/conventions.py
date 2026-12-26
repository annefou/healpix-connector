"""GRID4EARTH conventions, stated once so no module can drift from them.

- NESTED ordering only: the multi-resolution join relies on ``parent = cell >> 2``.
- WGS84 always, passed explicitly: healpix-geo defaults to ``"sphere"``.
- Resolution is called *depth* here. healpix-resample calls it ``level`` and the
  zarr-conventions/dggs metadata calls it ``refinement_level``; all three are
  the same number (nside = 2**depth).
"""

from __future__ import annotations

import math

ELLIPSOID = "WGS84"
INDEXING_SCHEME = "nested"
MAX_DEPTH = 29

# Mean Earth radius (m), as healpix-resample's ``cell_size_m`` uses.
_EARTH_RADIUS_M = 6_371_000.0

# WGS84's defining parameters. Stated here so that the ellipsoid is described
# once: dggs_zarr builds its metadata block from these, and the area functions
# below derive their radius from them rather than carrying a second copy.
SEMI_MAJOR_AXIS_M = 6_378_137.0
INVERSE_FLATTENING = 298.257223563

_F = 1.0 / INVERSE_FLATTENING
_E2 = 2.0 * _F - _F * _F
_E = math.sqrt(_E2)


def _authalic_q(sin_lat: float) -> float:
    """Snyder's q: the area integrand of the ellipsoid, 0 at the equator."""
    s = sin_lat
    return (1.0 - _E2) * (
        s / (1.0 - _E2 * s * s)
        - (1.0 / (2.0 * _E)) * math.log((1.0 - _E * s) / (1.0 + _E * s))
    )


_Q_POLE = _authalic_q(1.0)

# Authalic radius of WGS84 (m): the radius of the sphere with the ellipsoid's own
# surface area, so it is the one that makes a cell area a true area. Derived from
# the parameters above rather than written out, so it cannot drift from them; it
# comes to the published 6371007.181 m. It differs from the mean radius by
# 2.3e-6 relative, which is why ``cell_size_m`` keeps the mean radius for parity
# with healpix-resample while the area functions use this one.
_AUTHALIC_RADIUS_M = SEMI_MAJOR_AXIS_M * math.sqrt(_Q_POLE / 2.0)


def authalic_sin(lat_deg: float) -> float:
    """``sin`` of the authalic latitude: the area coordinate of the ellipsoid.

    Area on the ellipsoid is proportional to ``dlon * d(authalic_sin(lat))``, the
    same way it is proportional to ``dlon * d(sin(lat))`` on a sphere. This is
    what makes :func:`box_area_m2` exact rather than approximate.
    """
    if not -90.0 <= lat_deg <= 90.0:
        raise ValueError(f"latitude must be in [-90, 90], got {lat_deg}")
    return _authalic_q(math.sin(math.radians(lat_deg))) / _Q_POLE


def box_area_m2(west: float, south: float, east: float, north: float) -> float:
    """True area of a lon/lat box on WGS84, in square metres.

    Exact, not a mid-latitude approximation: the authalic latitude turns the
    integral into a difference. A box fixed in degrees shrinks towards the poles,
    which is the whole reason a degree grid is not a reporting grid.
    """
    if south > north:
        raise ValueError(f"south must be <= north, got {south} > {north}")
    span = authalic_sin(north) - authalic_sin(south)
    return abs(math.radians(east - west) * span) * _AUTHALIC_RADIUS_M**2


def cell_size_m(depth: int) -> float:
    """Equal-area HEALPix cell width at ``depth``, in metres.

    Same formula as ``healpix_resample.cell_size_m``: the square root of one
    cell's solid angle, times the Earth radius.
    """
    if not 0 <= depth <= MAX_DEPTH:
        raise ValueError(f"depth must be in [0, {MAX_DEPTH}], got {depth}")
    return math.sqrt(4.0 * math.pi / (12.0 * 4.0**depth)) * _EARTH_RADIUS_M


def cell_area_m2(depth: int) -> float:
    """True area of one HEALPix cell at ``depth``, in square metres.

    Every cell at a depth has this area, exactly: 12 * 4**depth cells partition
    the ellipsoid. That is what lets a per-cell count be read as a density with
    no latitude correction, and what makes the hierarchy exact.
    """
    if not 0 <= depth <= MAX_DEPTH:
        raise ValueError(f"depth must be in [0, {MAX_DEPTH}], got {depth}")
    return 4.0 * math.pi * _AUTHALIC_RADIUS_M**2 / (12.0 * 4.0**depth)
