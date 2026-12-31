"""GRID4EARTH conventions, stated once so no module can drift from them.

- NESTED ordering only: the multi-resolution join relies on ``parent = cell >> 2``.
- WGS84 always, passed explicitly: healpix-geo defaults to ``"sphere"``.
- Resolution is called *level*, as agreed in GRID4EARTH and used by healpix-resample.
  The CF and Zarr DGGS metadata call it ``refinement_level``, and most functions of
  healpix-geo still call it ``depth``: all are the same number (nside = 2**level).
  This package said ``depth`` until 0.8: those names still work, with a warning.
"""

from __future__ import annotations

import functools
import inspect
import math
import warnings

ELLIPSOID = "WGS84"
INDEXING_SCHEME = "nested"
MAX_LEVEL = 29


def _warn_depth(old: str, new: str) -> None:
    warnings.warn(f"{old!r} is now {new!r}; the old name will be removed in 1.0",
                  DeprecationWarning, stacklevel=3)


def _was_depth(obj):
    """Let a function or class whose names say ``level`` still be used with ``depth``."""
    if inspect.isclass(obj):
        obj.__init__ = _was_depth(obj.__init__)

        def depth(self):
            """Old name of ``level``."""
            _warn_depth("depth", "level")
            return self.level

        obj.depth = property(depth)
        return obj
    old = {n.replace("level", "depth"): n for n in inspect.signature(obj).parameters if "level" in n}

    @functools.wraps(obj)
    def call(*args, **kwargs):
        for k in old.keys() & kwargs.keys():
            if old[k] in kwargs:
                raise TypeError(f"{obj.__name__}() got both {old[k]!r} and its old name {k!r}")
            _warn_depth(k, old[k])
            kwargs[old[k]] = kwargs.pop(k)
        return obj(*args, **kwargs)

    return call


def __getattr__(name):
    if name == "MAX_DEPTH":
        _warn_depth("MAX_DEPTH", "MAX_LEVEL")
        return MAX_LEVEL
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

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


@_was_depth
def cell_size_m(level: int) -> float:
    """Equal-area HEALPix cell width at ``level``, in metres.

    Same formula as ``healpix_resample.cell_size_m``: the square root of one
    cell's solid angle, times the Earth radius.
    """
    if not 0 <= level <= MAX_LEVEL:
        raise ValueError(f"level must be in [0, {MAX_LEVEL}], got {level}")
    return math.sqrt(4.0 * math.pi / (12.0 * 4.0**level)) * _EARTH_RADIUS_M


@_was_depth
def cell_area_m2(level: int) -> float:
    """True area of one HEALPix cell at ``level``, in square metres.

    Every cell at a level has this area, exactly: 12 * 4**level cells partition
    the ellipsoid. That is what lets a per-cell count be read as a density with
    no latitude correction, and what makes the hierarchy exact.
    """
    if not 0 <= level <= MAX_LEVEL:
        raise ValueError(f"level must be in [0, {MAX_LEVEL}], got {level}")
    return 4.0 * math.pi * _AUTHALIC_RADIUS_M**2 / (12.0 * 4.0**level)
