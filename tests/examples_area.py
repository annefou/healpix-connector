"""Exact area of a lon/lat box on the WGS84 authalic sphere, for test assertions.

Same method as examples/grid_area_errors.py: the authalic latitude is the area
coordinate of the ellipsoid, so a box's area is R^2 * dlon * d(sin b).
"""

import numpy as np

A = 6378137.0
F = 1.0 / 298.257223563
E2 = 2 * F - F * F
E = np.sqrt(E2)


def _authalic_sin(lat_deg):
    phi = np.radians(np.clip(np.asarray(lat_deg, dtype=float), -90.0, 90.0))
    s = np.sin(phi)
    q = (1 - E2) * (s / (1 - E2 * s * s) - (1 / (2 * E)) * np.log((1 - E * s) / (1 + E * s)))
    qp = (1 - E2) * (1.0 / (1 - E2) - (1 / (2 * E)) * np.log((1 - E) / (1 + E)))
    return q / qp


def _radius():
    qp = (1 - E2) * (1.0 / (1 - E2) - (1 / (2 * E)) * np.log((1 - E) / (1 + E)))
    return A * np.sqrt(qp / 2.0)


def box_area_km2(lon0, lat0, lon1, lat1) -> float:
    r = _radius()
    d = float(_authalic_sin(lat1) - _authalic_sin(lat0))
    return abs(np.radians(lon1 - lon0) * d * r * r) / 1e6
