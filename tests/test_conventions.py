import math
import numpy as np
import pytest

from healpix_connector.conventions import ELLIPSOID, MAX_DEPTH, cell_area_m2, cell_size_m


@pytest.mark.parametrize(
    "depth, km",
    [(7, 50.93), (8, 25.47), (10, 6.37), (12, 1.59), (13, 0.80)],
)
def test_cell_sizes_match_the_design_note(depth, km):
    assert cell_size_m(depth) / 1000 == pytest.approx(km, abs=0.01)


def test_depth_out_of_range_is_refused():
    with pytest.raises(ValueError):
        cell_size_m(30)


def test_healpix_geo_is_used_on_wgs84_nested():
    # The Canberra point used throughout the design note, at depth 8.
    from healpix_geo import nested

    cells = nested.lonlat_to_healpix(
        np.array([149.13]), np.array([-35.28]), np.uint8(8), ellipsoid=ELLIPSOID
    )
    assert cells.shape == (1,)
    # NESTED: the parent at depth 7 is the cell id shifted right by two bits.
    parent = nested.lonlat_to_healpix(
        np.array([149.13]), np.array([-35.28]), np.uint8(7), ellipsoid=ELLIPSOID
    )
    assert int(cells[0]) >> 2 == int(parent[0])


# ------------------------------------------------------------- cell_area_m2


def test_every_cell_at_a_depth_has_the_same_area_and_they_tile_the_ellipsoid():
    """12 * 4**depth cells partition the ellipsoid: that is the equal-area claim.

    Checked against WGS84's *published* surface area rather than against our own
    radius, so the assertion rests on an outside authority. An earlier version
    compared with ``4 pi r**2`` for a rounded 6371007.181 m, which only restated
    the constant it was meant to check.
    """
    published_wgs84_surface_m2 = 5.100656217e14
    for depth in range(0, 15):
        total = cell_area_m2(depth) * 12 * 4 ** depth
        assert total == pytest.approx(published_wgs84_surface_m2, rel=1e-9)


def test_a_cell_is_a_quarter_of_its_parent():
    for depth in range(1, 15):
        assert cell_area_m2(depth) == pytest.approx(cell_area_m2(depth - 1) / 4, rel=1e-12)


def test_known_areas_match_the_independent_polygon_measurement():
    """examples/grid_area_errors.py integrates cell outlines and gets these."""
    assert cell_area_m2(9) / 1e6 == pytest.approx(162.1455, abs=1e-4)
    assert cell_area_m2(10) / 1e6 == pytest.approx(40.5364, abs=1e-4)


def test_the_area_radius_is_authalic_not_the_mean_radius():
    """The two differ by 2.3e-6; cell_size_m keeps the mean one for parity."""
    from healpix_connector.conventions import _AUTHALIC_RADIUS_M, _EARTH_RADIUS_M

    assert _AUTHALIC_RADIUS_M == pytest.approx(6_371_007.181, abs=1e-3)
    assert _AUTHALIC_RADIUS_M != _EARTH_RADIUS_M
    # so sqrt(area) and cell_size_m agree to within that, and no further
    for depth in (5, 10, 15):
        assert math.sqrt(cell_area_m2(depth)) == pytest.approx(cell_size_m(depth), rel=3e-6)


def test_depth_is_bounds_checked_like_cell_size():
    for bad in (-1, MAX_DEPTH + 1):
        with pytest.raises(ValueError, match="depth must be in"):
            cell_area_m2(bad)
