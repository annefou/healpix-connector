import numpy as np
import pytest

from healpix_connector.binning import bin_to_cells, check_binning_valid
from healpix_connector.conventions import ELLIPSOID

RES = 1 / 120  # 30 arc-seconds, like CHELSA


def grid(lon0, lon1, lat0, lat1, res=RES):
    lon = np.arange(lon0 + res / 2, lon1, res)
    lat = np.arange(lat1 - res / 2, lat0, -res)  # north first, like GeoTIFF rows
    return lon, lat


def interior(stats, lon0, lon1, lat0, lat1, margin=0.5):
    """Cells whose centre is well inside the grid, so they are fully covered."""
    from healpix_geo import nested

    clon, clat = nested.healpix_to_lonlat(stats.cell_ids, np.uint8(stats.depth), ellipsoid=ELLIPSOID)
    clon = np.where(clon > 180, clon - 360, clon)
    return ((clon > lon0 + margin) & (clon < lon1 - margin)
            & (clat > lat0 + margin) & (clat < lat1 - margin)), clat


def test_constant_field_has_no_spread_and_full_coverage():
    lon, lat = grid(-4, -2, 40, 42)
    vals = np.full((lat.size, lon.size), 14.0)
    s = bin_to_cells(vals, lon, lat, depth=8, res_deg=RES)
    inside, _ = interior(s, -4, -2, 40, 42)
    assert inside.any()
    assert np.allclose(s.mean, 14.0)
    assert np.allclose(s.std, 0.0)
    assert np.allclose(s.coverage[inside], 1.0, atol=0.02)
    assert s.pixel_count.sum() == vals.size


def test_linear_field_mean_matches_cell_centre_and_spread_is_nonzero():
    lon, lat = grid(-4, -2, 40, 42)
    LAT = np.broadcast_to(lat[:, None], (lat.size, lon.size))
    vals = 20.0 - 0.5 * LAT  # 0.5 degC per degree of latitude
    s = bin_to_cells(vals, lon, lat, depth=8, res_deg=RES)
    inside, clat = interior(s, -4, -2, 40, 42)
    # The area-weighted mean of a linear field is its value at the cell centroid.
    assert np.allclose(s.mean[inside], 20.0 - 0.5 * clat[inside], atol=0.01)
    assert (s.std[inside] > 0.01).all()
    assert (s.minimum <= s.mean).all() and (s.mean <= s.maximum).all()


def test_missing_pixels_reduce_coverage():
    lon, lat = grid(-4, -2, 40, 42)
    vals = np.full((lat.size, lon.size), 1.0)
    vals[:, : lon.size // 2] = np.nan
    s = bin_to_cells(vals, lon, lat, depth=8, res_deg=RES)
    assert s.pixel_count.sum() == np.isfinite(vals).sum()
    assert s.coverage.max() <= 1.02


def test_depth_too_fine_for_binning_is_refused():
    with pytest.raises(ValueError, match="overlap-conservative"):
        check_binning_valid(depth=12, res_deg=RES, lat=40.0)
    check_binning_valid(depth=9, res_deg=RES, lat=40.0)  # ~13 km cells: fine


# ---------------------------------------------------------------- oversampling


def test_oversample_one_is_the_default_behaviour():
    lon, lat = grid(-4, -3, 40, 41)
    vals = np.random.default_rng(0).normal(size=(lat.size, lon.size))
    a = bin_to_cells(vals, lon, lat, depth=8, res_deg=RES)
    b = bin_to_cells(vals, lon, lat, depth=8, res_deg=RES, oversample=1)
    assert np.array_equal(a.mean, b.mean)
    assert np.array_equal(a.pixel_count, b.pixel_count)
    assert a.oversample == 1


def test_oversampling_admits_depths_the_guard_would_refuse():
    """Depth 12 is 2 CHELSA pixels wide; a 6-fold lattice makes it 12 samples wide."""
    with pytest.raises(ValueError, match="oversample=6"):
        check_binning_valid(depth=12, res_deg=RES, lat=40.0)
    check_binning_valid(depth=12, res_deg=RES, lat=40.0, oversample=6)


def test_oversampling_multiplies_the_sample_count():
    lon, lat = grid(-4, -3.5, 40, 40.5)
    vals = np.full((lat.size, lon.size), 3.0)
    a = bin_to_cells(vals, lon, lat, depth=8, res_deg=RES)
    b = bin_to_cells(vals, lon, lat, depth=8, res_deg=RES, oversample=4)
    assert b.oversample == 4
    assert b.pixel_count.sum() == 16 * a.pixel_count.sum()
    assert np.allclose(b.mean, 3.0)  # a constant field stays exact
    assert b.std.max() < 1e-9  # a constant field has no spread, bar rounding


def test_oversampling_is_refused_below_one():
    with pytest.raises(ValueError, match="oversample must be >= 1"):
        check_binning_valid(depth=8, res_deg=RES, lat=40.0, oversample=0)


def test_oversampling_conserves_the_area_weighted_total():
    """The lattice redistributes the field among cells; it must not create or lose any."""
    lon, lat = grid(-4, -3, 40, 41)
    LON, LAT = np.meshgrid(lon, lat)
    vals = 10.0 + np.sin(np.radians(LON) * 400) + np.cos(np.radians(LAT) * 400)
    depth = 9
    totals = []
    for oversample in (1, 2, 4):
        st = bin_to_cells(vals, lon, lat, depth, RES, oversample=oversample)
        # coverage * cell_area is the source area that answered the cell.
        cell_area = 4.0 * np.pi * 6_371_007.2**2 / (12.0 * 4.0**depth)
        totals.append(float(np.sum(st.mean * st.coverage * cell_area)))
    assert np.allclose(totals, totals[0], rtol=1e-6), totals


def test_oversampling_fills_cells_that_centres_leave_empty():
    """Below the pixel size, centre-binning leaves gaps a lattice closes."""
    lon, lat = grid(-4, -3, 40, 41)
    vals = np.random.default_rng(0).normal(size=(lat.size, lon.size))
    depth = 12  # ~1.6 km cells, about two CHELSA pixels wide
    found = [bin_to_cells(vals, lon, lat, depth, RES, oversample=s).cell_ids.size
             for s in (6, 12, 24)]
    assert found[0] <= found[1] <= found[2], found
    coarse = bin_to_cells(vals, lon, lat, depth=9, res_deg=RES)
    assert found[0] > coarse.cell_ids.size  # finer depth really does resolve more
