import inspect

import numpy as np
import pytest

from healpix_connector.binning import coarsen, bin_to_cells, check_binning_valid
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


# ---------------------------------------------------------------- coarsen


def _synthetic(depth, oversample=1, res_deg=1 / 120):
    """A field with structure in both axes, binned at one depth."""
    lon = np.arange(-4.0, -3.0, res_deg)
    lat = np.arange(41.0, 40.0, -res_deg)
    LON, LAT = np.meshgrid(lon, lat)
    vals = 10.0 + 3.0 * np.sin(np.radians(LON * 40)) + 2.0 * LAT
    return bin_to_cells(vals, lon, lat, depth, res_deg, oversample=oversample), vals, lon, lat


def test_coarsening_equals_binning_directly_at_the_coarse_depth():
    """The claim: a weighted mean is associative, so the pyramid is exact."""
    res = 1 / 120
    fine, vals, lon, lat = _synthetic(9, oversample=4, res_deg=res)
    for depth in (8, 7, 6):
        direct = bin_to_cells(vals, lon, lat, depth, res, oversample=4)
        rolled = coarsen(fine, depth)
        assert np.array_equal(rolled.cell_ids, direct.cell_ids)
        # relative, because the only difference is the order of a few million
        # floating-point additions
        assert np.allclose(rolled.mean, direct.mean, rtol=1e-11, atol=0)
        assert np.allclose(rolled.std, direct.std, rtol=1e-8, atol=1e-12)
        assert np.allclose(rolled.coverage, direct.coverage, rtol=1e-12, atol=0)
        assert np.array_equal(rolled.minimum, direct.minimum)
        assert np.array_equal(rolled.maximum, direct.maximum)
        assert rolled.pixel_count.sum() == direct.pixel_count.sum()


def test_coarsening_one_depth_at_a_time_matches_going_straight_there():
    fine, *_ = _synthetic(9, oversample=2)
    step = coarsen(coarsen(coarsen(fine, 8), 7), 6)
    jump = coarsen(fine, 6)
    assert np.array_equal(step.cell_ids, jump.cell_ids)
    assert np.allclose(step.mean, jump.mean, rtol=1e-11, atol=0)
    assert np.allclose(step.std, jump.std, rtol=1e-8, atol=1e-12)


def test_parents_are_the_cell_ids_shifted():
    fine, *_ = _synthetic(9)
    out = coarsen(fine, 7)
    assert np.array_equal(out.cell_ids, np.unique(fine.cell_ids >> np.uint64(4)))


def test_coarsen_refuses_to_go_finer_and_is_a_no_op_at_the_same_depth():
    fine, *_ = _synthetic(9)
    with pytest.raises(ValueError, match="coarser depth"):
        coarsen(fine, 10)
    assert coarsen(fine, 9) is fine


def test_an_unweighted_roll_up_is_not_the_same_answer():
    """Why the weights are carried: ignoring them is wrong at partial cells."""
    fine, vals, lon, lat = _synthetic(9, oversample=4)
    direct = bin_to_cells(vals, lon, lat, 7, 1 / 120, oversample=4)
    parents = fine.cell_ids >> np.uint64(4)
    ids, inv = np.unique(parents, return_inverse=True)
    naive = np.bincount(inv, weights=fine.mean) / np.bincount(inv)
    assert np.array_equal(ids, direct.cell_ids)
    # the weighted roll-up is exact; the unweighted one is not
    exact = np.abs(coarsen(fine, 7).mean - direct.mean).max()
    unweighted = np.abs(naive - direct.mean).max()
    assert exact < 1e-9                  # floating point only
    assert unweighted > 1e4 * exact      # the weights are what make it exact


def test_needed_oversample_is_the_smallest_the_guard_accepts():
    from healpix_connector.binning import check_binning_valid, needed_oversample

    for depth, res, lat in ((12, 1 / 120, 50.0), (11, 0.05, 55.0), (9, 0.05, 70.0)):
        s = needed_oversample(depth, res, lat)
        check_binning_valid(depth, res, lat, s)           # must not raise
        if s > 1:
            with pytest.raises(ValueError, match="source samples wide"):
                check_binning_valid(depth, res, lat, s - 1)


# ------------------------------------- cross-validation against healpix-resample


def test_oversampled_binning_converges_to_exact_wgs84_overlap():
    """Our centre-binning must converge to GRID4EARTH's exact overlap remap.

    `bin_to_cells` assigns each source sample to the cell containing its centre,
    which is only approximate: a pixel straddling a cell edge is counted wholly
    on one side. `oversample` shrinks that error by sampling a finer lattice.
    The exact answer is healpix-resample's OverlapConservativeResampler, which
    integrates the true area of intersection.

    Until healpix-resample 2026.12.0 that resampler was sphere-only
    (GRID4EARTH/healpix-resample#64, closed 2026-12-01 by PR #133), so the two
    could not be compared without hand-correcting latitudes. Now it takes
    ellipsoid="WGS84" and transforms geodetic to authalic latitudes itself, so
    this is a like-for-like check of two independent implementations.

    Note `normalization="covered"`. The default, "destination", divides by the
    whole cell area, so a cell the regional source only partly covers comes back
    scaled down by its covered fraction rather than averaged over it. On this
    field that is the difference between a 6.07..7.52 range and 0.04..7.42.
    """
    hr = pytest.importorskip("healpix_resample")
    if "ellipsoid" not in inspect.signature(
        hr.OverlapConservativeResampler.__init__
    ).parameters:
        pytest.skip("healpix-resample predates the WGS84 overlap remap (#133)")

    depth, res = 7, 0.25
    lon_e = np.arange(-11.0, -4.0 + res / 2, res)
    lat_e = np.arange(48.0, 53.0 + res / 2, res)
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    lat_c = 0.5 * (lat_e[:-1] + lat_e[1:])

    LON, LAT = np.meshgrid(lon_c, lat_c)
    field = 10.0 + 3.0 * np.sin(np.radians(4 * LON)) + 2.0 * np.cos(np.radians(3 * LAT))

    res_obj = hr.OverlapConservativeResampler(
        lon_e, lat_e, level=depth, nest=True, ellipsoid="WGS84", normalization="covered"
    ).resample(field, quantity="intensive")
    order = np.argsort(np.asarray(res_obj.cell_ids))
    ex_ids = np.asarray(res_obj.cell_ids)[order]
    ex_val = np.asarray(res_obj.cell_data)[order]

    errors = {}
    for ov in (8, 32):
        st = bin_to_cells(field, lon_c, lat_c, depth, res, oversample=ov)
        common = np.intersect1d(st.cell_ids, ex_ids)
        assert common.size > 100, "the two should agree on which cells exist"
        mine = st.mean[np.searchsorted(st.cell_ids, common)]
        theirs = ex_val[np.searchsorted(ex_ids, common)]
        errors[ov] = float(np.mean(np.abs(mine - theirs)))

    # Agreement at the coarsest oversample the guard allows is already good, and
    # refining must improve it -- that is what makes this a convergence check
    # rather than a one-off coincidence.
    assert errors[8] < 1e-3, errors
    assert errors[32] < errors[8], f"refining did not converge: {errors}"


def test_guard_points_at_the_exact_remap():
    """The guard must keep naming the alternative, not just refuse."""
    with pytest.raises(ValueError, match="overlap-conservative"):
        check_binning_valid(depth=7, res_deg=0.25, lat=50.0, oversample=1)
