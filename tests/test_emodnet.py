"""EMODnet fishing intensity, read offline through ``document=``.

The service is not called here. What is checked is the part that can be wrong
silently: turning a per-c-square figure into a density, choosing one year rather
than averaging incomparable windows, and laying the sparse squares back onto
their lattice without inventing zeros.
"""

import numpy as np
import pytest

from healpix_connector.conventions import box_area_m2
from healpix_connector.sources import emodnet


def _feature(lon, lat, value, year="2025", window="2021-2024", rect="39F1",
             eco="Greater North Sea"):
    return {
        "type": "Feature",
        "geometry": None,
        "properties": {
            "lon": lon, "lat": lat, emodnet.VALUE_FIELD: value,
            "fo_year": year, "avgyears": window,
            "stat_rc": rect, "ecoregn": eco, "fsh__fo": "Bottom otter trawls",
        },
    }


def _doc(features):
    return {"type": "FeatureCollection", "features": features}


BBOX = (-2.0, 54.0, 6.0, 58.0)


def test_the_published_value_is_divided_by_the_boxs_own_area():
    doc = _doc([_feature(1.0, 55.0, 100.0)])
    got = emodnet.read("bottom otter trawls", BBOX, document=doc)
    half = emodnet.C_SQUARE_DEG / 2
    expected = box_area_m2(1.0 - half, 55.0 - half, 1.0 + half, 55.0 + half) / 1e6
    assert got.box_area_km2[0] == pytest.approx(expected)
    assert got.density[0] == pytest.approx(100.0 / expected)


def test_the_same_value_is_a_higher_density_further_north():
    """The whole point: a c-square is not a unit of area."""
    doc = _doc([_feature(1.0, 45.0, 10.0), _feature(1.0, 75.0, 10.0)])
    got = emodnet.read("bottom otter trawls", (-2.0, 44.0, 6.0, 76.0), document=doc)
    south, north = got.density[got.lat == 45.0][0], got.density[got.lat == 75.0][0]
    assert north > south
    # areas fall roughly as cos(lat), so the densities rise the same way
    assert north / south == pytest.approx(
        got.box_area_km2[0] / got.box_area_km2[1], rel=1e-9
    )


def test_the_latest_year_is_taken_by_default():
    doc = _doc([
        _feature(1.0, 55.0, 1.0, year="2020", window="2015-2018"),
        _feature(1.0, 55.0, 2.0, year="2025", window="2021-2024"),
    ])
    got = emodnet.read("bottom otter trawls", BBOX, document=doc)
    assert got.year == "2025"
    assert got.averaged_over == "2021-2024"
    assert got.n == 1


def test_an_explicit_year_is_honoured():
    doc = _doc([
        _feature(1.0, 55.0, 1.0, year="2020", window="2015-2018"),
        _feature(1.0, 55.0, 2.0, year="2025", window="2021-2024"),
    ])
    got = emodnet.read("bottom otter trawls", BBOX, document=doc, year="2020")
    assert got.year == "2020"
    assert got.value[0] == 1.0


def test_an_absent_year_is_refused_and_says_what_is_there():
    doc = _doc([_feature(1.0, 55.0, 1.0, year="2025")])
    with pytest.raises(ValueError, match=r"present: \['2025'\]"):
        emodnet.read("bottom otter trawls", BBOX, document=doc, year="1999")


def test_a_year_mixing_averaging_windows_is_refused():
    """Two windows under one year would average incomparable things."""
    doc = _doc([
        _feature(1.0, 55.0, 1.0, year="2025", window="2021-2024"),
        _feature(1.05, 55.0, 2.0, year="2025", window="2018-2021"),
    ])
    with pytest.raises(ValueError, match="mixes averaging windows"):
        emodnet.read("bottom otter trawls", BBOX, document=doc)


def test_an_unknown_gear_is_refused_and_lists_the_known_ones():
    with pytest.raises(ValueError, match="unknown gear"):
        emodnet.read("harpoons", BBOX, document=_doc([]))


def test_an_empty_document_is_refused():
    with pytest.raises(ValueError, match="no bottom otter trawls features"):
        emodnet.read("bottom otter trawls", BBOX, document=_doc([]))


def test_swept_area_layers_are_readable_too():
    """The MSFD seabed-pressure indicator, not just fishing hours."""
    doc = _doc([_feature(1.0, 55.0, 0.5)])
    got = emodnet.read("subsurface", BBOX, document=doc)
    assert got.gear == "subsurface"


# ----------------------------------------------------------------- lattice


def test_squares_absent_from_the_product_stay_nan_rather_than_zero():
    """A square with no fishing and a square outside the product look alike."""
    step = emodnet.C_SQUARE_DEG
    doc = _doc([_feature(1.0, 55.0, 1.0), _feature(1.0 + 2 * step, 55.0, 3.0)])
    got = emodnet.read("bottom otter trawls", BBOX, document=doc)
    grid, lon_axis, lat_axis = emodnet._grid(got, got.value)
    assert grid.shape == (1, 3)
    assert grid[0, 0] == 1.0
    assert np.isnan(grid[0, 1])      # the gap, not a zero
    assert grid[0, 2] == 3.0


def test_the_lattice_puts_each_square_where_its_centre_says():
    step = emodnet.C_SQUARE_DEG
    doc = _doc([
        _feature(1.0, 55.0, 1.0), _feature(1.0 + step, 55.0, 2.0),
        _feature(1.0, 55.0 - step, 3.0),
    ])
    got = emodnet.read("bottom otter trawls", BBOX, document=doc)
    grid, lon_axis, lat_axis = emodnet._grid(got, got.value)
    assert grid[0, 0] == 1.0        # north-west
    assert grid[0, 1] == 2.0        # one step east
    assert grid[1, 0] == 3.0        # one step south


# ------------------------------------------------------------------ cells


def _block(n_lon=14, n_lat=14, value=10.0, lon0=1.0, lat0=55.0):
    step = emodnet.C_SQUARE_DEG
    return _doc([
        _feature(lon0 + j * step, lat0 - i * step, value)
        for i in range(n_lat) for j in range(n_lon)
    ])


def test_a_block_of_equal_values_binds_to_cells():
    got = emodnet.read("bottom otter trawls", BBOX, document=_block())
    stats = emodnet.to_cells(got, 10)
    assert stats.cell_ids.size > 0
    assert stats.depth == 10


def test_the_binned_quantity_is_the_density_not_the_published_value():
    """An area-weighted mean of per-box figures is not a quantity at all."""
    got = emodnet.read("bottom otter trawls", BBOX, document=_block(value=10.0))
    stats = emodnet.to_cells(got, 10)
    covered = stats.coverage > 0.99
    assert covered.any()
    # every box holds 10.0, so every cell must hold 10.0 / that box's area
    assert stats.mean[covered].min() == pytest.approx(
        got.density.min(), rel=1e-3
    )
    assert stats.mean[covered].max() < got.value.max()


def test_the_oversample_is_taken_from_the_guard_not_guessed():
    from healpix_connector.binning import needed_oversample

    got = emodnet.read("bottom otter trawls", BBOX, document=_block())
    # depth 12 cells are far smaller than a 0.05 degree box, so a factor is needed
    assert needed_oversample(12, emodnet.C_SQUARE_DEG, 55.0) > 1
    stats = emodnet.to_cells(got, 12)   # must not raise
    assert stats.oversample == needed_oversample(12, emodnet.C_SQUARE_DEG, 55.0)


def test_the_attribution_names_the_licence_and_the_originator():
    assert "CC-BY 4.0" in emodnet.ATTRIBUTION
    assert "Cogea" in emodnet.ATTRIBUTION
    assert "ICES" in emodnet.ATTRIBUTION
