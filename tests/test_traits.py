"""TRY plant trait exports.

The fixture is 47 real rows from TRY request 15160 (see ``data/README.md``),
chosen so that each case the reader must handle is present: a usable coordinate
pair, an outlier, a latitude recorded as ``0`` with no standardised value, and no
latitude row at all.
"""

from pathlib import Path

import numpy as np
import pytest

from healpix_connector import traits

FIX = Path(__file__).parent / "data" / "try_request_15160_sample.tsv"
LEVEL = 10


@pytest.fixture(scope="module")
def table():
    return traits.read(FIX, level=LEVEL, request_id="15160")


def test_an_export_is_mostly_not_traits(table):
    """4 trait rows carry 43 ancillary rows, which is where the coordinates are."""
    assert len(table.records) == 4
    assert table.n_ancillary_rows == 43


def test_ancillary_rows_are_gathered_onto_their_observation(table):
    """Latitude and longitude are sibling rows sharing an ObservationID."""
    rec = next(r for r in table.records if r["observation_id"] == "208061")
    assert rec["lat"] == pytest.approx(53.2282732803)
    assert rec["lon"] is not None
    assert rec["cell"] is not None


@pytest.mark.parametrize(
    "observation,placed,why",
    [
        ("208061", True, "a usable coordinate pair"),
        ("1125847", True, "a usable coordinate pair, and an outlier"),
        ("210128", False, "Latitude row present but StdValue empty"),
        ("94068", False, "no Latitude row at all"),
    ],
)
def test_each_coordinate_case(table, observation, placed, why):
    rec = next(r for r in table.records if r["observation_id"] == observation)
    assert (rec["cell"] is not None) is placed, why


def test_a_latitude_of_zero_with_no_std_value_is_not_null_island(table):
    """The case this reader exists to get right.

    Observation 210128 has a Latitude row whose ``StdValue`` is empty and whose
    ``OrigValueStr`` is the bare string ``0``. Measured on the full request
    15160: 14 of its 98 Latitude rows are like this. Treating ``OrigValueStr``
    as a fallback would place 14 trait measurements at 0N 0E, which is in the
    Gulf of Guinea, and nothing would raise.

    ``OrigValueStr`` is not a fallback for a coordinate in any case: where it is
    populated it holds the original text, which here is a range in degrees and
    minutes such as ``38d41' - 39d7' N``, and ``StdValue`` is TRY's standardised
    midpoint of that range.
    """
    rec = next(r for r in table.records if r["observation_id"] == "210128")
    assert rec["cell"] is None
    assert rec["lat"] is None, "a coordinate must come from StdValue, never OrigValueStr"
    assert not any(r.get("lat") == 0 for r in table.records)
    assert rec["value"] is not None, "the trait value itself is still kept"


def test_error_risk_is_passed_through_and_not_filtered(table):
    """TRY's own outlier indicator, in standard deviations from the trait mean.

    It is not a rare flag: 13 of 150 trait values in request 15160 and 15 of 107
    in 15161 exceed three standard deviations. Filtering silently would discard
    real measurements; dropping the field would let them pass unnoticed.
    """
    risks = [r["error_risk"] for r in table.records]
    assert all(x is not None for x in risks)
    assert sum(1 for x in risks if x > 3.0) == 1
    assert len(table.records) == 4, "the outlier is kept, not removed"


def test_by_cell_reports_outliers_alongside_the_mean(table):
    """Both placed measurements fall in one cell at level 10."""
    stats = traits.by_cell(table)
    assert len(stats) == 1
    (cell, s), = stats.items()
    assert s["n"] == 2
    assert s["n_outliers"] == 1
    assert s["n_species"] >= 1
    values = [r["value"] for r in table.records if r["cell"] == cell]
    assert s["mean"] == pytest.approx(float(np.mean(values)))


def test_the_outlier_is_included_in_the_mean(table):
    """Reported, not removed: the caller decides."""
    stats = traits.by_cell(table)
    (_, s), = stats.items()
    placed = [r["value"] for r in table.records if r["cell"] is not None]
    assert s["mean"] == pytest.approx(float(np.mean(placed)))


def test_provenance_survives_the_read(table):
    """CC-BY obliges attribution, and TRY names the work to cite per record."""
    for rec in table.records:
        assert rec["request_id"] == "15160"
        assert rec["dataset_id"]
        assert rec["reference"], "the per-record citation the licence requires"


def test_without_a_level_nothing_is_placed():
    t = traits.read(FIX)
    assert t.level is None
    assert all(r["cell"] is None for r in t.records)
    assert t.unplaced == len(t.records)
    assert t.cells().size == 0


def test_units_are_reported_per_trait(table):
    """CHELSA shipped no unit at all; TRY declares one, so keep it."""
    for info in table.traits.values():
        assert info["unit"] == "mm2 mg-1"
        assert info["n"] >= 1


def test_a_file_that_is_not_a_try_export_is_refused(tmp_path):
    p = tmp_path / "not-try.tsv"
    p.write_text("lon\tlat\tvalue\n1.0\t2.0\t3.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a TRY export"):
        traits.read(p)


def test_cells_are_wgs84_nested(table):
    """The grid convention, not healpix-geo's spherical default."""
    from healpix_geo import nested

    rec = next(r for r in table.records if r["cell"] is not None)
    expected = nested.lonlat_to_healpix(
        np.array([rec["lon"]]), np.array([rec["lat"]]), np.uint8(LEVEL),
        ellipsoid="WGS84",
    )
    assert rec["cell"] == int(expected[0])
    sphere = nested.lonlat_to_healpix(
        np.array([rec["lon"]]), np.array([rec["lat"]]), np.uint8(LEVEL),
        ellipsoid="sphere",
    )
    assert int(sphere[0]) != rec["cell"], "WGS84 and sphere must not agree here"
