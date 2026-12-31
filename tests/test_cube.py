"""Occurrence cubes: counts that add up, on any grid, with an honest range."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("rasterio")

from healpix_connector import cube
from healpix_connector.cells import assign_cells
from healpix_connector.reporting import EEA_CRS, ReportingGrid, _to_lonlat, _to_projected

BOX = (-11.0, 48.0, -5.0, 52.0)


def rec(lon=-8.0, lat=50.0, date="2019-05-01", unc=None, taxon=1, **more):
    return {"source": "OBIS", "taxonomy": "WoRMS", "taxonomy_key": None, "taxon_id": taxon,
            "taxon_name": f"taxon {taxon}", "eventDate": date, "decimalLongitude": lon,
            "decimalLatitude": lat, "coordinateUncertaintyInMeters": unc, **more}


@pytest.fixture(scope="module")
def many():
    rng = np.random.default_rng(1)
    n = 4000
    unc = np.where(rng.random(n) < 0.5, np.nan, 10 ** rng.uniform(0, 4.3, n))
    return [rec(lon, lat, f"{y}-06-01", None if np.isnan(u) else float(u), int(t))
            for lon, lat, y, u, t in zip(rng.uniform(-11, -5, n), rng.uniform(48, 52, n),
                                         rng.integers(2015, 2018, n), unc, rng.integers(1, 5, n))]


def at_square(east, north, **more):
    lon, lat = _to_lonlat(EEA_CRS, np.array([east]), np.array([north]))
    return rec(float(lon[0]), float(lat[0]), **more)


def test_coarser_cells_match_counting_the_records_directly(many):
    c = cube.build(many)
    assert c.n_records == len(many) and c.left_out == {}
    got = c.at_level(9, uncertainty=False).set_index(["taxon_id", "year", "cell"])["n"]
    cells = assign_cells([r["decimalLongitude"] for r in many], [r["decimalLatitude"] for r in many], 9)
    want = pd.Series(1, index=pd.MultiIndex.from_arrays(
        [[r["taxon_id"] for r in many], [int(r["eventDate"][:4]) for r in many], cells])
    ).groupby(level=[0, 1, 2]).sum()
    assert got.to_dict() == want.to_dict()


@pytest.mark.parametrize("resolution", [1_000.0, 10_000.0])
def test_eea_counts_from_the_stored_cube_match_the_records(many, resolution):
    grid = ReportingGrid.eea(resolution, BOX)
    got = cube.build(many).on_grid(grid, uncertainty=False)
    x, y = _to_projected(EEA_CRS, np.array([r["decimalLongitude"] for r in many]),
                         np.array([r["decimalLatitude"] for r in many]))
    want = np.bincount(grid.index_of_projected(x, y), minlength=grid.n_squares)
    have = np.bincount(got["square"], weights=got["n"], minlength=grid.n_squares)
    assert np.array_equal(have, want)


def test_a_coarse_store_does_not_convert_exactly(many):
    """Why the default is level 29: the same comparison fails from 6.4 km cells."""
    grid = ReportingGrid.eea(10_000.0, BOX)
    per = lambda d: cube.build(many, level=d).on_grid(grid, uncertainty=False).groupby("square")["n"].sum()
    assert per(10).sub(per(29), fill_value=0).abs().sum() > 0.1 * len(many)


def test_the_range_brackets_the_count_on_both_grids(many):
    c = cube.build(many)
    for t in (c.at_level(8), c.on_grid(ReportingGrid.eea(10_000.0, (-14, 46, -2, 54)))):
        assert (t["n_certain"] <= t["n"]).all() and (t["n"] <= t["n_possible"]).all()
        assert (t["n_certain"] + t["n_unknown"] <= t["n"]).all()
        assert t["n"].sum() == len(many)
        assert (t["n"] == 0).any()  # possible, but not published there


def test_range_on_a_square_worked_out_by_hand():
    """Square E300N310 of 10 km: its centre is at (3 005 000, 3 105 000) m."""
    records = [at_square(3_005_000, 3_105_000, unc=1000.0),   # wholly inside
               at_square(3_009_500, 3_105_000, unc=1000.0),   # reaches the square to the east
               at_square(3_005_000, 3_105_000)]               # says nothing
    t = cube.build(records).on_grid(ReportingGrid.eea(10_000.0, BOX)).set_index("code")
    assert list(t.index) == ["10kmE300N310", "10kmE301N310"]
    assert t.loc["10kmE300N310", ["n", "n_certain", "n_possible", "n_unknown"]].tolist() == [3, 1, 3, 1]
    assert t.loc["10kmE301N310", ["n", "n_certain", "n_possible", "n_unknown"]].tolist() == [0, 0, 1, 0]


def test_a_circle_near_a_corner_does_not_touch_the_diagonal_square():
    """800 m from both edges is 1131 m from the corner, so 1000 m stops short of it."""
    t = cube.build([at_square(3_009_200, 3_109_200, unc=1000.0)]).on_grid(ReportingGrid.eea(10_000.0, BOX))
    assert set(t["code"]) == {"10kmE300N310", "10kmE301N310", "10kmE300N311"}


def test_a_circle_leaving_the_grid_is_not_certain():
    grid = ReportingGrid(EEA_CRS, 10_000.0, 3_000_000.0, 3_100_000.0, 1, 1)
    t = cube.build([at_square(3_000_500, 3_105_000, unc=1000.0)]).on_grid(grid)
    assert t[["n", "n_certain", "n_possible"]].values.tolist() == [[1, 0, 1]]


def test_records_outside_the_grid_are_not_counted():
    grid = ReportingGrid(EEA_CRS, 10_000.0, 3_000_000.0, 3_100_000.0, 1, 1)
    t = cube.build([at_square(3_005_000, 3_105_000), at_square(3_050_000, 3_105_000)]).on_grid(grid)
    assert t["n"].sum() == 1


def test_dates_decide_the_year_or_leave_the_record_out():
    c = cube.build([rec(date="2019-01-01/2019-12-31"), rec(date="2019-12-30/2020-01-02"),
                    rec(date="May 2005", year=2005), rec(date=None, year=2018), rec(date=None)])
    assert c.table["year"].tolist() == [2018, 2019]
    assert c.left_out == {"date spans several years": 1, "date not understood": 1, "no date": 1}


def test_other_records_left_out_are_counted_by_reason():
    c = cube.build([rec(), rec(lon=None), rec(taxon=None), rec(unc=50_000.0), rec(unc=0.0)],
                   max_uncertainty_m=10_000)
    assert c.left_out == {"no position": 1, "no taxon": 1, "uncertainty above the limit": 1}
    assert c.n_records == 2 and c.table["uncertainty_m"].isna().all()  # 0 m is not a statement
    assert c.provenance["cube"]["records_read"] == 5 and c.provenance["cube"]["records_kept"] == 2


@pytest.mark.parametrize("status, kept", [("ABSENT", 0), ("absent", 0), ("PRESENT", 1), (None, 1)])
def test_an_absence_is_never_counted_as_a_record(status, kept):
    c = cube.build([rec(occurrenceStatus=status)])
    assert c.n_records == kept and sum(c.left_out.values()) == 1 - kept


def test_group_counts_every_taxon_of_the_cell_and_year():
    t = cube.build([rec(taxon=1), rec(taxon=1), rec(taxon=2), rec(taxon=2, date="2020")]).at_level(10)
    assert t.set_index(["taxon_id", "year"])["n_group"].to_dict() == {(1, 2019): 3, (2, 2019): 3, (2, 2020): 1}


def test_two_repositories_are_refused():
    with pytest.raises(ValueError, match="one source"):
        cube.build([rec(), {**rec(), "source": "GBIF"}])


def test_a_range_too_large_to_list_is_refused():
    c = cube.build([rec(unc=300_000.0)])
    with pytest.raises(ValueError, match="max_uncertainty_m"):
        c.at_level(20)
    assert c.at_level(20, uncertainty=False)["n"].sum() == 1


def test_a_cube_cannot_be_refined():
    with pytest.raises(ValueError, match="children"):
        cube.build([rec()], level=10).at_level(11)


def test_an_empty_request_gives_an_empty_cube():
    c = cube.build([])
    assert c.n_records == 0 and len(c.at_level(8)) == 0
    assert len(c.on_grid(ReportingGrid.eea(10_000.0, BOX))) == 0


@pytest.mark.parametrize("date, year", [
    ("10/06/2016", 2016), ("31/12/2016", 2016), ("12/31/2016", 2016), ("1954/07/21", 1954),
    ("1996/05/20/1996/06/02", 1996),
    ("31/31/2016", None), ("0/06/2016", None), ("10/06/16", None), ("1996/12/30/1997/01/02", None),
    ("2005/06/2005/06", None), ("2005/1995", None), ("10/06/2016 or later", None)])
def test_a_slashed_date_counts_when_its_year_is_clear(date, year):
    c = cube.build([rec(date=date)])
    assert list(c.table["year"]) == ([year] if year else [])
    assert c.left_out == ({} if year else {"date not understood": 1})
    assert c.provenance["cube"]["year_only_dates"] == (1 if year else 0)


def test_dates_already_understood_are_not_called_year_only():
    c = cube.build([rec(date=d) for d in ("2019-05-01", "2019", "2019-05-01/2019-05-09", "2019-05-01/09")])
    assert c.n_records == 4 and c.provenance["cube"]["year_only_dates"] == 0


def test_a_date_in_the_future_is_left_out_and_counted():
    from datetime import datetime, timezone

    now = datetime.now(timezone.utc).year
    c = cube.build([rec(date=f"{now}-01-01"), rec(date=f"{now + 1}-06-26/{now + 1}-06-26"), rec(date=str(now + 2))])
    assert c.table["year"].tolist() == [now] and c.left_out == {"date in the future": 2}


@pytest.mark.parametrize("text, name", [
    ("HumanObservation", "HumanObservation"), ("HUMAN_OBSERVATION", "HumanObservation"),
    ("Human observation", "HumanObservation"), ("PRESERVED_SPECIMEN", "PreservedSpecimen"),
    ("something  else", "something_else"), ("", "NotStated"), (None, "NotStated")])
def test_types_of_record_are_written_one_way(text, name):
    assert cube.record_type(text) == name


def test_types_of_record_can_be_left_out():
    def of(kind, **more):
        return {**rec(**more), "basisOfRecord": kind}

    records = [of("HumanObservation"), of("MACHINE_OBSERVATION"), of("MachineObservation"),
               of("MachineObservation", taxon=9), of(None)]
    c = cube.build(records)
    assert c.record_types() == {"MachineObservation": 3, "HumanObservation": 1, "NotStated": 1}
    kept = c.select(without="MACHINE_OBSERVATION")
    assert kept.n_records == 2 and 9 not in kept.taxa
    assert kept.left_out == {"type of record not selected: MachineObservation": 3}
    assert kept.provenance["cube"]["records_kept"] == 2
    assert c.n_records == 5 and c.left_out == {}  # the original is unchanged
    # the same as never reading them
    same = cube.build([records[0], records[4]])
    assert kept.at_level(10).equals(same.at_level(10))
    assert c.select(only=["HumanObservation", "NotStated"]).table.equals(kept.table)


def test_a_selection_must_name_types_that_are_there():
    c = cube.build([{**rec(), "basisOfRecord": "HumanObservation"}])
    with pytest.raises(ValueError, match="FossilSpecimen"):
        c.select(without="FossilSpecimen")
    with pytest.raises(ValueError, match="either"):
        c.select()
    with pytest.raises(ValueError, match="either"):
        c.select(only="HumanObservation", without="HumanObservation")


def sighting(dataset, date="2019-05-01", lon=-8.0, taxon=1):
    return rec(lon=lon, date=date, taxon=taxon, dataset_id=dataset)


def test_overlaps_finds_a_copy_inside_a_larger_dataset():
    big = [sighting("big", f"2019-05-{d:02d}") for d in range(1, 11)]
    copy = [sighting("copy", f"2019-05-{d:02d}T08:30:00Z", lon=-8.001) for d in range(1, 5)]
    pairs = cube.overlaps([*big, *copy, sighting("copy", "2018-01-01"), sighting("other", "2019-05-01", taxon=2)])
    assert pairs.to_dict("records") == [
        {"dataset_id": "copy", "records": 5, "other_id": "big", "other_records": 10, "shared": 4, "share": 0.8}]


@pytest.mark.parametrize("date", ["2019-05-01", "2019-05-01T08:30:00+02:00", "2019-05-01 08:30:00",
                                  "2019-05-01T08:00:00/2019-05-01T09:00:00", "2019-05-01T08:00/09:00"])
def test_overlaps_reads_a_day_however_it_is_written(date):
    assert cube.overlaps([sighting("a", date), sighting("b")])["shared"].tolist() == [1]


def test_overlaps_counts_repeats_only_as_often_as_both_have_them():
    pairs = cube.overlaps([sighting("a")] * 3 + [sighting("b")] * 2 + [sighting("b", "2001-01-01")] * 5)
    assert (pairs["dataset_id"][0], pairs["shared"][0], pairs["records"][0]) == ("a", 2, 3)


@pytest.mark.parametrize("date", ["2019", "2019-05", "2019-05-01/2019-05-03", None])
def test_overlaps_needs_a_full_date(date):
    assert len(cube.overlaps([sighting("a", date), sighting("b", date)])) == 0
    assert len(cube.overlaps([])) == 0


def test_a_dataset_can_be_left_out_and_is_counted():
    records = [sighting("a"), sighting("b"), sighting("b")]
    c = cube.build(records, without_datasets="b")
    assert c.n_records == 1 and c.left_out == {"dataset left out: b": 2}
    assert c.provenance["cube"]["without_datasets"] == ["b"]
    with pytest.raises(ValueError, match="no records of dataset"):
        cube.build(records, without_datasets=["c"])
