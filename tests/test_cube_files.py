"""A cube written to disk: complete, consistent, and never overwritten."""

import csv
import hashlib
import json

import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("rasterio")
xr = pytest.importorskip("xarray")
pytest.importorskip("zarr")

from healpix_connector import cube, cube_files



def rec(lon=-8.0, lat=50.0, date="2019-05-01", unc=None, taxon=1):
    return {"source": "OBIS", "taxonomy": "WoRMS", "taxonomy_key": None, "taxon_id": taxon,
            "taxon_name": f"taxon {taxon}", "eventDate": date, "decimalLongitude": lon,
            "decimalLatitude": lat, "coordinateUncertaintyInMeters": unc}


BY = "This work is licensed under a Creative Commons Attribution (CC-BY) 4.0 License"
NC = "This work is licensed under a  Creative Commons Attribution Non Commercial (CC-BY-NC) 4.0 License"


def datasets():
    return [{"dataset_id": "a", "title": "A, with a comma", "license": BY, "url": "https://example.org/a",
             "citation": "A (2020)", "records": 2},
            {"dataset_id": "b", "title": "B", "license": NC, "doi": "10.1/b", "citation": None, "records": 1}]


def made():
    return cube.build([rec(), rec(unc=30.0), rec(lon=-7.0, taxon=2, date="2021"), rec(date=None)])


def write(folder, c=None, **more):
    return cube_files.write(c or made(), folder, **{**dict(
        name="demo", version="1", title="Demo", description="A demo.", recipe={"depth": 29},
        datasets=datasets(), creator={"name": "A Person", "orcid": "https://orcid.org/0000-0000-0000-0000"},
        started="2026-12-29T10:00:00+01:00", ended="2026-12-29T10:01:00+01:00"), **more})


@pytest.mark.parametrize("text, spdx", [
    (BY, "CC-BY-4.0"), (NC, "CC-BY-NC-4.0"), ("CC0", "CC0-1.0"),
    ("http://creativecommons.org/licenses/by/4.0/legalcode", "CC-BY-4.0"),
    ("http://creativecommons.org/licenses/by-nc/4.0/legalcode", "CC-BY-NC-4.0"),
    ("http://creativecommons.org/publicdomain/zero/1.0/legalcode", "CC0-1.0"),
    ("To the extent possible under law, the publisher has dedicated it to the Public Domain (CC0 1.0)", "CC0-1.0"),
    ("https://creativecommons.org/licenses/by-sa/4.0/", None), ("CC-BY-NC-ND 4.0", None),
    ("All rights reserved", None), ("", None), (None, None)])
def test_licence_statements(text, spdx):
    assert cube_files.licence_id(text) == spdx


def test_the_strictest_licence_wins_and_an_unclear_one_is_refused():
    assert cube_files.combined_licence(datasets()) == "CC-BY-NC-4.0"
    assert cube_files.combined_licence(datasets()[:1]) == "CC-BY-4.0"
    with pytest.raises(ValueError, match="C unclear"):
        cube_files.combined_licence(datasets() + [{"title": "C unclear", "license": "ask us"}])
    with pytest.raises(ValueError):
        cube_files.combined_licence([])


def test_a_cube_comes_back_as_it_was_written(tmp_path):
    c = made()
    back = cube_files.read(write(tmp_path / "x", c))
    pd.testing.assert_frame_equal(back.table, c.table, check_dtype=False)
    assert (back.depth, back.taxa, back.left_out) == (c.depth, c.taxa, c.left_out)
    pd.testing.assert_frame_equal(back.at_depth(8), c.at_depth(8), check_dtype=False)


def test_the_same_cube_gives_the_same_bytes_and_is_never_overwritten(tmp_path):
    a, b = write(tmp_path / "a"), write(tmp_path / "b")
    for f in ("counts.csv.gz", "item.json", "ro-crate-metadata.json"):
        assert (a / f).read_bytes() == (b / f).read_bytes()
    with pytest.raises(FileExistsError):
        write(a)


def test_the_map_holds_the_totals(tmp_path):
    ds = xr.open_zarr(write(tmp_path / "x") / "map.zarr", consolidated=True)
    assert int(ds["records"].sum()) == 3 and ds.attrs["dggs"]["refinement_level"] == 10
    assert (ds["records_certain"] <= ds["records"]).all() and (ds["records"] <= ds["records_possible"]).all()
    assert ds["taxa"].values.max() == 1


def test_the_crate_describes_the_run_and_every_reference_resolves(tmp_path):
    folder = write(tmp_path / "x")
    crate = json.loads((folder / "ro-crate-metadata.json").read_text())
    graph = crate["@graph"]
    # a term that is neither in RO-Crate 1.1 nor declared here makes the crate invalid
    assert set(crate["@context"][1]) == {"sha256", "creditText"}
    by_id = {e["@id"]: e for e in graph}
    assert len(by_id) == len(graph)

    def refs(v):
        if isinstance(v, dict):
            yield v["@id"]
        elif isinstance(v, list):
            for x in v:
                yield from refs(x)
    missing = {r for e in graph for v in e.values() for r in refs(v)} - set(by_id)
    assert missing == {"https://w3id.org/ro/crate/1.1"}
    [run] = [e for e in graph if e["@type"] == "CreateAction"]
    assert run["startTime"] == "2026-12-29T09:00:00Z" < run["endTime"]
    assert {"instrument", "agent", "object", "result"} <= set(run)
    assert "https://doi.org/10.1/b" in by_id
    for e in graph:
        if e["@type"] == "File":
            assert e["sha256"] == hashlib.sha256((folder / e["@id"]).read_bytes()).hexdigest()
    listed = {p["@id"].rstrip("/") for p in by_id["./"]["hasPart"]} | {"ro-crate-metadata.json"}
    assert listed == {p.name for p in folder.iterdir()}


def test_the_stac_item_matches_the_files(tmp_path):
    folder = write(tmp_path / "x", base_url="https://data.example.org/demo/")
    item = json.loads((folder / "item.json").read_text())
    p = item["properties"]
    assert (p["license"], p["datetime"], p["start_datetime"][:4], p["end_datetime"][:4]) == (
        "CC-BY-NC-4.0", None, "2019", "2021")
    assert sum(link["rel"] == "derived_from" for link in item["links"]) == 2
    counts = item["assets"]["counts"]
    assert counts["href"] == "https://data.example.org/demo/counts.csv.gz"
    data = (folder / "counts.csv.gz").read_bytes()
    assert counts["file:size"] == len(data)
    assert counts["file:checksum"] == "1220" + hashlib.sha256(data).hexdigest()


def test_the_dataset_list_keeps_titles_licences_and_counts(tmp_path):
    rows = list(csv.DictReader(open(write(tmp_path / "x") / "datasets.csv", encoding="utf-8")))
    assert [(r["title"], r["license_id"], r["records"]) for r in rows] == [
        ("A, with a comma", "CC-BY-4.0", "2"), ("B", "CC-BY-NC-4.0", "1")]


def test_an_empty_cube_or_an_unclear_licence_leaves_no_folder(tmp_path):
    with pytest.raises(ValueError, match="empty"):
        write(tmp_path / "x", cube.build([]))
    with pytest.raises(ValueError, match="licence"):
        write(tmp_path / "x", datasets=[{"title": "C", "license": None}])
    assert not (tmp_path / "x").exists()
