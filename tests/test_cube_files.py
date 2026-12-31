"""A cube written to disk: complete, consistent, and never overwritten."""

import csv
import hashlib
import json
import sys

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("rasterio")
xr = pytest.importorskip("xarray")
pytest.importorskip("zarr")

from healpix_connector.sample import open_source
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
        name="demo", version="1", title="Demo", description="A demo.", recipe={"level": 29},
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
    assert (back.level, back.taxa, back.left_out) == (c.level, c.taxa, c.left_out)
    pd.testing.assert_frame_equal(back.at_level(8), c.at_level(8), check_dtype=False)


def test_the_types_of_record_are_written_and_read(tmp_path):
    c = cube.build([{**rec(), "basisOfRecord": "HumanObservation"}, {**rec(), "basisOfRecord": "HUMAN_OBSERVATION"},
                    {**rec(), "basisOfRecord": "MACHINE_OBSERVATION"}, rec()])
    folder = write(tmp_path / "x", c)
    assert cube_files.read(folder).record_types() == c.record_types()
    rows = xr.open_zarr(folder / "cube.zarr", group="rows")["record_type"]
    assert rows.attrs["flag_meanings"].split()[0] == "HumanObservation"
    assert list(rows.attrs["flag_values"]) == [0, 1, 2]
    text = (folder / "README.md").read_text(encoding="utf-8")
    assert "HumanObservation 2, " in text and 'without="MachineObservation"' in text
    write(tmp_path / "y", c.select(without="MachineObservation"))  # a selection can be published too


def test_a_cube_written_before_types_were_kept_still_works(tmp_path):
    import zarr

    c = made()
    old = cube.Cube(c.level, c.table.drop(columns="record_type"), c.taxa, c.left_out, c.provenance)
    folder = write(tmp_path / "x", old)
    assert "record_type" not in zarr.open_group(folder / "cube.zarr", mode="r")["rows"]
    back = cube_files.read(folder)
    pd.testing.assert_frame_equal(back.at_level(8), c.at_level(8), check_dtype=False)
    with pytest.raises(ValueError, match="build it again"):
        back.select(without="MachineObservation")


def test_a_cube_opens_at_a_web_address(tmp_path):
    # needs fsspec and aiohttp, which the cube extra declares: do not skip without them
    import functools
    import http.server
    import threading

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    c = made()
    write(tmp_path / "x", c)
    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=tmp_path)) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            address = f"http://127.0.0.1:{server.server_port}/x"
            pd.testing.assert_frame_equal(cube_files.read(address).table, c.table, check_dtype=False)
            assert open_source(f"{address}/cube.zarr", "records_total", group="counts/10").dataset.sizes["cells"] > 0
        finally:
            server.shutdown()


def test_the_same_cube_gives_the_same_bytes_and_is_never_overwritten(tmp_path):
    a, b = write(tmp_path / "a"), write(tmp_path / "b")
    assert (a / "checksums.txt").read_text() == (b / "checksums.txt").read_text()
    with pytest.raises(FileExistsError):
        write(a)


def test_the_counts_are_geoparquet_with_the_cell_centres(tmp_path):
    import struct

    from healpix_geo import nested

    pq = pytest.importorskip("pyarrow.parquet")
    c = made()
    folder = write(tmp_path / "x", c, geoparquet=True)
    t = pq.read_table(folder / "counts.parquet")
    assert "geoparquet" in json.loads((folder / "item.json").read_text())["assets"]
    geo = json.loads(t.schema.metadata[b"geo"])
    column = geo["columns"][geo["primary_column"]]
    assert (geo["version"], column["encoding"], column["geometry_types"]) == ("1.1.0", "WKB", ["Point"])
    assert t["n"].to_pylist() and sum(t["n"].to_pylist()) == c.n_records
    assert t["cell"].to_pylist() == sorted(t["cell"].to_pylist())
    assert None in t["uncertainty_m"].to_pylist()  # not stated is empty, never zero or NaN
    for cell, point in zip(t["cell"].to_pylist(), t["geometry"].to_pylist()):
        order, kind, x, y = struct.unpack("<BIdd", point)
        assert (order, kind) == (1, 1) and column["bbox"][0] <= x <= column["bbox"][2]
        [back] = nested.lonlat_to_healpix([x], [y], 29, ellipsoid="WGS84")
        assert int(back) == cell


def test_the_store_is_zarr_v3_and_the_array_holds_the_same_records(tmp_path):
    c = made()
    folder = write(tmp_path / "x", c)
    assert {json.loads(p.read_text())["zarr_format"] for p in folder.rglob("zarr.json")} == {3}
    ds = xr.open_zarr(folder / "cube.zarr", group="counts/10", consolidated=True)
    assert ds["records"].dims == ("taxon", "time", "cells") and ds.attrs["dggs"]["refinement_level"] == 10
    d = c.at_level(10)
    names = ds["taxon"].attrs["taxon_ids"]
    for name, col in (("records", "n"), ("records_certain", "n_certain"), ("records_possible", "n_possible")):
        assert int(ds[name].sum()) == d[col].sum()
        assert (ds[name].sum(("taxon", "time")) == ds[f"{name}_total"].fillna(0)).all()
        assert not (ds[f"{name}_total"] == 0).any()
        for r in d.itertuples():
            v = ds[name].values[names.index(r.taxon_id), r.year - int(ds["year"].values[0]),
                                list(ds["cell_ids"].values).index(r.cell)]
            assert v == getattr(r, col)
    assert ds["taxa_total"].max() == 1
    assert (ds["records_all_years"].fillna(0) == ds["records"].sum("time")).all()


def test_the_metadata_follow_cf_dggs_and_eopf(tmp_path):
    folder = write(tmp_path / "x")
    root = json.loads((folder / "cube.zarr" / "zarr.json").read_text())
    assert root["attributes"]["Conventions"] == "CF-1.13"
    found, item = root["attributes"]["stac_discovery"], json.loads((folder / "item.json").read_text())
    assert {k: v for k, v in found.items() if k != "assets"} == {k: v for k, v in item.items() if k != "assets"}
    assert {"rows/cell_ids", "counts/10/records"} <= set(root["consolidated_metadata"]["metadata"])
    # a viewer may be given the address of the level itself, where it cannot list the arrays
    level = json.loads((folder / "cube.zarr" / "counts" / "10" / "zarr.json").read_text())
    assert {"cell_ids", "records"} <= set(level["consolidated_metadata"]["metadata"])
    ds = xr.open_zarr(folder / "cube.zarr", group="counts/10", decode_coords="all")
    assert ds.attrs["zarr_conventions"][0]["name"] == "dggs" and "Conventions" not in ds.attrs
    assert ds["crs"].attrs["grid_mapping_name"] == "healpix"
    assert ds["taxon_name"].attrs["standard_name"] == "biological_taxon_name"
    assert list(ds["taxon_lsid"].values) == [f"urn:lsid:marinespecies.org:taxname:{k}" for k in (1, 2)]
    assert list(ds["year"].values) == [2019, 2020, 2021]
    # viewers show only the first day of a step, so the labels must say that it is a year
    assert "year" in ds["time"].attrs["long_name"] and "whole year" in ds["records"].attrs["long_name"]
    assert "whole year" in (folder / "README.md").read_text()
    assert [str(t)[:10] for t in ds["time_bnds"].values[0]] == ["2019-01-01", "2020-01-01"]


def test_no_lsid_is_invented_for_another_taxonomy(tmp_path):
    c = cube.build([{**rec(), "source": "GBIF", "taxonomy": "COL"}])
    ds = xr.open_zarr(write(tmp_path / "x", c) / "cube.zarr", group="counts/10")
    assert "taxon_lsid" not in ds and "taxon_name" in ds.coords


def test_text_identifiers_and_missing_names_survive(tmp_path):
    c = cube.build([rec(taxon="4CGXP"), {**rec(taxon="B"), "taxon_name": None}])
    back = cube_files.read(write(tmp_path / "x", c) / "cube.zarr")
    assert back.taxa == {"4CGXP": "taxon 4CGXP", "B": None}
    pd.testing.assert_frame_equal(back.table, c.table, check_dtype=False)


def test_the_counts_can_be_sampled_like_any_other_source(tmp_path):
    from healpix_connector import sample

    c = made()
    src = sample.open_source(write(tmp_path / "x", c) / "cube.zarr", "records_total", group="counts/10")
    d = c.at_level(10)
    assert src.level == 10 and np.nansum(src.lookup("records_total", d["cell"].unique())) == c.n_records


def test_checksums_list_every_file(tmp_path):
    folder = write(tmp_path / "x")
    lines = dict(reversed(x.split("  ")) for x in (folder / "checksums.txt").read_text().splitlines())
    files = {p.relative_to(folder).as_posix(): p for p in folder.rglob("*") if p.is_file()}
    assert set(lines) == set(files) - {"checksums.txt"}
    assert all(hashlib.sha256(files[k].read_bytes()).hexdigest() == v for k, v in lines.items())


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
        if e["@type"] == "File" and e["@id"] != "checksums.txt":
            assert e["sha256"] == hashlib.sha256((folder / e["@id"]).read_bytes()).hexdigest()
    listed = {p["@id"].rstrip("/") for p in by_id["./"]["hasPart"]} | {"ro-crate-metadata.json"}
    assert listed == {p.name for p in folder.iterdir()}


def test_the_publisher_is_an_organisation_and_the_creators_affiliation(tmp_path):
    folder = write(tmp_path / "x", publisher={"name": "An Institute", "url": "https://ror.org/000"})
    by_id = {e["@id"]: e for e in json.loads((folder / "ro-crate-metadata.json").read_text())["@graph"]}
    assert by_id["https://ror.org/000"]["@type"] == "Organization"
    assert by_id["./"]["publisher"] == {"@id": "https://ror.org/000"}
    assert by_id["https://orcid.org/0000-0000-0000-0000"]["affiliation"] == {"@id": "https://ror.org/000"}


def test_the_stac_item_matches_the_files(tmp_path):
    folder = write(tmp_path / "x", base_url="https://data.example.org/demo/")
    item = json.loads((folder / "item.json").read_text())
    p = item["properties"]
    assert (p["license"], p["datetime"], p["start_datetime"][:4], p["end_datetime"][:4]) == (
        "CC-BY-NC-4.0", None, "2019", "2021")
    assert sum(link["rel"] == "derived_from" for link in item["links"]) == 2
    assert item["assets"]["cube"]["href"] == "https://data.example.org/demo/cube.zarr"
    assert item["assets"]["map"]["href"] == "https://data.example.org/demo/cube.zarr/counts/10"
    assert {"records", "taxa_total"} <= {b["name"] for b in item["assets"]["map"]["raster:bands"]}
    listed = item["assets"]["datasets"]
    data = (folder / "datasets.csv").read_bytes()
    assert listed["file:size"] == len(data)
    assert listed["file:checksum"] == "1220" + hashlib.sha256(data).hexdigest()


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


def test_records_older_than_1678_can_be_saved_and_opened(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cftime", None)  # it is optional, and hides the problem when present
    folder = write(tmp_path / "x", cube.build([rec(date="1602-05-01"), rec()]))
    assert "CFDatetimeCoder" in (folder / "README.md").read_text()
    assert open_source(folder / "cube.zarr", "records_total", group="counts/10") is not None
    ds = xr.open_zarr(folder / "cube.zarr", group="counts/10",
                      decode_times=xr.coders.CFDatetimeCoder(time_unit="s"))
    assert (ds["year"].values[0], ds["year"].values[-1]) == (1602, 2019)
    assert [str(t)[:10] for t in ds["time_bnds"].values[0]] == ["1602-01-01", "1603-01-01"]
    assert int(ds["records"].isel(time=0).sum()) == 1


def test_many_taxa_do_not_make_many_files(tmp_path, monkeypatch):
    c = cube.build([rec(taxon=k, date=f"{2000 + k % 3}") for k in range(40)])
    monkeypatch.setattr(cube_files, "_SHARD_BYTES", 4 * 3 * 7)  # seven taxa of 3 years x 1 cell per file
    store = write(tmp_path / "x", c) / "cube.zarr"
    assert len([p for p in (store / "counts/10/records/c").rglob("*") if p.is_file()]) == 6
    ds = xr.open_zarr(store, group="counts/10")
    assert ds["records"].encoding["chunks"][0] == 1
    assert (ds["records"].sum(("time", "cells")) == 1).all()
    assert [int(ds["records"][k, k % 3, 0]) for k in range(40)] == [1] * 40


def test_longitudes_in_the_files_run_from_minus_180_to_180(tmp_path):
    pq = pytest.importorskip("pyarrow.parquet")
    c = cube.build([rec(lon=-10.0), rec(lon=3.0), rec(lon=-179.5)])
    folder = write(tmp_path / "x", c, geoparquet=True)
    geo = json.loads(pq.read_table(folder / "counts.parquet").schema.metadata[b"geo"])
    for box in (geo["columns"]["geometry"]["bbox"], json.loads((folder / "item.json").read_text())["bbox"]):
        assert [round(v, 6) for v in box] == [-179.5, 50.0, 3.0, 50.0]
