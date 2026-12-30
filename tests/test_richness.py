"""Species per cell: what counts as a species, and the correction for effort."""

import numpy as np
import pytest

pd = pytest.importorskip("pandas")
pytest.importorskip("rasterio")

from healpix_connector import cube
from healpix_connector.richness import expected_species, richness, species_name


@pytest.mark.parametrize("name, species", [
    ("Phocoena phocoena", "Phocoena phocoena"), ("Phocoena phocoena relicta", "Phocoena phocoena"),
    ("Calopteryx splendens (Harris, 1780)", "Calopteryx splendens"), ("Lutra lutra Linnaeus, 1758", "Lutra lutra"),
    ("Macoma (Limecola) balthica", "Macoma balthica"), ("Aster novae-angliae L.", "Aster novae-angliae"),
    ("Delphinidae", None), ("Cetacea", None), ("Mesoplodon sp.", None), ("Mesoplodon spp.", None),
    ("Tursiops cf. truncatus", None), ("Stenella Gray, 1866", None), ("Beroe von Someone, 1800", None),
    ("", None), (None, None)])
def test_what_is_a_species(name, species):
    assert species_name(name) == species


def test_expected_species_known_cases():
    # one species: always one. A sample of one record: always one species.
    assert expected_species([[80, 0]], 50) == pytest.approx([1])
    assert expected_species([[10, 20, 30]], 1) == pytest.approx([1])
    # the whole of the records: every species
    assert expected_species([[10, 20, 20]], 50) == pytest.approx([3])
    # two of {A, A, B}: AA once and AB twice, so (1 + 2 + 2) / 3
    assert expected_species([[2, 1]], 2) == pytest.approx([5 / 3])


def test_expected_species_matches_drawing_records():
    counts = np.array([500, 120, 30, 9, 4, 1, 1])
    rng = np.random.default_rng(0)
    drawn = rng.multivariate_hypergeometric(counts, 50, size=40_000)
    assert expected_species(counts, 50)[0] == pytest.approx((drawn > 0).sum(axis=1).mean(), abs=0.02)


def test_too_few_records_is_not_a_number():
    out = expected_species([[49, 0], [49, 1]], 50)
    assert np.isnan(out[0]) and out[1] == pytest.approx(2)


def test_impossible_counts_are_refused():
    with pytest.raises(ValueError):
        expected_species([[1.5, 2]], 1)
    with pytest.raises(ValueError):
        expected_species([[-1, 2]], 1)
    with pytest.raises(ValueError):
        expected_species([[1, 2]], 0)


def test_large_counts_stay_exact():
    # the ratio of two huge numbers: B is in 1 of 1,000,000 records
    assert expected_species([[999_999, 1]], 50) == pytest.approx([1 + 50 / 1_000_000], abs=1e-7)


def rec(name, taxon, lon=-8.0, lat=50.0):
    return {"source": "OBIS", "taxonomy": "WoRMS", "taxonomy_key": None, "taxon_id": taxon, "taxon_name": name,
            "eventDate": "2019-05-01", "decimalLongitude": lon, "decimalLatitude": lat,
            "coordinateUncertaintyInMeters": None}


def test_richness_per_cell():
    c = cube.build([rec("Phocoena phocoena", 1), rec("Phocoena phocoena relicta", 2), rec("Cetacea", 3),
                    rec("Delphinus delphis", 4), rec("Cetacea", 3, lon=0.0)])
    r = richness(c, 6, sample=2)
    assert len(r) == 1  # the second cell has nothing identified to species
    assert (r["records"][0], r["species"][0]) == (3, 2)
    assert r["expected"][0] == pytest.approx(5 / 3)
    assert np.isnan(richness(c, 6)["expected"][0])


def test_nothing_identified_to_species():
    r = richness(cube.build([rec("Cetacea", 3)]), 6)
    assert len(r) == 0 and list(r.columns) == ["cell", "records", "species", "expected"]
