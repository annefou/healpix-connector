"""The version must be stated once, and everything must agree with it.

It was stated three times until 0.3.0: pyproject.toml, CITATION.cff, and a
hardcoded __version__. The release bumped the first two, so for the whole of
0.3.0 every result's provenance read "healpix-connector 0.2.0" -- naming a
release that did not contain the code that produced the number. These tests
exist so that cannot happen silently again.
"""

import pathlib
import re

import healpix_connector

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version = "([^"]+)"', text, re.M)
    assert m, "pyproject.toml states no version"
    return m.group(1)


def test_runtime_version_matches_pyproject():
    assert healpix_connector.__version__ == _pyproject_version()


def test_citation_version_matches_pyproject():
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    m = re.search(r'^version: "([^"]+)"', text, re.M)
    assert m, "CITATION.cff states no version"
    assert m.group(1) == _pyproject_version()


def test_citation_has_a_version_doi_for_this_release():
    """A release is only citable once Zenodo's DOI for it is recorded.

    Zenodo mints the DOI when the release is made, so between the version bump and
    that moment the file must say, for this very version, that it is pending.
    """
    text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    v = _pyproject_version()
    assert f"Version DOI (v{v})" in text or f"Version DOI pending (v{v})" in text


def test_every_producer_of_provenance_uses_the_one_version():
    """What a result claims it was produced by must be what produced it.

    Each of these writes `producer: healpix-connector <version>` into a
    provenance dict. They must all be reading the same symbol, not their own
    copy of the number.
    """
    from healpix_connector import sample
    from healpix_connector.connectors import dwca, gbif, obis

    for mod in (obis, gbif, dwca, sample):
        assert mod.__version__ == healpix_connector.__version__, mod.__name__
