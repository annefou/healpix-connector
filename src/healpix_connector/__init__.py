"""healpix-connector: existing data repositories on the HEALPix DGGS.

Library first: every operation is a plain Python function. The CLI and the MCP
server are thin layers over the same functions, and nothing requires an LLM.
"""

from importlib.metadata import PackageNotFoundError, version as _version

# Read from the installed package metadata rather than repeating the number
# here. A hardcoded copy drifts: this one said 0.2.0 for the whole of 0.3.0, so
# every result's provenance named a release that did not contain the code that
# produced it. pyproject.toml is the single source; see test_version.py.
try:
    __version__ = _version("healpix-connector")
except PackageNotFoundError:  # running from a source tree, never installed
    __version__ = "0.0.0+unknown"
