"""A name the repository does not know must not turn into a search for everything."""

import pytest

from healpix_connector.connectors import gbif, obis


class Session:
    def __init__(self, payload):
        self.payload = payload

    def get(self, url, params=None, timeout=None, headers=None):
        payload = self.payload

        class Response:
            status_code, headers, ok = 200, {}, True

            def raise_for_status(self):
                pass

            def json(self):
                return payload

        return Response()


@pytest.mark.parametrize("connector, answer", [
    (obis, {"total": 0, "results": []}),
    (gbif, {"diagnostics": {"matchType": "NONE"}})])
def test_an_unknown_name_is_an_error(connector, answer):
    with pytest.raises(ValueError, match="does not know the name 'Nosuchname'"):
        connector.match_name("Nosuchname", session=Session(answer))
