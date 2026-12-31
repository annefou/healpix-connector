"""The dataset kept with the tutorials: readable, credited, and averages only."""
from pathlib import Path

import numpy as np
import pytest

EXTRACT = Path(__file__).parent.parent / "notebooks/extracts/climate-dt-sea-temperature.zarr"


def test_climate_dt_extract_holds_only_long_averages_and_its_credit():
    pytest.importorskip("zarr")
    from healpix_connector.sample import open_source

    src = open_source(EXTRACT, "sea_temperature")
    # DestinE terms: nothing from which the original could be recovered
    years = (src.time_bounds[:, 1] - src.time_bounds[:, 0]) / np.timedelta64(365, "D")
    assert src.time_bounds.shape == (2, 2) and years.min() >= 10
    assert set(src.dataset.data_vars) == {"sea_temperature", "copied_by_number", "monthly_mean", "crs", "time_bnds"}
    assert src.dataset["monthly_mean"].dims == ("time", "month")
    assert "European Commission" in src.dataset.attrs["credit"]
    warmer = src.lookup("sea_temperature", src.cell_ids, steps=1) - src.lookup("sea_temperature", src.cell_ids, steps=0)
    assert warmer.mean() == pytest.approx(0.91, abs=0.02)
