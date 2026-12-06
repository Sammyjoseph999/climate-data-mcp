import asyncio
from datetime import date

import numpy as np
import pandas as pd
import pytest

from climate_mcp import indices
from climate_mcp.data import DataLayer, InputError, check


def series(values, start="2023-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"), dtype=float)


def test_rainfall_summary_counts_dry_spells_and_wet_days():
    s = series([5, 0, 0, 0.5, 0, 2, np.nan, 0, 12])
    r = indices.rainfall_summary(s)
    assert r["total_mm"] == 19.5 and r["wet_days"] == 3 and r["missing_days"] == 1
    assert r["longest_dry_spell_days"] == 4 and r["dry_spell_start"] == "2023-01-02"
    assert r["wettest_day"] == "2023-01-09"


def test_heat_summary():
    r = indices.heat_summary(series([30, 36, 37, 34, 38, 39, 40, np.nan]), 35)
    assert r["hot_days"] == 5 and r["longest_hot_spell_days"] == 3 and r["hot_spell_start"] == "2023-01-05"
    assert r["hottest_day_c"] == 40.0


def test_monthly_and_compare():
    s = series(np.ones(40))
    assert indices.monthly_totals(s) == {"2023-01": 31.0, "2023-02": 9.0}
    c = indices.compare({"a": s, "b": s * 2})
    assert c["per_source"]["b"]["sum"] == 80.0 and c["daily_correlation"]["a vs b"] != c["daily_correlation"].get("x")


@pytest.mark.parametrize("args,msg", [
    (("nope", 0, 0, "2020-01-01", "2020-01-02"), "unknown source"),
    (("chirps", 95, 0, "2020-01-01", "2020-01-02"), "latitude"),
    (("chirps", 0, 0, "2020/01/01", "2020-01-02"), "ISO"),
    (("chirps", 0, 0, "2020-02-01", "2020-01-01"), "before start"),
    (("chirps", 0, 0, "2010-01-01", "2020-01-01"), "at most"),
    (("chirps", 0, 0, "1970-01-01", "1970-01-02"), "starts on"),
])
def test_check_rejects_bad_input(args, msg):
    with pytest.raises(InputError, match=msg):
        check(*args)


def test_check_rejects_unavailable_variable():
    with pytest.raises(InputError, match="offers"):
        check("chirps", 0, 0, "2020-01-01", "2020-01-31", "max_temperature")


def fake_fetcher(calls):
    def fetch(source, lat, lon, d0, d1):
        calls.append((source, lat, lon))
        idx = pd.date_range(d0, d1, freq="D")
        return pd.DataFrame({"precipitation": np.arange(len(idx), dtype=float) % 3,
                             "max_temperature": 30 + np.arange(len(idx)) % 8}, index=idx)
    return fetch


def test_data_layer_caches_and_reindexes():
    calls = []
    layer = DataLayer(fake_fetcher(calls))
    s1 = layer.series("nasa_power", -1.2861, 36.8172, date(2023, 1, 1), date(2023, 1, 10), "precipitation")
    layer.series("nasa_power", -1.2859, 36.8168, date(2023, 1, 1), date(2023, 1, 10), "precipitation")
    assert len(calls) == 1 and len(s1) == 10


def test_data_layer_timeout():
    import time
    layer = DataLayer(lambda *a: time.sleep(2), timeout=0.2)
    with pytest.raises(TimeoutError):
        layer.series("chirps", 0, 0, date(2023, 1, 1), date(2023, 1, 2), "precipitation")


def test_server_tools_end_to_end_with_a_stub():
    from fastmcp import Client
    from climate_mcp.server import build

    server = build(DataLayer(fake_fetcher([])))

    async def go():
        async with Client(server) as client:
            names = {t.name for t in await client.list_tools()}
            ok = await client.call_tool("heat_summary", {"source": "nasa_power", "lat": -1.29, "lon": 36.82,
                                                         "start": "2023-01-01", "end": "2023-01-16", "threshold_c": 35})
            bad = await client.call_tool("rainfall_summary", {"source": "nope", "lat": 0, "lon": 0,
                                                              "start": "2023-01-01", "end": "2023-01-02"},
                                         raise_on_error=False)
            return names, ok, bad
    names, ok, bad = asyncio.run(go())
    assert {"list_sources", "rainfall_summary", "monthly_rainfall", "heat_summary", "compare_sources"} <= names
    assert ok.data["hot_days"] == 4
    assert bad.is_error and "unknown source" in bad.content[0].text


def test_toolkit_fetcher_asks_for_source_variables_without_earth_engine(monkeypatch):
    import climate_toolkit as ct
    from climate_mcp.data import toolkit_fetcher

    seen = {}

    def fake(**kw):
        seen.update(kw)
        return pd.DataFrame({"date": ["2023-01-01", "2023-01-02"], "precipitation": [1.0, 0.0]})

    monkeypatch.setattr(ct, "fetch_climate_data", fake)
    df = toolkit_fetcher("chirps", -1.29, 36.82, date(2023, 1, 1), date(2023, 1, 2))
    assert seen["source"] == "chirps_v3_daily_rnl" and seen["allow_gee"] is False
    assert [v.name for v in seen["variables"]] == ["precipitation"]
    assert isinstance(df.index, pd.DatetimeIndex) and list(df["precipitation"]) == [1.0, 0.0]


def test_data_layer_reports_source_errors_and_missing_columns():
    def broken(*a):
        raise ConnectionError("host unreachable")
    with pytest.raises(RuntimeError, match="nasa_power request failed: ConnectionError"):
        DataLayer(broken).series("nasa_power", 0, 0, date(2023, 1, 1), date(2023, 1, 2), "precipitation")
    layer = DataLayer(fake_fetcher([]))
    with pytest.raises(RuntimeError, match="no min_temperature column"):
        layer.series("nasa_power", 0, 0, date(2023, 1, 1), date(2023, 1, 2), "min_temperature")


def test_nasa_power_window_and_future_dates():
    with pytest.raises(InputError, match="nasa_power starts on 1984-01-01"):
        check("nasa_power", 0, 0, "1983-12-01", "1984-01-05")
    from datetime import timedelta
    today = date.today()
    with pytest.raises(InputError, match="past"):
        check("nasa_power", 0, 0, str(today - timedelta(days=10)), str(today))
