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
