"""Integration test: real responses recorded by scripts/record_responses.py, replayed through the
MCP server. Expected values are computed here directly with pandas, not with climate_mcp.indices.

Set CLIMATE_MCP_LIVE=1 to also fetch the same window live and compare it with the recording."""

import asyncio
import os
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from climate_mcp.data import DataLayer

FIXTURES = Path(__file__).parent / "fixtures"
POINT = {"lat": 3.12, "lon": 35.60, "start": "2022-03-01", "end": "2022-05-31"}


def recorded(source):
    return pd.read_csv(FIXTURES / f"{source}_lodwar_2022_mam.csv", index_col="date", parse_dates=True)


def replay(source, lat, lon, d0, d1):
    df = recorded(source)
    return df.loc[str(d0):str(d1)]


def call(tool, args):
    from fastmcp import Client
    from climate_mcp.server import build

    async def go():
        async with Client(build(DataLayer(replay))) as client:
            return (await client.call_tool(tool, args)).data
    return asyncio.run(go())


@pytest.mark.parametrize("source", ["nasa_power", "chirps"])
def test_rainfall_summary_matches_recording(source):
    p = recorded(source)["precipitation"]
    out = call("rainfall_summary", {"source": source, **POINT})
    assert out["days"] == 92 and out["missing_days"] == 0
    assert out["total_mm"] == round(p.sum(), 1)
    assert out["wet_days"] == int((p >= 1).sum())
    assert out["wettest_day"] == str(p.idxmax().date())
    dry = (p < 1).astype(int)
    longest = dry.groupby((dry != dry.shift()).cumsum()).sum().max()
    assert out["longest_dry_spell_days"] == longest


def test_monthly_rainfall_matches_recording():
    p = recorded("chirps")["precipitation"]
    out = call("monthly_rainfall", {"source": "chirps", **POINT})["monthly_mm"]
    assert list(out) == ["2022-03", "2022-04", "2022-05"]
    assert out["2022-04"] == round(p.loc["2022-04"].sum(), 1)
    assert abs(sum(out.values()) - p.sum()) <= 0.05 * len(out)   # each month rounded to 0.1 mm


def test_heat_summary_matches_recording():
    t = recorded("nasa_power")["max_temperature"]
    out = call("heat_summary", {"source": "nasa_power", **POINT, "threshold_c": 37})
    assert out["hot_days"] == int((t > 37).sum())
    assert out["hottest_day_c"] == round(t.max(), 1)


def test_compare_sources_matches_recording():
    a, b = recorded("nasa_power")["precipitation"], recorded("chirps")["precipitation"]
    out = call("compare_sources", {"variable": "precipitation", **POINT, "sources": ["nasa_power", "chirps"]})
    assert out["per_source"]["chirps"]["sum"] == round(b.sum(), 1)
    assert out["daily_correlation"]["nasa_power vs chirps"] == round(a.corr(b), 3)


@pytest.mark.skipif(os.environ.get("CLIMATE_MCP_LIVE") != "1", reason="live check: set CLIMATE_MCP_LIVE=1")
@pytest.mark.parametrize("source", ["nasa_power", "chirps"])
def test_live_matches_recording(source):
    from climate_mcp.data import toolkit_fetcher

    live = toolkit_fetcher(source, 3.12, 35.60, date(2022, 3, 1), date(2022, 5, 31))
    rec = recorded(source)
    pd.testing.assert_frame_equal(live[rec.columns].round(4), rec, check_freq=False, check_names=False,
                                  check_index_type=False, atol=1e-3)
