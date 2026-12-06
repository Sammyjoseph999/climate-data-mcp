"""Input checks and the data layer (climate-toolkit), with caching and a timeout."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from datetime import date
from functools import lru_cache

import pandas as pd

# Sources the server offers. Only sources that need no credentials. "toolkit" is the climate-toolkit
# source name; CHIRPS goes through the toolkit's direct cloud route (Python >= 3.12 and the cloud
# extra), because its `chirps` alias is the Earth Engine copy.
SOURCES = {
    "nasa_power": {"variables": ["precipitation", "max_temperature", "min_temperature"], "from": "1984-01-01",
                   "resolution": "0.5 x 0.625 deg", "credentials": "none", "licence": "free use with citation (NASA POWER)",
                   "toolkit": "nasa_power"},
    "chirps": {"variables": ["precipitation"], "from": "1981-01-01", "resolution": "0.05 deg", "credentials": "none",
               "licence": "CC BY 4.0 (UCSB Climate Hazards Center; cite doi:10.15780/G2JQ0P)", "toolkit": "chirps_v3_daily_rnl"},
}
VARIABLES = {"precipitation", "max_temperature", "min_temperature"}
MAX_DAYS = 3 * 366 + 1
CACHE_DIR = os.environ.get("CLIMATE_MCP_CACHE", "cache")


class InputError(ValueError):
    """A request the server refuses, with a message a model can act on."""


def check(source: str, lat: float, lon: float, start: str, end: str, variable: str | None = None) -> tuple[date, date]:
    if source not in SOURCES:
        raise InputError(f"unknown source {source!r}; choose one of {sorted(SOURCES)}")
    if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
        raise InputError("latitude must be between -90 and 90 and longitude between -180 and 180 (decimal degrees)")
    try:
        d0, d1 = date.fromisoformat(start), date.fromisoformat(end)
    except ValueError:
        raise InputError("dates must be ISO format YYYY-MM-DD") from None
    if d1 < d0:
        raise InputError("end date is before start date")
    if (d1 - d0).days + 1 > MAX_DAYS:
        raise InputError(f"at most {MAX_DAYS} days per request; split longer periods into several calls")
    if d0 < date.fromisoformat(SOURCES[source]["from"]):
        raise InputError(f"{source} starts on {SOURCES[source]['from']}")
    if d1 >= date.today():
        raise InputError("end date must be in the past")
    if variable is not None and variable not in SOURCES[source]["variables"]:
        raise InputError(f"{source} offers {SOURCES[source]['variables']}, not {variable!r}")
    return d0, d1


Fetcher = Callable[[str, float, float, date, date], pd.DataFrame]


def toolkit_fetcher(source: str, lat: float, lon: float, d0: date, d1: date) -> pd.DataFrame:
    """Daily data from climate-toolkit, without Earth Engine, indexed by date."""
    import climate_toolkit as ct
    from climate_toolkit.fetch_data.source_data.sources.utils.models import ClimateVariable

    # Ask only for this source's variables: the toolkit's default set includes Earth Engine soil layers.
    variables = [getattr(ClimateVariable, v) for v in SOURCES[source]["variables"]]
    df = ct.fetch_climate_data(source=SOURCES[source]["toolkit"], location_coord=(lat, lon), variables=variables,
                               date_from=d0, date_to=d1, verbose=False, allow_gee=False, cache_dir=CACHE_DIR)
    if "date" in df.columns:
        df = df.set_index("date")
    df.index = pd.to_datetime(df.index)
    return df


class DataLayer:
    """Fetches through `fetcher`, rounds coordinates to 0.01 deg for caching, enforces a timeout."""

    def __init__(self, fetcher: Fetcher = toolkit_fetcher, timeout: float = 120.0, cache_size: int = 128):
        self.fetcher, self.timeout = fetcher, timeout
        self._cached = lru_cache(maxsize=cache_size)(self._fetch)

    def _fetch(self, source, lat, lon, d0, d1) -> pd.DataFrame:
        out: dict = {}

        def run():
            try:
                out["df"] = self.fetcher(source, lat, lon, d0, d1)
            except Exception as e:  # surfaced to the client as a clear message
                out["error"] = f"{type(e).__name__}: {e}"

        t = threading.Thread(target=run, daemon=True)
        t.start()
        t.join(self.timeout)
        if t.is_alive():
            raise TimeoutError(f"{source} did not respond within {self.timeout:.0f} s")
        if "error" in out:
            raise RuntimeError(f"{source} request failed: {out['error'][:300]}")
        return out["df"]

    def series(self, source: str, lat: float, lon: float, d0: date, d1: date, variable: str) -> pd.Series:
        df = self._cached(source, round(lat, 2), round(lon, 2), d0, d1)
        if variable not in df.columns:
            raise RuntimeError(f"{source} returned no {variable} column")
        s = df[variable]
        return s.reindex(pd.date_range(d0, d1, freq="D"))
