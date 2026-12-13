"""The towns and daily series used by the evaluation, and a replay layer over them."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SERIES_DIR = ROOT / "cache" / "series"

PLACES = {
    "Lodwar": (3.12, 35.60), "Nairobi": (-1.29, 36.82), "Kisumu": (-0.09, 34.77), "Mombasa": (-4.04, 39.66),
    "Garissa": (-0.45, 39.64), "Kampala": (0.35, 32.58), "Addis Ababa": (9.03, 38.74), "Dodoma": (-6.17, 35.74),
}
MAIN = (date(2021, 1, 1), date(2023, 12, 31))
EARLY = (date(2018, 1, 1), date(2020, 12, 31))
SERIES = [(p, s, *MAIN) for p in PLACES for s in ("nasa_power", "chirps")] + \
         [("Lodwar", s, *EARLY) for s in ("nasa_power", "chirps")]


def series_path(place: str, source: str, d0: date) -> Path:
    return SERIES_DIR / f"{source}_{place.lower().replace(' ', '_')}_{d0.year}.csv"


def load(place: str, source: str) -> pd.DataFrame:
    """Everything stored for one place and source, in date order."""
    parts = [pd.read_csv(series_path(p, s, d0), index_col="date", parse_dates=True)
             for p, s, d0, _ in SERIES if p == place and s == source]
    return pd.concat(parts).sort_index()


class OutsideStore(RuntimeError):
    """A request for a point or period that was never fetched."""


def stored_fetcher(source: str, lat: float, lon: float, d0: date, d1: date) -> pd.DataFrame:
    """Same interface as the live fetcher, reading the stored series, so evaluation runs make no
    live calls. A request off the stored points or dates fails, and the run log records it."""
    for place, (a, b) in PLACES.items():
        if abs(a - lat) < 0.006 and abs(b - lon) < 0.006:
            df = load(place, source)
            if df.index[0].date() <= d0 and d1 <= df.index[-1].date():
                return df.loc[str(d0):str(d1)]
            raise OutsideStore(f"no data held for {d0} to {d1} at this point")
    raise OutsideStore(f"no data held for latitude {lat}, longitude {lon}")
