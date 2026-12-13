"""Fetch the daily series behind the evaluation questions, once, into cache/series/ (not committed).

18 point series of three years each: eight towns from both sources for 2021-2023, and Lodwar from
both sources for 2018-2020. Run from the repo root:  python -m scripts.fetch_series
"""

from __future__ import annotations

import time

from bench.places import PLACES, SERIES, series_path
from climate_mcp.data import SOURCES, toolkit_fetcher


def main() -> None:
    for place, source, d0, d1 in SERIES:
        path = series_path(place, source, d0)
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        t = time.perf_counter()
        for attempt in range(3):
            try:
                df = toolkit_fetcher(source, *PLACES[place], d0, d1)
                break
            except Exception as exc:
                print(f"{place} {source}: {type(exc).__name__}: {exc}", flush=True)
                if attempt == 2:
                    raise
                time.sleep(10 * (attempt + 1))
        df = df[[v for v in SOURCES[source]["variables"] if v in df.columns]]
        df.round(4).to_csv(path, index_label="date")
        print(f"{place} {source} {d0}..{d1}: {len(df)} days, {int(df.isna().sum().sum())} missing values, "
              f"{time.perf_counter() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
