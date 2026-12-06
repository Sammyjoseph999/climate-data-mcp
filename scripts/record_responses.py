"""Record small live responses from each source for the replay integration test.

Fetches March-May 2022 (the long rains) at Lodwar, Kenya, through the same data layer the
server uses, and writes one CSV per source to tests/fixtures/. Run from the repo root:
    python scripts/record_responses.py
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

from climate_mcp.data import SOURCES, toolkit_fetcher

LAT, LON = 3.12, 35.60
START, END = date(2022, 3, 1), date(2022, 5, 31)
OUT = Path(__file__).resolve().parents[1] / "tests" / "fixtures"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        df = toolkit_fetcher(source, LAT, LON, START, END)
        df = df[[v for v in SOURCES[source]["variables"] if v in df.columns]]
        path = OUT / f"{source}_lodwar_2022_mam.csv"
        df.round(4).to_csv(path, index_label="date")
        print(f"{source}: {len(df)} rows, columns {list(df.columns)} -> {path.name}")


if __name__ == "__main__":
    main()
