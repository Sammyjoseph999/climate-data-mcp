# climate-data-mcp

An MCP server that lets a language model ask for point climate data (rainfall, dry spells, hot days, source comparisons) instead of guessing it. It is built on the [climate-toolkit](https://pypi.org/project/climate-toolkit/) package from PyPI.

**Question for part B:** does a small local model answer numeric climate questions more accurately with these tools than without them, and how close does it get to a fixed scripted pipeline?

**Status:** part A (the server) is done and tested with a stubbed data layer. No live data has been fetched yet, so there are no results below. Part B (the evaluation) is tracked in issue #2.

## Tools

| Tool | What it returns |
|---|---|
| `list_sources` | Sources, variables, first date, resolution, credentials and licence |
| `rainfall_summary` | Total mm, wet days (>= 1 mm), wettest day, longest dry spell (days below 1 mm) with its dates |
| `monthly_rainfall` | Monthly rainfall totals (mm) |
| `heat_summary` | Days with maximum temperature above a threshold (default 35 °C), longest hot spell, mean daily maximum, hottest day |
| `compare_sources` | Per-source mean, total and missing days for one variable, and the correlation of daily values |

Every tool takes a source, a point (decimal degrees) and an inclusive date range (YYYY-MM-DD).

## Guard rails

- **Input checks** with messages a model can act on: unknown source or variable, coordinates out of range, non-ISO dates, end before start, dates before the source starts or not yet in the past, more than three years per call (the message says to split the period).
- **Size limit:** at most 1,099 days per call, so a single answer stays small.
- **Timeout:** each fetch runs in a worker thread and fails with a clear message after 120 s.
- **Caching:** coordinates are rounded to 0.01° (about 1 km) and results are cached in memory; climate-toolkit also keeps its own file cache (`cache/`, or `CLIMATE_MCP_CACHE`).
- **Missing days are reported, not filled.** A missing day never counts as a dry day.
- **No Earth Engine and no keys:** every fetch sets `allow_gee=False`.

## Data sources

| Source | Variables | From | Resolution | Licence |
|---|---|---|---|---|
| NASA POWER | precipitation, max and min temperature | 1984 | 0.5° x 0.625° | Free to use with citation; NASA asks to be told if the data are redistributed |
| CHIRPS v3 (daily) | precipitation | 1981 | 0.05° | Public domain (CC0), Climate Hazards Center |

CHIRPS is read through climate-toolkit's direct cloud route (the toolkit's `chirps_v3_daily_rnl` source), which needs Python 3.12 or later and the `cloud` extra. The toolkit's plain `chirps` source is the Earth Engine copy, which this server does not use.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.12+
pip install -r requirements.txt pytest
pytest -q                                           # no network needed
python -m climate_mcp.server                        # MCP over stdio
```

## Using it from an MCP client

Most desktop MCP clients read a JSON config with an `mcpServers` block. Point it at the venv's Python:

```json
{
  "mcpServers": {
    "climate-data": {
      "command": "/path/to/climate-data-mcp/.venv/bin/python",
      "args": ["-m", "climate_mcp.server"],
      "cwd": "/path/to/climate-data-mcp",
      "env": {"CLIMATE_MCP_CACHE": "/path/to/climate-data-mcp/cache"}
    }
  }
}
```

Then ask, for example: "How many days above 35 °C were there at Lodwar (3.12, 35.60) in 2022, according to NASA POWER?"

## Limits

- Point data only: no area averages.
- NASA POWER is a coarse reanalysis grid; it will not match a rain gauge.
- The three-year cap means long climatologies need several calls.

## Licence

MIT. See [LICENSE](LICENSE). Data stay under their own licences (table above).
