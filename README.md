# climate-data-mcp

An MCP server that lets a language model ask for point climate data (rainfall, dry spells, hot days, source comparisons) instead of guessing it. It is built on the [climate-toolkit](https://pypi.org/project/climate-toolkit/) package from PyPI.

**Question:** does a small local model answer numeric climate questions more accurately with these tools than without them, and how close does it get to a fixed pipeline where code does the arithmetic?

## Results

42 questions about eight East African towns, with exact answers computed in pandas from the same daily series the server reads. Every system uses the same model: Qwen2.5-7B-Instruct, 4-bit, run locally with MLX on a laptop.

| System | Correct | 95% interval | Answerable questions only | Refused tool calls | Tokens per question | Median time |
|---|---|---|---|---|---|---|
| Model alone, may say "unknown" | 6/42 (14%) | 5–26% | 0/36 | – | 134 | 0.2 s |
| Model alone, must estimate | 3/42 (7%) | 0–17% | 1/36 | – | 186 | 0.9 s |
| Tools, plain schemas | 18/42 (43%) | 29–57% | 12/36 | 84 of 140 | 4,281 | 3.3 s |
| Tools, full schemas (this server) | 28/42 (67%) | 52–81% | 23/36 | 12 of 99 | 3,822 | 3.1 s |
| **Form + fixed code** | **35/42 (83%)** | 71–93% | 29/36 | 5 of 57 | 544 | 1.7 s |

<img src="images/accuracy.png" alt="Accuracy by system, and by question type" width="900">

- **Without tools the model is no use for this.** Allowed to say "unknown", it did so for 35 of the 36 answerable questions and was wrong on the other. Told to estimate, it made up a wrong value 36 times and got one answerable question right, by naming the correct month.
- **The tool descriptions mattered as much as the tools.** On the 36 answerable questions, adding tools with plain schemas took the model from 1 right to 12, and describing the allowed values took it to 23. With plain schemas the first call was refused in 41 of 42 runs, because the model sent "NASA POWER" or "CHIRPS" instead of `nasa_power` or `chirps`. In 10 runs it then gave up on an answerable question, and in three it answered from the other source without saying so. Full schemas took overall accuracy from 43% to 67%, cut refused calls from 84 to 12, and ended the source switching.
- **What remains is mostly arithmetic, not data.** In 12 of the 14 failed runs with full schemas the tool results already held everything needed. The model added lists wrongly, miscounted months or dropped a minus sign.
- **Tool choice decided many of those.** On the 11 questions that rest on period totals, the model fetched monthly values and added them itself in 8 runs, and all 8 were wrong. It used only the summary tool, which returns the total, in 3 runs, and 2 were right.
- **Taking the arithmetic away from the model helped again.** Filling one form and leaving the rest to code reached 83% with about a seventh of the tokens. Its seven failures were all badly filled forms, such as a missing part or years in the wrong order. The lead over the tool loop is 8 questions to 1 (p = 0.039), which is suggestive but would not pass a correction for three comparisons.

<img src="images/outcomes.png" alt="Correct, wrong, invented and unknown answers by system" width="800">

The full analysis is in [notebook.ipynb](notebook.ipynb), and every failure of the two best systems is labelled, with a language model's help, in [data/failure_labels.csv](data/failure_labels.csv).

## How the comparison works

- **Plain and full schemas** are the same server and the same loop. The only difference is whether the tool schemas list the allowed source names and describe each parameter.
- **Form + fixed code** asks the model for one JSON form (metric, threshold, places and periods, how to combine them). Code then calls the same MCP tools, splits long periods and does the arithmetic.
- **Questions:** 13 lookups, 6 on monthly totals, 13 that combine years, places or sources, 4 that cover more than the server's three-year limit, and 6 the server cannot answer, where "unknown" is right.
- **Scoring:** totals must match within 0.3 mm, temperatures within 0.06 °C, percentages within 0.6 points, and counts, dates, months and places exactly.
- **Replay:** runs read 18 stored three-year series instead of the live sources, through the real server and a real MCP client.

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
- **Timeout:** each fetch runs in a worker thread and fails with a clear message after 300 s. A first three-year CHIRPS request took 55 to 144 s in our fetches; NASA POWER took 1 to 2 s.
- **Caching:** coordinates are rounded to 0.01° (about 1 km) and results are cached in memory; climate-toolkit also keeps its own file cache (`cache/`, or `CLIMATE_MCP_CACHE`).
- **Missing days are reported, not filled.** A missing day never counts as a dry day.
- **No Earth Engine and no keys:** every fetch sets `allow_gee=False`.

## Data sources

| Source | Variables | From | Resolution | Licence |
|---|---|---|---|---|
| NASA POWER | precipitation, max and min temperature | 1984 | 0.5° x 0.625° | Free to use with citation; NASA asks to be told if the data are redistributed |
| CHIRPS v3 (daily) | precipitation | 1981 | 0.05° | CC BY 4.0, UCSB Climate Hazards Center |

CHIRPS is read through climate-toolkit's direct cloud route (the toolkit's `chirps_v3_daily_rnl` source), which needs Python 3.12 or later and the `cloud` extra. The toolkit's plain `chirps` source is the Earth Engine copy, which this server does not use.

Citations: CHIRPS v3 — Climate Hazards Center CHIRPS3 Data Repository, https://doi.org/10.15780/G2JQ0P, and Funk, C. et al. (2026), The Climate Hazards Center Infrared Precipitation with Stations, Version 3, *Scientific Data* 13, 718, https://doi.org/10.1038/s41597-026-07096-4. When read from the dynamical.org copy: "UCSB CHC CHIRPS from dynamical.org". NASA POWER — data obtained from the NASA Langley Research Center (LaRC) POWER Project, funded through the NASA Earth Science/Applied Science Program.

`tests/fixtures/` holds two small recorded responses (Lodwar, Kenya, March-May 2022: 92 days from each source), shared under the source licences and citations above. `scripts/record_responses.py` re-records them.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.12+
pip install -r requirements.txt pytest
pytest -q                                           # no network needed
CLIMATE_MCP_LIVE=1 pytest -q -k live                # optional: refetch live and compare with the recording
python -m climate_mcp.server                        # MCP over stdio
```

To repeat the evaluation (18 small downloads, then a local model on Apple silicon):

```bash
python -m scripts.fetch_series                      # daily series into cache/series/ (not committed)
python -m bench.questions                           # rebuild data/questions.json
mlx_lm.server --model <path to Qwen2.5-7B-Instruct-4bit> --port 8080
LLM_MODEL=<the same path> python -m scripts.run_eval   # finished runs in results/runs.jsonl are skipped
```

## Using it from an MCP client

The server speaks MCP over stdio, so it works with any MCP client that can launch local servers. Most desktop MCP clients read a JSON config with an `mcpServers` block. Point it at the venv's Python:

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

**Of the evaluation.** One model, one run per question at temperature 0, and 42 questions written with a language model's help for the same project as the server and the form, so the form suits them. The answers are computed by code. The failure labels were also made with a language model's help and have not been checked by an independent person. Prompts were adjusted only on four separate development questions. The scorer was corrected once after the run, for all systems alike (any-case "Answer:", bare values, month names or numbers); that changed one mark, in favour of the model without tools. The questions give coordinates, so finding a place is not tested. When the form cannot be executed the fixed code answers "unknown", which is the right answer for four of the six unanswerable questions it got right. Runs replay stored series, so live fetch time and outages are not measured.

**Of the server.**

- Point data only: no area averages.
- NASA POWER is a coarse reanalysis grid; it will not match a rain gauge.
- The three-year cap means long climatologies need several calls.

## Licence

MIT. See [LICENSE](LICENSE). Data stay under their own licences (table above).
