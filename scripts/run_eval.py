"""Run the systems on the questions and write results/runs.jsonl (finished runs are skipped).

Needs the stored series (python -m scripts.fetch_series) and a local model:
    mlx_lm.server --model <path to Qwen2.5-7B-Instruct-4bit> --port 8080
    LLM_MODEL=<the same path> python -m scripts.run_eval
"""

from __future__ import annotations

import argparse
import asyncio
import json

from fastmcp import Client

from bench.places import ROOT, stored_fetcher
from bench.questions import read
from bench.score import final_answer, outcome
from bench.systems import SYSTEMS, answer
from climate_mcp.data import DataLayer
from climate_mcp.server import build

OUT = ROOT / "results" / "runs.jsonl"


async def main(systems: list[str]) -> None:
    done = {(r["id"], r["system"]) for r in map(json.loads, OUT.read_text().splitlines())} if OUT.exists() else set()
    async with Client(build(DataLayer(stored_fetcher))) as client:
        for system in systems:
            for q in read():
                if (q.id, system) in done:
                    continue
                run = await answer(system, q.text, client)
                with OUT.open("a") as f:
                    f.write(json.dumps({"id": q.id, "system": system, **run}, ensure_ascii=False) + "\n")
                print(f"{system:13s} {q.id} {q.type:12s} {outcome(q, run):9s} said {final_answer(run['reply'])!s:>14} "
                      f"gold {q.gold!s:>12} calls {len(run['calls'])} {run['seconds']:.1f} s {run['error'] or ''}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--systems", nargs="+", default=list(SYSTEMS), choices=list(SYSTEMS))
    asyncio.run(main(p.parse_args().systems))
