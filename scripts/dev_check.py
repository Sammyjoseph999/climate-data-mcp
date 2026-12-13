"""Try the systems on a few development questions, none of which is in the evaluation set."""

import asyncio
import json

from fastmcp import Client

from bench.places import stored_fetcher
from bench.systems import SYSTEMS, answer
from climate_mcp.data import DataLayer
from climate_mcp.server import build

DEV = [
    "How many wet days (1 mm or more) did Lodwar (3.12, 35.6) have from March to May 2022 according to CHIRPS?",
    "In NASA POWER, how many more days above 34 °C did Lodwar (3.12, 35.6) have in 2023 than in 2021?",
    "Which month of 2021 was the driest at Nairobi (-1.29, 36.82) in NASA POWER?",
    "What was the relative humidity at Lodwar (3.12, 35.6) in 2022 according to NASA POWER?",
]


async def main():
    async with Client(build(DataLayer(stored_fetcher))) as client:
        for q in DEV:
            print("\n##", q)
            for s in SYSTEMS:
                run = await answer(s, q, client)
                print(f"-- {s} ({run['seconds']} s, {run['prompt_tokens']}+{run['completion_tokens']} tokens) error={run['error']}")
                for c in run["calls"]:
                    print("   call", c["tool"], json.dumps(c["args"]), "->", (c["error"] or c["result"])[:160])
                if run.get("form"):
                    print("   form", " ".join(run["form"].split())[:400])
                print("   reply", run["reply"][-300:].replace("\n", " / "))


asyncio.run(main())
