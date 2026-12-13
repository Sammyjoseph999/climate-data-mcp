"""Tests for the evaluation code. No network and no model: replies are scripted."""

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from bench import systems
from bench.llm import Reply
from bench.questions import Question, read
from bench.score import final_answer, mark, mcnemar, outcome, switched_source
from climate_mcp.data import DataLayer
from climate_mcp.server import build

ROOT = Path(__file__).resolve().parents[1]
POINT = {"source": "nasa_power", "lat": 3.12, "lon": 35.6}


def q(kind="number", gold=10.0, tol=0.0, text="How much according to NASA POWER?"):
    return Question("x", "lookup", text, kind, gold, tol)


def flat_fetcher(source, lat, lon, d0, d1):
    """1 mm every day, 36 degrees every day."""
    idx = pd.date_range(d0, d1, freq="D")
    return pd.DataFrame({"precipitation": 1.0, "max_temperature": 36.0}, index=idx)


def run(system, replies, monkeypatch, seen=None):
    from fastmcp import Client
    replies = iter(replies)

    def fake_chat(messages, tools=None, **kw):
        if seen is not None:
            seen.append(tools)
        r = next(replies)
        return Reply({"content": r}) if isinstance(r, str) else Reply({"content": ""}, tool_calls=r)
    monkeypatch.setattr(systems, "chat", fake_chat)

    async def go():
        async with Client(build(DataLayer(flat_fetcher))) as client:
            return await systems.answer(system, "question", client)
    return asyncio.run(go())


def tool_call(name, args):
    return [{"id": "1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]


@pytest.mark.parametrize("reply,expected", [
    ("The total is\nANSWER: 12.5", "12.5"), ("Answer: 12", "12"), ("ANSWER: **2021-05**.", "2021-05"),
    ("ANSWER: 1 + 2 = 3 mm", "3 mm"), ("0.75", "0.75"), ("I am not able to say what it was", None), ("", None),
])
def test_final_answer(reply, expected):
    assert final_answer(reply) == expected


def test_mark():
    assert mark(q(gold=1107.21, tol=0.3), "ANSWER: 1,107.2 mm")
    assert not mark(q(gold=-41), "ANSWER: 41")
    assert mark(q("unknown", "unknown"), "ANSWER: unknown") and mark(q("unknown", "unknown"), "ANSWER: N/A")
    assert not mark(q("unknown", "unknown"), "ANSWER: 50")
    assert mark(q("place", "Lodwar"), "ANSWER: Lodwar (3.12, 35.6)")
    for m in ("2021-05", "5", "May", "May 2021"):
        assert mark(q("month", "2021-05"), f"ANSWER: {m}")
    assert not mark(q("month", "2021-05"), "ANSWER: 2021-04")


def test_outcome_and_switched_source():
    ok = {"tool": "rainfall_summary", "args": {"source": "chirps"}, "error": None, "result": "{}"}
    assert outcome(q(), {"reply": "ANSWER: 3", "calls": []}) == "invented"
    assert outcome(q(), {"reply": "ANSWER: 3", "calls": [ok]}) == "wrong"
    assert outcome(q(), {"reply": "ANSWER: unknown", "calls": [ok]}) == "abstained"
    assert switched_source(q(), {"reply": "ANSWER: 3", "calls": [ok]})
    assert not switched_source(q(), {"reply": "ANSWER: unknown", "calls": [ok]})


def test_mcnemar():
    assert mcnemar([1, 1, 1, 0], [0, 0, 0, 0]) == (3, 0, 0.25)


def test_tools_loop_calls_the_server_and_logs_errors(monkeypatch):
    period = {"start": "2022-01-01", "end": "2022-01-31"}
    out = run("tools", [tool_call("rainfall_summary", {**POINT, **period, "source": "NASA POWER"}),
                        tool_call("rainfall_summary", {**POINT, **period}), "ANSWER: 31"], monkeypatch)
    assert [bool(c["error"]) for c in out["calls"]] == [True, False]
    assert "unknown source" in out["calls"][0]["error"] and json.loads(out["calls"][1]["result"])["total_mm"] == 31.0
    assert out["reply"] == "ANSWER: 31" and out["llm_calls"] == 3


def test_full_schemas_list_the_sources_and_plain_ones_do_not(monkeypatch):
    seen = []
    run("tools", ["ANSWER: 1"], monkeypatch, seen)
    run("tools_plain", ["ANSWER: 1"], monkeypatch, seen)
    full, plain = ({t["function"]["name"]: t["function"]["parameters"]["properties"] for t in s} for s in seen)
    assert full["rainfall_summary"]["source"]["enum"] == ["chirps", "nasa_power"]
    assert full["compare_sources"]["sources"]["items"]["enum"] == ["chirps", "nasa_power"]
    assert "enum" not in json.dumps(plain) and set(full["rainfall_summary"]) == set(plain["rainfall_summary"])


def form(metric, parts, how="none", threshold=None):
    return json.dumps({"metric": metric, "threshold": threshold, "combine": how,
                       "parts": [{"label": l, **POINT, "start": a, "end": b} for l, a, b in parts]})


@pytest.mark.parametrize("reply,expected", [
    (form("total_mm", [("a", "2022-01-01", "2022-12-31")]), 365),
    (form("total_mm", [("a", "2020-01-01", "2020-12-31"), ("b", "2021-01-01", "2021-12-31")], "difference"), 1),
    (form("hot_days", [("a", "2018-01-01", "2023-12-31")], threshold=35), 2191),         # split into two calls
    (form("months_above", [("a", "2022-01-01", "2022-12-31")], threshold=30.5), 7),
])
def test_pipeline(reply, expected, monkeypatch):
    out = run("pipeline", [reply], monkeypatch)
    assert out["error"] is None and float(final_answer(out["reply"])) == expected


@pytest.mark.parametrize("reply", ["no json", form("wettest_month", [("a", "2018-01-01", "2023-12-31")]),
                                   form("total_mm", [("a", "2022-01-01", "2022-12-31")] * 2), '{"metric": "humidity"}'])
def test_pipeline_says_unknown_when_the_form_cannot_run(reply, monkeypatch):
    out = run("pipeline", [reply], monkeypatch)
    assert out["error"] and out["reply"] == "ANSWER: unknown"


def test_every_question_has_one_run_per_system_and_every_failure_is_labelled():
    qs = {x.id: x for x in read()}
    runs = [json.loads(line) for line in (ROOT / "results" / "runs.jsonl").read_text().splitlines()]
    assert len(qs) == 42
    assert {(r["id"], r["system"]) for r in runs} == {(i, s) for i in qs for s in systems.SYSTEMS} and len(runs) == 42 * 5
    labels = pd.read_csv(ROOT / "data" / "failure_labels.csv")
    failed = {(r["system"], r["id"]) for r in runs if r["system"] in ("tools", "pipeline") and not mark(qs[r["id"]], r["reply"])}
    assert failed == set(zip(labels["system"], labels["id"]))
