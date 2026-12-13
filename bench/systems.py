"""The five systems compared. All use the same local model and the same answer format.

- alone_abstain: the model without tools, told it may answer "unknown"
- alone_guess:   the model without tools, told to always give its best estimate
- tools_plain:   the model in a loop with the MCP server's tools, through a real MCP client, but with the allowed
                 values and parameter descriptions removed from the tool schemas (as in the first server version)
- tools:         the same loop with the full schemas
- pipeline:      the model fills in one form, then fixed code calls the same MCP tools and does the arithmetic
"""

from __future__ import annotations

import json
import re
import time

from .llm import LLMError, chat

FORMAT = ("Finish with one line 'ANSWER: <value>'. The value is only a plain number without units, a date as YYYY-MM-DD, "
          "a month as YYYY-MM, or a place name, whichever the question asks for.")
MAX_ROUNDS = 8


def new_run() -> dict:
    return {"reply": "", "calls": [], "prompt_tokens": 0, "completion_tokens": 0, "llm_calls": 0, "seconds": 0.0, "error": None}


def _add(run: dict, reply) -> None:
    run["prompt_tokens"] += reply.prompt_tokens
    run["completion_tokens"] += reply.completion_tokens
    run["llm_calls"] += 1


async def _call(client, run: dict, name: str, args) -> str:
    """Call an MCP tool and log it. Returns the text the model sees."""
    try:
        if isinstance(args, str):
            args = json.loads(args or "{}")
        res = await client.call_tool(name, args, raise_on_error=False)
        text, failed = "".join(c.text for c in res.content if hasattr(c, "text")), bool(res.is_error)
    except Exception as exc:   # unparsable arguments, unknown tool
        text, failed = f"{type(exc).__name__}: {exc}", True
    run["calls"].append({"tool": name, "args": args, "error": text[:300] if failed else None, "result": None if failed else text})
    return f"ERROR: {text}" if failed else text


async def alone(question: str, client, guess: bool) -> dict:
    run = new_run()
    rule = ("Always give your best numeric or factual estimate, even if you are unsure." if guess else
            "If you do not know the value, do not guess: finish with 'ANSWER: unknown'.")
    r = chat([{"role": "system", "content": f"You answer questions about climate data. {rule} {FORMAT}"},
              {"role": "user", "content": question}])
    _add(run, r)
    run["reply"] = r.text
    return run


async def alone_abstain(question, client):
    return await alone(question, client, guess=False)


async def alone_guess(question, client):
    return await alone(question, client, guess=True)


async def tool_schemas(client) -> list[dict]:
    return [{"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.input_schema}}
            for t in await client.list_tools()]


def plain(schemas: list[dict]) -> list[dict]:
    """The same schemas without allowed values and parameter descriptions."""
    def strip(x):
        if isinstance(x, dict):
            return {k: strip(v) for k, v in x.items() if k != "enum" and not (k == "description" and isinstance(v, str))}
        return x
    return [{"type": "function", "function": {**s["function"], "parameters": strip(s["function"]["parameters"])}} for s in schemas]


async def tools_plain(question: str, client) -> dict:
    return await tools(question, client, plain_schemas=True)


async def tools(question: str, client, plain_schemas: bool = False) -> dict:
    run = new_run()
    schemas = await tool_schemas(client)
    if plain_schemas:
        schemas = plain(schemas)
    messages = [{"role": "system", "content":
                 "You answer questions about climate data using the tools. Take every value from a tool result, never from memory. "
                 "Call tools as many times as needed. If a tool reports an error, fix the request if you can. "
                 f"If the tools cannot provide the value, finish with 'ANSWER: unknown'. {FORMAT}"},
                {"role": "user", "content": question}]
    for _ in range(MAX_ROUNDS):
        r = chat(messages, schemas)
        _add(run, r)
        run["reply"] = r.text
        if not r.tool_calls:
            return run
        messages.append({"role": "assistant", "content": r.text, "tool_calls": r.tool_calls})
        for c in r.tool_calls:
            out = await _call(client, run, c["function"]["name"], c["function"].get("arguments"))
            messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "name": c["function"]["name"], "content": out})
    run["error"] = "round limit"
    return run


FORM = """Turn the question into one JSON object. Output only the JSON.

{"metric": one of METRICS,
 "threshold": a number, or null when the metric does not need one,
 "parts": [{"label": place name or year, "source": "nasa_power" or "chirps", "lat": number, "lon": number, "start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}],
 "combine": one of COMBINES}

Metrics:
- total_mm, wet_days, longest_dry_spell_days, wettest_day, wettest_day_mm: rainfall over the period
- wettest_month, driest_month, month_range_mm (wettest minus driest month), months_above and months_below (how many months had more or less rain than a threshold in mm): from monthly rainfall totals
- hot_days (how many days had a maximum temperature above a threshold in °C), hottest_day_c, mean_tmax_c: from daily maximum temperature (nasa_power only)
- daily_correlation: needs two parts with different sources
- unsupported: the question needs anything else (other variables, chirps temperature, the future, or years before the source starts)

Combine:
- none: one part
- difference: first part minus second part (for "how much more in A than in B", list A first)
- percent_change: 100 * (first - second) / second
- percent_share: 100 * first / second
- sum, mean: over all parts
- largest_label, smallest_label: the label of the part with the largest or smallest value

Sources start in 1984 (nasa_power) and 1981 (chirps). List one part per place, year or source being compared."""
METRICS = {"total_mm": "rainfall_summary", "wet_days": "rainfall_summary", "longest_dry_spell_days": "rainfall_summary",
           "wettest_day": "rainfall_summary", "wettest_day_mm": "rainfall_summary", "wettest_month": "monthly_rainfall",
           "driest_month": "monthly_rainfall",
           "months_above": "monthly_rainfall", "months_below": "monthly_rainfall", "month_range_mm": "monthly_rainfall",
           "hot_days": "heat_summary", "hottest_day_c": "heat_summary", "mean_tmax_c": "heat_summary"}
ADDITIVE = {"total_mm", "wet_days", "hot_days"}
MAX_YEARS = 3


class FormError(ValueError):
    """The form cannot be executed."""


def parse_form(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise FormError("no JSON in the reply")
    try:
        form = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise FormError(f"invalid JSON: {exc}") from None
    if form.get("metric") not in {*METRICS, "daily_correlation", "unsupported"}:
        raise FormError(f"unknown metric {form.get('metric')!r}")
    if form["metric"] != "unsupported" and not form.get("parts"):
        raise FormError("no parts")
    return form


def split_years(start: str, end: str) -> list[tuple[str, str]]:
    """Cut a period into pieces of at most three calendar years, the server's limit."""
    y0, y1, out = int(start[:4]), int(end[:4]), []
    for y in range(y0, y1 + 1, MAX_YEARS):
        last = min(y + MAX_YEARS - 1, y1)
        out.append((start if y == y0 else f"{y}-01-01", end if last == y1 else f"{last}-12-31"))
    return out


def combine(values: list, labels: list, how: str):
    if how in (None, "none"):
        if len(values) != 1:
            raise FormError("several parts but no way to combine them")
        return values[0]
    if how in ("sum", "mean"):
        return sum(values) / (len(values) if how == "mean" else 1)
    if how in ("largest_label", "smallest_label"):
        return labels[values.index((max if how == "largest_label" else min)(values))]
    if len(values) != 2:
        raise FormError(f"{how} needs two parts")
    a, b = values
    if how == "difference":
        return a - b
    if how == "percent_change":
        return 100 * (a - b) / b
    if how == "percent_share":
        return 100 * a / b
    raise FormError(f"unknown combine {how!r}")


async def _part(client, run, metric, threshold, part):
    point = {k: part.get(k) for k in ("source", "lat", "lon")}
    pieces = split_years(part["start"], part["end"])
    if len(pieces) > 1 and metric not in ADDITIVE:
        raise FormError(f"{metric} cannot be added up over split periods")
    values = []
    for start, end in pieces:
        args = {**point, "start": start, "end": end}
        if metric == "hot_days":
            args["threshold_c"] = threshold
        text = await _call(client, run, METRICS[metric], args)
        if run["calls"][-1]["error"]:
            raise FormError(text)
        out = json.loads(text)
        if metric in ("wettest_month", "driest_month", "months_above", "months_below", "month_range_mm"):
            m = out["monthly_mm"]
            values.append({"wettest_month": lambda: max(m, key=m.get),
                           "driest_month": lambda: min(m, key=m.get),
                           "months_above": lambda: sum(v > threshold for v in m.values()),
                           "months_below": lambda: sum(v < threshold for v in m.values()),
                           "month_range_mm": lambda: max(m.values()) - min(m.values())}[metric]())
        else:
            values.append(out[metric])
    return values[0] if len(values) == 1 else sum(values)


async def pipeline(question: str, client) -> dict:
    run = new_run()
    r = chat([{"role": "system", "content": FORM}, {"role": "user", "content": question}])
    _add(run, r)
    run["form"] = r.text
    try:
        form = parse_form(r.text)
        metric = form["metric"]
        if metric == "unsupported":
            value = "unknown"
        elif metric == "daily_correlation":
            p = form["parts"]
            await _call(client, run, "compare_sources", {"variable": "precipitation", "lat": p[0]["lat"], "lon": p[0]["lon"],
                        "start": p[0]["start"], "end": p[0]["end"], "sources": [x["source"] for x in p]})
            if run["calls"][-1]["error"]:
                raise FormError(run["calls"][-1]["error"])
            value = next(iter(json.loads(run["calls"][-1]["result"])["daily_correlation"].values()))
        else:
            values = [await _part(client, run, metric, form.get("threshold"), p) for p in form["parts"]]
            value = combine(values, [str(p.get("label")) for p in form["parts"]], form.get("combine"))
        run["reply"] = f"ANSWER: {round(value, 3) if isinstance(value, float) else value}"
    except (FormError, KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
        run["error"] = f"{type(exc).__name__}: {exc}"[:300]
        run["reply"] = "ANSWER: unknown"
    return run


SYSTEMS = {"alone_abstain": alone_abstain, "alone_guess": alone_guess,
           "tools_plain": tools_plain, "tools": tools, "pipeline": pipeline}


async def answer(system: str, question: str, client) -> dict:
    t = time.perf_counter()
    try:
        run = await SYSTEMS[system](question, client)
    except LLMError as exc:
        run = {**new_run(), "error": f"LLMError: {exc}"[:300]}
    run["seconds"] = round(time.perf_counter() - t, 2)
    return run
