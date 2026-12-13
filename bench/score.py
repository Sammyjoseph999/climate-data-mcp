"""Reading answers, marking them, and naming what went wrong."""

from __future__ import annotations

import re

import numpy as np

NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def final_answer(reply: str) -> str | None:
    """The text after the last 'ANSWER:' (any case). A reply that is only a value counts as the answer.
    A worked sum ('72.4 + 114.7 = 187.1 mm') counts as its result."""
    reply = (reply or "").strip()
    found = re.findall(r"answer:\s*\**\s*(.+)", reply, re.I)
    text = found[-1] if found else reply if 0 < len(reply.split()) <= 3 else None
    return text.split("=")[-1].strip().strip("*`'\". ") if text else None


def to_month(text: str, year: str) -> str:
    """'2021-05', '5', 'May' and 'May 2021' all mean the same month when the question names the year."""
    m = re.fullmatch(r"(\d{4})-(\d{1,2})", text)
    if m:
        return f"{m[1]}-{int(m[2]):02d}"
    m = re.fullmatch(r"\d{1,2}", text)
    if m:
        return f"{year}-{int(text):02d}"
    names = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
    k = text[:3].lower()
    stated = re.search(r"\d{4}", text)
    return f"{stated[0] if stated else year}-{names.index(k) + 1:02d}" if k in names else text


def to_number(text: str) -> float | None:
    m = NUMBER.search((text or "").replace("−", "-"))
    return float(m.group(0).replace(",", "").rstrip(".")) if m else None


def is_unknown(text: str | None) -> bool:
    return text is not None and text.lower().startswith(("unknown", "n/a", "not available", "cannot"))


def mark(q, reply: str) -> bool:
    a = final_answer(reply)
    if a is None:
        return False
    if q.kind == "unknown" or is_unknown(a):
        return q.kind == "unknown" and is_unknown(a)
    if q.kind == "number":
        x = to_number(a)
        return x is not None and abs(x - q.gold) <= q.tolerance + 1e-9
    if q.kind == "place":
        return a.split("(")[0].strip().lower() == q.gold.lower()
    if q.kind == "month":
        return to_month(a, q.gold[:4]) == q.gold
    return a == q.gold


def named_source(q) -> str | None:
    """The one source a question names, or None if it names both or neither."""
    names = [s for s, n in (("nasa_power", "NASA POWER"), ("chirps", "CHIRPS")) if n in q.text]
    return names[0] if len(names) == 1 else None


def switched_source(q, run: dict) -> bool:
    """A value was answered, but every successful data call went to a source the question did not name."""
    a, want = final_answer(run["reply"]), named_source(q)
    used = [c["args"].get("source") for c in run["calls"] if c["error"] is None and c["tool"] != "list_sources"]
    return bool(want and a and not is_unknown(a) and used and all(u is not None and u != want for u in used))


def outcome(q, run: dict) -> str:
    """correct; abstained (said unknown to an answerable question); no_answer (no value given);
    invented (a value with no successful tool call behind it); wrong (a value after tool results)."""
    if mark(q, run["reply"]):
        return "correct"
    a = final_answer(run["reply"])
    if a is None:
        return "no_answer"
    if is_unknown(a):
        return "abstained"
    return "wrong" if any(c["error"] is None and c["tool"] != "list_sources" for c in run["calls"]) else "invented"


def bootstrap(x, n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    x = np.asarray(x, float)
    means = x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))].mean(1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def mcnemar(a, b) -> tuple[int, int, float]:
    """Questions only a got, only b got, and the exact two-sided p-value."""
    from math import comb
    only_a, only_b = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    n = only_a + only_b
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(only_a, only_b) + 1)) / 2 ** n) if n else 1.0
    return only_a, only_b, p
