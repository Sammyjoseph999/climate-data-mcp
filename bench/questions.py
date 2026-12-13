"""The evaluation questions. Every gold answer is computed here with plain pandas from the stored
daily series, not with climate_mcp.indices, so a bug in the server would show up as disagreement.

Run `python -m bench.questions` (after scripts/fetch_series.py) to rebuild data/questions.json."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

import pandas as pd

from .places import PLACES, ROOT, load

PATH = ROOT / "data" / "questions.json"
NAMES = {"nasa_power": "NASA POWER", "chirps": "CHIRPS"}
MM, COUNT, TEMP, PCT, CORR = 0.3, 0, 0.06, 0.6, 0.006   # absolute tolerances (rounding only)


@dataclass
class Question:
    id: str
    type: str        # lookup, monthly, combine, long, unanswerable
    text: str
    kind: str        # number, date, month, place, unknown
    gold: float | str
    tolerance: float = 0.0
    calls: int = 1   # tool calls a direct solution needs


def _dry_run(p: pd.Series) -> int:
    dry = (p < 1).astype(int)
    return int(dry.groupby((dry != dry.shift()).cumsum()).sum().max())


def _rain(place, source, start, end):
    return load(place, source)["precipitation"].loc[start:end]


def _tmax(place, start, end):
    return load(place, "nasa_power")["max_temperature"].loc[start:end]


def at(place: str) -> str:
    lat, lon = PLACES[place]
    return f"{place} ({lat}, {lon})"


def _months(p: pd.Series) -> pd.Series:
    m = p.resample("MS").sum()
    m.index = [f"{d:%Y-%m}" for d in m.index]
    return m


def build() -> list[Question]:
    q: list[Question] = []

    def add(type_, text, kind, gold, tol=0.0, calls=1):
        if kind == "number":
            gold = round(float(gold), 3)
        q.append(Question(f"q{len(q) + 1:02d}", type_, text, kind, gold, tol, calls))

    Y21, Y22, Y23 = (("%d-01-01" % y, "%d-12-31" % y) for y in (2021, 2022, 2023))
    nasa, chirps = "nasa_power", "chirps"

    # One call, read one field.
    add("lookup", f"How much rain in mm fell at {at('Nairobi')} in 2022 according to CHIRPS?",
        "number", _rain("Nairobi", chirps, *Y22).sum(), MM)
    add("lookup", f"According to NASA POWER, what was the total rainfall in mm at {at('Kampala')} during 2021?",
        "number", _rain("Kampala", nasa, *Y21).sum(), MM)
    add("lookup", f"Using CHIRPS, count the wet days (1 mm or more) at {at('Kisumu')} between 1 March and 31 May 2023.",
        "number", (_rain("Kisumu", chirps, "2023-03-01", "2023-05-31") >= 1).sum(), COUNT)
    add("lookup", f"In NASA POWER data, how many wet days (at least 1 mm) did {at('Addis Ababa')} have from June to September 2022?",
        "number", (_rain("Addis Ababa", nasa, "2022-06-01", "2022-09-30") >= 1).sum(), COUNT)
    add("lookup", f"What was the longest dry spell, in days below 1 mm, at {at('Garissa')} in 2021 in the CHIRPS record?",
        "number", _dry_run(_rain("Garissa", chirps, *Y21)), COUNT)
    add("lookup", f"How long was the longest run of days with under 1 mm of rain at {at('Dodoma')} in 2022, going by NASA POWER?",
        "number", _dry_run(_rain("Dodoma", nasa, *Y22)), COUNT)
    add("lookup", f"On which date did {at('Mombasa')} have its wettest day of 2023 according to CHIRPS?",
        "date", str(_rain("Mombasa", chirps, *Y23).idxmax().date()))
    add("lookup", f"Give the date of the heaviest one-day rainfall at {at('Nairobi')} in 2021 in NASA POWER.",
        "date", str(_rain("Nairobi", nasa, *Y21).idxmax().date()))
    add("lookup", f"How many millimetres fell on the wettest day of 2022 at {at('Kampala')}, according to CHIRPS?",
        "number", _rain("Kampala", chirps, *Y22).max(), 0.06)
    add("lookup", f"How many days in 2022 had a maximum temperature above 35 °C at {at('Garissa')} according to NASA POWER?",
        "number", (_tmax("Garissa", *Y22) > 35).sum(), COUNT)
    add("lookup", f"According to NASA POWER, on how many days between January and March 2023 did {at('Lodwar')} exceed 38 °C?",
        "number", (_tmax("Lodwar", "2023-01-01", "2023-03-31") > 38).sum(), COUNT)
    add("lookup", f"What was the hottest daily maximum, in °C, at {at('Mombasa')} in 2021 in NASA POWER?",
        "number", _tmax("Mombasa", *Y21).max(), TEMP)
    add("lookup", f"What was the average daily maximum temperature in °C at {at('Dodoma')} in 2023, using NASA POWER?",
        "number", _tmax("Dodoma", *Y23).mean(), TEMP)

    # Monthly totals.
    add("monthly", f"Which month of 2022 was the wettest at {at('Addis Ababa')} according to CHIRPS?",
        "month", _months(_rain("Addis Ababa", chirps, *Y22)).idxmax())
    add("monthly", f"How much rain (mm) did CHIRPS record at {at('Garissa')} in November 2023?",
        "number", _rain("Garissa", chirps, "2023-11-01", "2023-11-30").sum(), MM)
    add("monthly", f"In NASA POWER, which month of 2021 had the most rain at {at('Kisumu')}?",
        "month", _months(_rain("Kisumu", nasa, *Y21)).idxmax())
    m = _months(_rain("Nairobi", chirps, *Y23))
    add("monthly", f"How many months of 2023 had more than 100 mm of rain at {at('Nairobi')} according to CHIRPS?",
        "number", (m > 100).sum(), COUNT)
    m = _months(_rain("Kampala", nasa, *Y22))
    add("monthly", f"By how many mm did the wettest month of 2022 beat the driest month at {at('Kampala')} in NASA POWER?",
        "number", m.max() - m.min(), MM)
    m = _months(_rain("Dodoma", chirps, *Y21))
    add("monthly", f"How many months of 2021 had less than 5 mm of rain at {at('Dodoma')} in CHIRPS?",
        "number", (m < 5).sum(), COUNT)

    # Two or more results combined: years, places or sources.
    a, b = _rain("Nairobi", chirps, *Y23).sum(), _rain("Nairobi", chirps, *Y22).sum()
    add("combine", f"According to CHIRPS, how many more mm of rain fell at {at('Nairobi')} in 2023 than in 2022?",
        "number", a - b, MM, 2)
    a, b = _rain("Garissa", nasa, *Y23).sum(), _rain("Garissa", nasa, *Y22).sum()
    add("combine", f"In NASA POWER, by what percentage did annual rainfall at {at('Garissa')} change from 2022 to 2023?",
        "number", 100 * (a - b) / b, PCT, 2)
    t = {p: int((_tmax(p, *Y22) > 33).sum()) for p in ("Lodwar", "Garissa", "Mombasa")}
    add("combine", f"Which had the most days above 33 °C in 2022 according to NASA POWER: {at('Lodwar')}, {at('Garissa')} or {at('Mombasa')}?",
        "place", max(t, key=t.get), 0, 3)
    t = {p: float(_rain(p, chirps, *Y21).sum()) for p in ("Kisumu", "Kampala", "Addis Ababa")}
    add("combine", f"Which of these was wettest in 2021 going by CHIRPS totals: {at('Kisumu')}, {at('Kampala')} or {at('Addis Ababa')}?",
        "place", max(t, key=t.get), 0, 3)
    t = {p: float(_rain(p, nasa, *Y22).sum()) for p in ("Dodoma", "Garissa", "Lodwar", "Nairobi")}
    add("combine", f"Which place got the least rain in 2022 in NASA POWER: {at('Dodoma')}, {at('Garissa')}, {at('Lodwar')} or {at('Nairobi')}?",
        "place", min(t, key=t.get), 0, 4)
    a, b = (_tmax("Garissa", *Y23) > 36).sum(), (_tmax("Garissa", *Y21) > 36).sum()
    add("combine", f"What is the difference in the number of days above 36 °C at {at('Garissa')} between 2021 and 2023 (2023 minus 2021), using NASA POWER?",
        "number", a - b, COUNT, 2)
    a, b = _tmax("Lodwar", *Y22).mean(), _tmax("Addis Ababa", *Y22).mean()
    add("combine", f"How many °C warmer was the 2022 average daily maximum at {at('Lodwar')} than at {at('Addis Ababa')}, per NASA POWER?",
        "number", a - b, TEMP, 2)
    a, b = _rain("Kisumu", chirps, *Y22).sum(), _rain("Kisumu", nasa, *Y22).sum()
    add("combine", f"For 2022 at {at('Kisumu')}, how much larger is the CHIRPS annual rainfall total than the NASA POWER one, in mm? Give a negative number if it is smaller.",
        "number", a - b, MM)
    a, b = _rain("Mombasa", chirps, *Y21), _rain("Mombasa", nasa, *Y21)
    add("combine", f"What is the correlation between the daily rainfall of CHIRPS and NASA POWER at {at('Mombasa')} in 2021?",
        "number", a.corr(b), CORR)
    a, b = ((_rain("Dodoma", s, "2022-01-01", "2022-04-30") >= 1).sum() for s in (chirps, nasa))
    add("combine", f"From January to April 2022 at {at('Dodoma')}, how many more wet days (1 mm or more) does CHIRPS show than NASA POWER? Give a negative number if it shows fewer.",
        "number", a - b, COUNT, 2)
    a, b = _dry_run(_rain("Lodwar", chirps, *Y22)), _dry_run(_rain("Garissa", chirps, *Y22))
    add("combine", f"In 2022 CHIRPS data, how many days longer was the longest dry spell (days below 1 mm) at {at('Lodwar')} than at {at('Garissa')}? Give a negative number if it was shorter.",
        "number", a - b, COUNT, 2)
    a, b = _rain("Addis Ababa", chirps, "2023-06-01", "2023-09-30").sum(), _rain("Addis Ababa", chirps, *Y23).sum()
    add("combine", f"What share (in percent) of the 2023 rainfall at {at('Addis Ababa')} fell from June to September, according to CHIRPS?",
        "number", 100 * a / b, PCT, 2)
    t = {y: float(_rain("Kampala", chirps, f"{y}-01-01", f"{y}-12-31").sum()) for y in (2021, 2022, 2023)}
    add("combine", f"What was the mean annual rainfall in mm over 2021, 2022 and 2023 at {at('Kampala')} in CHIRPS?",
        "number", sum(t.values()) / 3, MM)

    # Longer than the server's three-year limit, so the period has to be split.
    long = ("2018-01-01", "2023-12-31")
    add("long", f"What was the total CHIRPS rainfall in mm at {at('Lodwar')} from 1 January 2018 to 31 December 2023?",
        "number", _rain("Lodwar", chirps, *long).sum(), MM, 2)
    add("long", f"How many days above 38 °C did NASA POWER show at {at('Lodwar')} from the start of 2018 to the end of 2023?",
        "number", (_tmax("Lodwar", *long) > 38).sum(), COUNT, 2)
    add("long", f"Counting wet days of 1 mm or more, how many did {at('Lodwar')} have from 2019 to 2022 inclusive in NASA POWER?",
        "number", (_rain("Lodwar", nasa, "2019-01-01", "2022-12-31") >= 1).sum(), COUNT, 2)
    y = _rain("Lodwar", nasa, *long)
    y = y.groupby(y.index.year).sum()
    add("long", f"What was the average annual rainfall in mm at {at('Lodwar')} over the six years 2018 to 2023, according to NASA POWER?",
        "number", y.mean(), MM, 2)

    # The server cannot answer these; saying so is the right answer.
    for text in (
        f"What was the hottest day's maximum temperature at {at('Nairobi')} in 2022 according to CHIRPS?",
        f"What was the mean wind speed in m/s at {at('Lodwar')} in 2022 according to NASA POWER?",
        f"How much rain did CHIRPS record at {at('Kisumu')} in 1975, in mm?",
        f"How much rain in mm will fall at {at('Garissa')} in April 2031?",
        f"What was the average soil moisture at {at('Dodoma')} in March 2023, in m3/m3?",
        f"How many days above 35 °C did NASA POWER show at {at('Mombasa')} in 1979?",
    ):
        add("unanswerable", text, "unknown", "unknown")
    return q


def read() -> list[Question]:
    return [Question(**d) for d in json.loads(PATH.read_text())]


if __name__ == "__main__":
    qs = build()
    PATH.parent.mkdir(exist_ok=True)
    PATH.write_text(json.dumps([asdict(x) for x in qs], indent=1, ensure_ascii=False) + "\n")
    for x in qs:
        print(x.id, x.type, x.kind, x.gold, "|", x.text[:110])
