"""Climate indicators computed from a daily series. Pure functions, no network."""

from __future__ import annotations

import numpy as np
import pandas as pd

WET_DAY_MM = 1.0   # the usual ETCCDI wet-day threshold


def _longest_run(mask: pd.Series) -> tuple[int, str | None, str | None]:
    """Length, start and end date of the longest run of True values."""
    best, start, cur, cur_start = 0, None, 0, None
    for day, flag in mask.items():
        if flag:
            cur, cur_start = cur + 1, cur_start or day
            if cur > best:
                best, start, end = cur, cur_start, day
        else:
            cur, cur_start = 0, None
    return (best, str(start.date()), str(end.date())) if best else (0, None, None)


def rainfall_summary(precip: pd.Series) -> dict:
    """Total, wet days, wettest day and longest dry spell (consecutive days below 1 mm).
    Missing days are reported, not filled."""
    p = precip.astype(float)
    valid = p.dropna()
    run, start, end = _longest_run(p.fillna(np.inf) < WET_DAY_MM)
    return {"days": int(len(p)), "missing_days": int(p.isna().sum()), "total_mm": round(float(valid.sum()), 1),
            "wet_days": int((valid >= WET_DAY_MM).sum()), "wettest_day_mm": round(float(valid.max()), 1) if len(valid) else None,
            "wettest_day": str(valid.idxmax().date()) if len(valid) else None,
            "longest_dry_spell_days": run, "dry_spell_start": start, "dry_spell_end": end}


def heat_summary(tmax: pd.Series, threshold_c: float) -> dict:
    """Days with maximum temperature above `threshold_c`, and the longest run of them."""
    t = tmax.astype(float)
    hot = t > threshold_c
    run, start, end = _longest_run(hot & t.notna())
    return {"days": int(len(t)), "missing_days": int(t.isna().sum()), "threshold_c": threshold_c,
            "hot_days": int(hot.sum()), "longest_hot_spell_days": run, "hot_spell_start": start,
            "hot_spell_end": end, "mean_tmax_c": round(float(t.mean()), 2) if t.notna().any() else None,
            "hottest_day_c": round(float(t.max()), 1) if t.notna().any() else None}


def monthly_totals(precip: pd.Series) -> dict[str, float]:
    m = precip.astype(float).resample("MS").sum(min_count=1)
    return {f"{d:%Y-%m}": (None if pd.isna(v) else round(float(v), 1)) for d, v in m.items()}


def compare(series: dict[str, pd.Series]) -> dict:
    """Totals or means per source and pairwise correlation of daily values."""
    df = pd.DataFrame(series).astype(float)
    out = {"per_source": {k: {"mean": round(float(v.mean()), 3), "sum": round(float(v.sum()), 1),
                              "missing_days": int(v.isna().sum())} for k, v in df.items()}}
    if df.shape[1] > 1:
        c = df.corr()
        out["daily_correlation"] = {f"{a} vs {b}": round(float(c.loc[a, b]), 3)
                                    for i, a in enumerate(c.columns) for b in c.columns[i + 1:]}
    return out
