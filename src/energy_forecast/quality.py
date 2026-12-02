"""Data-quality helpers: UTC/local normalisation, gaps, duplicates, outliers, DST accounting."""
from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from . import config


def normalize_timestamps(df: pd.DataFrame, ts_col: str = "ts_utc", tz: str = config.TIMEZONE) -> pd.DataFrame:
    """Return a copy with ts_utc as tz-aware UTC and a 'ts_local' column in `tz`.

    Naive timestamps are assumed to already be UTC (EIA 'hourly' periods are UTC).
    """
    out = df.copy()
    ts = pd.to_datetime(out[ts_col])
    ts = ts.dt.tz_localize("UTC") if ts.dt.tz is None else ts.dt.tz_convert("UTC")
    out[ts_col] = ts
    out["ts_local"] = ts.dt.tz_convert(tz)
    return out


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def find_missing_hours(ts: pd.Series, start=None, end=None) -> pd.DatetimeIndex:
    """UTC hours absent between start and end (default: the series' own min/max)."""
    ts = pd.DatetimeIndex(pd.to_datetime(ts, utc=True)).unique().sort_values()
    if len(ts) == 0:
        return pd.DatetimeIndex([], tz="UTC")
    lo = _utc(start) if start is not None else ts.min()
    hi = _utc(end) if end is not None else ts.max()
    full = pd.date_range(lo, hi, freq="h", tz="UTC")
    return full.difference(ts)


def find_duplicates(df: pd.DataFrame, ts_col: str = "ts_utc", by: list[str] | None = None) -> pd.DataFrame:
    """All rows sharing a timestamp (and optional extra key columns)."""
    return df[df.duplicated(subset=[ts_col, *(by or [])], keep=False)]


def negative_values(df: pd.DataFrame, value_col: str = "value") -> pd.DataFrame:
    return df[df[value_col] < 0]


def flag_outliers(df: pd.DataFrame, ts_col: str = "ts_utc", value_col: str = "value",
                  k: float = 4.0, tz: str = config.TIMEZONE) -> pd.DataFrame:
    """Flag (never drop) |x - median| > k * MAD within each local hour-of-week group.

    MAD is the raw median absolute deviation (no 1.4826 normal-consistency scaling).
    Groups with MAD == 0 are not flagged. Adds 'hour_of_week' (0..167, Monday 00:00 local = 0)
    and boolean 'is_outlier'.
    """
    out = df.copy()
    local = pd.to_datetime(out[ts_col], utc=True).dt.tz_convert(tz)
    out["hour_of_week"] = local.dt.day_of_week * 24 + local.dt.hour
    g = out.groupby("hour_of_week")[value_col]
    med = g.transform("median")
    mad = (out[value_col] - med).abs().groupby(out["hour_of_week"]).transform("median")
    out["is_outlier"] = (mad > 0) & ((out[value_col] - med).abs() > k * mad)
    return out


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    d = date(year, month, 1)
    d += timedelta(days=(weekday - d.weekday()) % 7)
    return d + timedelta(weeks=n - 1)


def dst_transition_dates(year: int) -> tuple[date, date]:
    """US rules: spring-forward = 2nd Sunday of March, fall-back = 1st Sunday of November."""
    return _nth_weekday(year, 3, 6, 2), _nth_weekday(year, 11, 6, 1)


def dst_day_hour_counts(ts: pd.Series, tz: str = config.TIMEZONE) -> pd.DataFrame:
    """Hours present on each local DST-transition date (expected 23 spring, 25 fall).

    Only years whose whole transition day lies inside the series are included.
    """
    idx = pd.DatetimeIndex(pd.to_datetime(ts, utc=True)).unique()
    local_dates = pd.Series(idx.tz_convert(tz).date, index=idx)
    lo, hi = idx.min(), idx.max()
    rows = []
    for year in range(lo.year, hi.year + 1):
        spring, fall = dst_transition_dates(year)
        for kind, d, expected in (("spring_forward", spring, 23), ("fall_back", fall, 25)):
            day_start = pd.Timestamp(d, tz=tz).tz_convert("UTC")
            day_end = (pd.Timestamp(d + timedelta(days=1), tz=tz)).tz_convert("UTC")
            if day_start < lo or day_end > hi + pd.Timedelta(hours=1):
                continue
            rows.append({"year": year, "kind": kind, "local_date": d.isoformat(),
                         "hours_present": int((local_dates == d).sum()), "hours_expected": expected})
    return pd.DataFrame(rows, columns=["year", "kind", "local_date", "hours_present", "hours_expected"])


def series_coverage(ts: pd.Series, name: str, start=None, end=None) -> dict:
    t = pd.to_datetime(ts, utc=True)
    return {
        "series": name,
        "start": t.min(),
        "end": t.max(),
        "rows": int(len(t)),
        "missing_hours": int(len(find_missing_hours(t, start, end))),
        "duplicates": int(t.duplicated(keep="first").sum()),
    }


def overlap_window(a: pd.Series, b: pd.Series) -> tuple[pd.Timestamp, pd.Timestamp] | None:
    a, b = pd.to_datetime(a, utc=True), pd.to_datetime(b, utc=True)
    lo, hi = max(a.min(), b.min()), min(a.max(), b.max())
    return (lo, hi) if lo <= hi else None
