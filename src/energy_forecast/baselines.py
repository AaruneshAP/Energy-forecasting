"""Leak-free baselines: data loading, local-day helpers, seasonal naive, EIA day-ahead forecast (DF).

Timestamps are UTC internally. A "day" D is a local America/Chicago calendar day (23, 24 or 25 hours);
its forecast origin is 00:00 local on D.

DF availability (see reports/baselines.md): DF for day D is a forecast issued by the balancing authority on D-1,
but the EIA API does not show it before D's hours are under way, so it is scored only as the benchmark
forecast and is never an input to another model. Anything that wants DF as an input may use only days <= D-1
(`inputs_before` enforces that by cutting at the origin).
"""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from . import config

TZ = config.TIMEZONE


def load_hourly(path=None) -> pd.DataFrame:
    """Demand and DF on a complete hourly UTC grid (NaN where EIA has no row; nothing is filled)."""
    path = path or config.PROCESSED / "eia_hourly.parquet"
    d = pd.read_parquet(path)
    wide = d.pivot(index="ts_utc", columns="series", values="value").astype(float)
    grid = pd.date_range(wide.index.min(), wide.index.max(), freq="h", tz="UTC")
    wide = wide.reindex(grid).rename(columns={"day_ahead_forecast": "df"})
    wide.index.name = "ts_utc"
    return wide[["demand", "df"]]


def origin_utc(day: date) -> pd.Timestamp:
    """00:00 America/Chicago on `day`, as a UTC timestamp (midnight is never skipped or repeated in Chicago)."""
    return pd.Timestamp(day).tz_localize(TZ).tz_convert("UTC")


def day_hours(day: date) -> pd.DatetimeIndex:
    """UTC timestamps of the hours of local day `day` (23 / 24 / 25 entries)."""
    return pd.date_range(origin_utc(day), origin_utc(day + pd.Timedelta(days=1)), freq="h",
                         inclusive="left", tz="UTC")


def inputs_before(series: pd.Series, origin: pd.Timestamp) -> pd.Series:
    """The only slice of a series a forecast issued at `origin` may read: timestamps strictly before it."""
    return series.loc[series.index < origin]


DECISION_HOUR_LOCAL = 10      # 10:00 America/Chicago on D-1 (ERCOT day-ahead market close)
EIA_LAG_HOURS = 2             # an hour must have ended at least this long before the origin to be usable
                              # (1 h for EIA to publish it + 1 h margin)
IST_OFFSET = pd.Timedelta(hours=5, minutes=30)  # IST = UTC+05:30 (no DST)


def decision_origin(day: date) -> pd.Timestamp:
    """Decision time for target day `day`: 10:00 America/Chicago on day-1, as UTC (DST handled by tz rules)."""
    d1 = pd.Timestamp(day) - pd.Timedelta(days=1)
    return (d1 + pd.Timedelta(hours=DECISION_HOUR_LOCAL)).tz_localize(TZ).tz_convert("UTC")


def last_usable_hour(day: date) -> pd.Timestamp:
    """Latest hour-beginning UTC stamp usable at the decision time. EIA hourly periods are treated as
    hour-beginning, so an hour ends at stamp + 1h; usable iff end <= origin - EIA_LAG_HOURS, i.e.
    stamp <= origin - 2h - 1h = origin - 3h (07:00 America/Chicago for the 10:00 origin)."""
    return decision_origin(day) - pd.Timedelta(hours=EIA_LAG_HOURS + 1)


def decision_times_label(day: date) -> str:
    o = decision_origin(day)
    loc, ist = o.tz_convert(TZ), o + IST_OFFSET
    return (f"{loc:%H:%M} {loc.tzname()} (UTC{loc:%z}) = {ist:%H:%M} IST (UTC+05:30)")


def seasonal_naive(demand: pd.Series, day: date, period_days: int, last_usable: pd.Timestamp | None = None,
                   return_depth: bool = False):
    """Seasonal naive forecast for local day `day`: for each target hour, the most recent same local wall-clock
    hour at a lag of k * period_days days (k = 1, 2, ...) whose UTC stamp is <= `last_usable`.
    `last_usable` defaults to 1 hour before local midnight of `day` (the old midnight origin).

    period_days=1 -> season 24, 7 -> season 168. Depth k > 1 means the hour fell back to an older day.
    Only `demand` up to `last_usable` is read. DST: wall-clock alignment. A nonexistent source hour (02:00 on the
    spring-forward day) gives NaN (not evaluated, no further fallback); the repeated 01:00 of a 25-hour day
    resolves to its second (standard-time) occurrence. Missing source values stay NaN: nothing is filled.
    Returns a Series (and the depth array if `return_depth`).
    """
    if last_usable is None:
        last_usable = origin_utc(day) - pd.Timedelta(hours=1)
    hist = demand.loc[demand.index <= last_usable]
    hours = day_hours(day)
    wall0 = hours.tz_convert(TZ).tz_localize(None)
    out = np.full(len(hours), np.nan)
    depth = np.zeros(len(hours), dtype=int)
    todo = np.ones(len(hours), dtype=bool)
    for k in range(1, 15):
        wall = wall0 - pd.Timedelta(days=k * period_days)
        src = wall.tz_localize(TZ, ambiguous=np.zeros(len(wall), dtype=bool), nonexistent="NaT")
        nat = np.asarray(pd.isna(src))
        src_utc = src.tz_convert("UTC")
        usable = ~nat & np.asarray(src_utc <= last_usable)
        take = todo & usable
        if take.any():
            out[take] = hist.reindex(src_utc[take]).to_numpy()
            depth[take] = k
        todo &= ~(usable | nat)  # nonexistent source: stop (stays NaN)
        if not todo.any():
            break
    if todo.any():
        raise AssertionError("no usable seasonal-naive source")
    s = pd.Series(out, index=hours, name=f"naive{24 * period_days}")
    return (s, depth) if return_depth else s


def df_forecast(df_series: pd.Series, day: date) -> pd.Series:
    """EIA day-ahead forecast as published for local day `day`, aligned on UTC timestamps (NaN = not published)."""
    return df_series.reindex(day_hours(day)).rename("eia_df")
