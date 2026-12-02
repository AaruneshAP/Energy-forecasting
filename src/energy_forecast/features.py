"""Leak-free day-ahead feature set for the LightGBM model (Phase 3).

One forecast per local day D, issued at 10:00 America/Chicago on D-1 (the "origin"). Everything here is
computed from information that exists at the origin:

* demand: only hours whose end is >= 2 h before the origin (stamp <= origin - 3 h) (`baselines.last_usable_hour`); the function slices
  the series at that stamp before touching it, so later values cannot enter;
* weather: Open-Meteo Previous Runs forecasts issued before the origin (see `weather_lead`);
* calendar: functions of the target timestamp;
* EIA day-ahead forecast (DF): not accepted by any function in this module.

Units: demand MWh/h, temperature deg C, humidity %, wind km/h, shortwave W/m2.
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from . import baselines, config, weather

ORIGIN_HOUR_LOCAL = baselines.DECISION_HOUR_LOCAL  # 10
HDD_CDD_BASE_C = 18.0       # degree-day base temperature, deg C
LEAD_DAY2 = 2
VARS = config.OM_HOURLY_VARS
CITY_ORDER = list(config.CITIES)  # houston, dallas, san_antonio, austin

# Metro-area populations for the population-weighted temperature: see config.CITY_POPULATION (US Census Bureau).
CITY_POPULATION = config.CITY_POPULATION
_W = np.array([CITY_POPULATION[c] for c in CITY_ORDER], float)
CITY_WEIGHT = dict(zip(CITY_ORDER, _W / _W.sum()))

CALENDAR_FEATURES = ["hour_local", "dow", "month", "is_weekend", "is_holiday"]
LAG_FEATURES = ["lag_same_hour", "mean_last24", "same_hour_mean7d"]
WEATHER_FEATURES = (["temp_weighted"] + [f"{v}_{c}" for v in VARS for c in CITY_ORDER] + ["weather_lead"])
DEGREE_DAY_FEATURES = ["hdd", "cdd"]
FEATURES = CALENDAR_FEATURES + LAG_FEATURES + WEATHER_FEATURES + DEGREE_DAY_FEATURES
WX_COLS = [f"{v}_{c}" for v in VARS for c in CITY_ORDER]

_HOLIDAYS = USFederalHolidayCalendar().holidays(start="2018-01-01", end="2030-12-31")


# ---- Previous Runs previous_day2 ingestion --------------------------------------------------------------
def build_params_lead(city: str, start: str, end: str, lead: int) -> dict:
    lat, lon = config.CITIES[city]
    hourly = ",".join(f"{v}_previous_day{lead}" for v in VARS)
    return {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
            **{**config.OM_PARAMS, "hourly": hourly}}


def parse_lead_payload(payload: dict, city: str, lead: int) -> pd.DataFrame:
    """Previous Runs payload -> DataFrame[ts_utc, city, <vars>]; keys are '<var>_previous_day<lead>'."""
    h = payload["hourly"]
    out = pd.DataFrame({"ts_utc": pd.to_datetime(h["time"], utc=True)})
    for v in VARS:
        out[v] = pd.to_numeric(pd.Series(h[f"{v}_previous_day{lead}"]), errors="coerce")
    out.insert(1, "city", city)
    return out


def fetch_previous_day(lead: int, end: str, start: str = config.OM_DAY_AHEAD_START,
                       refresh: bool = False) -> pd.DataFrame:
    """Fetch (or read from cache) previous_day<lead> for the four cities, one request per city-year.
    Cache: data/raw/weather/previous_day<lead>/<city>_<from>_<to>.json."""
    cache_dir = config.RAW_WEATHER / f"previous_day{lead}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for city in config.CITIES:
        for a, b in weather.year_chunks(start, end):
            f = cache_dir / f"{city}_{a}_{b}.json"
            if f.exists() and not refresh:
                payload = json.loads(f.read_text())
            else:
                payload = weather._request(config.OM_PREVIOUS_RUNS_URL, build_params_lead(city, a, b, lead))
                f.write_text(json.dumps(payload))
            frames.append(parse_lead_payload(payload, city, lead))
    return pd.concat(frames, ignore_index=True).sort_values(["city", "ts_utc"]).reset_index(drop=True)


def to_wide(long: pd.DataFrame) -> pd.DataFrame:
    """Long [ts_utc, city, <vars>] -> one row per ts_utc with columns '<var>_<city>' (WX_COLS order)."""
    w = long.pivot(index="ts_utc", columns="city", values=VARS)
    w.columns = [f"{v}_{c}" for v, c in w.columns]
    return w.reindex(columns=WX_COLS).sort_index()


# ---- weather lead rule ------------------------------------------------------------------------------------
def weather_lead(hours: pd.DatetimeIndex) -> np.ndarray:
    """Lead (1 or 2) of the Previous Runs forecast used for each target hour (UTC hour-beginning stamps).

    Target day D = local date of the hour; origin = 10:00 Chicago on D-1. previous_day1 is the value forecast
    24 h before valid time, so it is usable iff (t - 24 h) < origin; previous_day2 (t - 48 h) otherwise. The
    spec's rule is "previous_day1 for local hours before 10:00, previous_day2 from 10:00": it coincides with the
    exact rule except on the fall-back day, where local 09:00 CST has t - 24 h == origin exactly (not before),
    so that hour uses previous_day2. The local-hour condition is kept so that every other day follows the spec
    literally, including 10:00 CDT on the spring-forward day (day 2, though day 1 would also be leak-free)."""
    loc = hours.tz_convert(config.TIMEZONE)
    by_date = {d: baselines.decision_origin(d) for d in set(loc.date)}
    origins = pd.DatetimeIndex([by_date[d] for d in loc.date])
    day1 = (loc.hour < ORIGIN_HOUR_LOCAL) & ((hours - pd.Timedelta(hours=24)) < origins)
    return np.where(day1, 1, LEAD_DAY2)


def select_weather(hours: pd.DatetimeIndex, wx1: pd.DataFrame, wx2: pd.DataFrame) -> pd.DataFrame:
    """Wide weather for `hours` taken from wx1 (previous_day1) or wx2 (previous_day2) per `weather_lead`.
    Returns WX_COLS plus 'weather_lead'. Only the chosen lead's cell is read for each hour."""
    lead = weather_lead(hours)
    a, b = wx1.reindex(hours)[WX_COLS].to_numpy(), wx2.reindex(hours)[WX_COLS].to_numpy()
    out = pd.DataFrame(np.where((lead == 1)[:, None], a, b), index=hours, columns=WX_COLS)
    out["weather_lead"] = lead
    return out


def weighted_temperature(wx: pd.DataFrame) -> pd.Series:
    return sum(wx[f"temperature_2m_{c}"] * CITY_WEIGHT[c] for c in CITY_ORDER)


def lead_rule_table(wx1: pd.DataFrame, wx2: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Processed table: long, one row per (ts_utc, city), one column per variable, plus 'lead' (1 or 2) and
    'issued_before_valid_h' (24 or 48). Covers hours [start, end] (UTC)."""
    hours = pd.date_range(start, end, freq="h", tz="UTC")
    s = select_weather(hours, wx1, wx2)
    parts = []
    for c in CITY_ORDER:
        p = pd.DataFrame({v: s[f"{v}_{c}"].to_numpy() for v in VARS}, index=hours)
        p.insert(0, "city", c)
        p["lead"] = s["weather_lead"].to_numpy()
        parts.append(p)
    out = pd.concat(parts).rename_axis("ts_utc").reset_index()
    out["issued_before_valid_h"] = out["lead"] * 24
    return out.sort_values(["city", "ts_utc"]).reset_index(drop=True)


# ---- demand lags ------------------------------------------------------------------------------------------
def _sources(hours: pd.DatetimeIndex, kmax: int = 21):
    """UTC stamps of the same local wall-clock hour k = 1..kmax days earlier -> (stamps[k, h], exists[k, h]).
    A wall-clock hour that does not exist (02:00 on the spring-forward day) is flagged non-existent; the repeated
    01:00 of a fall-back day resolves to its second (standard-time) occurrence, as in `baselines`."""
    wall0 = hours.tz_convert(config.TIMEZONE).tz_localize(None)
    stamps, exists = [], []
    for k in range(1, kmax + 1):
        src = (wall0 - pd.Timedelta(days=k)).tz_localize(config.TIMEZONE, ambiguous=np.zeros(len(hours), bool),
                                                         nonexistent="NaT")
        exists.append(~np.asarray(pd.isna(src)))
        stamps.append(src.tz_convert("UTC"))
    return stamps, np.array(exists)


def demand_lags(demand: pd.Series, hours: pd.DatetimeIndex, last_usable: pd.Timestamp) -> pd.DataFrame:
    """lag_same_hour, mean_last24, same_hour_mean7d for each target hour.

    * lag_same_hour: the most recent same-local-hour source whose stamp is <= last_usable (non-existent
      wall-clock hours are skipped, not filled); NaN if that source value is itself missing.
    * mean_last24: mean of the 24 hourly values ending at last_usable; NaN if any is missing.
    * same_hour_mean7d: mean of the 7 most recent usable same-local-hour values; NaN if any is missing.
    """
    hist = demand.loc[demand.index <= last_usable]  # nothing later than the last usable hour is ever read
    stamps, exists = _sources(hours)
    n = len(hours)
    lag = np.full(n, np.nan)
    mean7 = np.full(n, np.nan)
    for j in range(n):
        vals = []
        for k in range(len(stamps)):
            if exists[k, j] and stamps[k][j] <= last_usable:
                vals.append(hist.get(stamps[k][j], np.nan))
                if len(vals) == 7:
                    break
        if vals:
            lag[j] = vals[0]
        if len(vals) == 7:
            mean7[j] = np.mean(vals)  # NaN if any value is missing
    win = hist.loc[(hist.index > last_usable - pd.Timedelta(hours=24)) & (hist.index <= last_usable)]
    m24 = np.nan if (len(win) != 24 or win.isna().any()) else float(win.mean())
    return pd.DataFrame({"lag_same_hour": lag, "mean_last24": m24, "same_hour_mean7d": mean7}, index=hours)


# ---- features for one origin ------------------------------------------------------------------------------
def calendar_features(hours: pd.DatetimeIndex) -> pd.DataFrame:
    loc = hours.tz_convert(config.TIMEZONE)
    local_date = loc.normalize().tz_localize(None)
    return pd.DataFrame({"hour_local": loc.hour, "dow": loc.day_of_week, "month": loc.month,
                         "is_weekend": (loc.day_of_week >= 5).astype(int),
                         "is_holiday": local_date.isin(_HOLIDAYS).astype(int)}, index=hours)


def origin_features(demand: pd.Series, wx1: pd.DataFrame, wx2: pd.DataFrame, day: date) -> pd.DataFrame:
    """Feature rows (one per target hour of local day `day`, index = UTC stamps) known at the origin.
    `demand` is the hourly demand series (UTC index); `wx1`/`wx2` are wide previous_day1 / previous_day2 tables.
    No DF argument exists. Demand is cut at the last usable hour inside `demand_lags`; weather is read only for
    the target hours and only from the lead chosen by `weather_lead`."""
    hours = baselines.day_hours(day)
    lu = baselines.last_usable_hour(day)
    feats = calendar_features(hours)
    feats = feats.join(demand_lags(demand, hours, lu))
    wx = select_weather(hours, wx1, wx2)
    feats = feats.join(wx)
    t_w = weighted_temperature(wx)
    feats["temp_weighted"] = t_w
    day_mean = t_w.mean()  # NaN if any hour is missing
    feats["hdd"] = max(0.0, HDD_CDD_BASE_C - day_mean) if not np.isnan(day_mean) else np.nan
    feats["cdd"] = max(0.0, day_mean - HDD_CDD_BASE_C) if not np.isnan(day_mean) else np.nan
    feats = feats[FEATURES]
    feats.insert(0, "origin_day", day)
    return feats


def build_feature_table(demand: pd.Series, wx1: pd.DataFrame, wx2: pd.DataFrame, days: list[date]) -> pd.DataFrame:
    """Features for every day in `days`, plus 'actual' (the target; never used as a feature)."""
    t = pd.concat([origin_features(demand, wx1, wx2, d) for d in days])
    t["actual"] = demand.reindex(t.index).to_numpy()
    t.index.name = "ts_utc"
    return t


def missing_reason(table: pd.DataFrame) -> pd.Series:
    """Per-row reason a row cannot be used ('' = usable): missing actual, demand-lag input, or weather input."""
    r = pd.Series("", index=table.index, dtype=object)
    wx_bad = table[["temp_weighted"] + WX_COLS].isna().any(axis=1) | table["hdd"].isna()
    lag_bad = table[LAG_FEATURES].isna().any(axis=1)
    r[table["actual"].isna()] = "actual demand missing"
    r[lag_bad & (r == "")] = "demand lag input missing"
    r[wx_bad & (r == "")] = "weather input missing"
    return r
