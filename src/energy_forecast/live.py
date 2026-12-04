"""Live day-ahead record (Phase 3b): snapshot (forecast at the origin) and scoring (next day, vs EIA actuals).

Origin for target day D = 10:00 America/Chicago on D-1. A run at time `now` serves the origin of the Chicago
calendar day it runs on, i.e. target day = today + 1. Everything model-related is reused from Phase 3
(`features`, `lgbm_model`); EIA's day-ahead forecast (DF) is never fetched or read here.

A record is saved only inside the run window: Chicago time in [09:15, 10:00) on D-1 (see `in_window`). A run
outside the window writes nothing; a missed day simply has no record.

Records: <records_dir>/<D>/record.json (written last; it is the idempotence marker), features.csv, and the raw
Open-Meteo responses used (openmeteo_<city>.json).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines, config, eia, features as F, lgbm_model as L, metrics, weather

OM_LIVE_URL = "https://api.open-meteo.com/v1/forecast"  # forecast available at fetch time (no key)
LIVE_CACHE = config.DATA_DIR / "live_cache"             # gitignored; restored by actions/cache in CI
TRAIN_START = date(2024, 1, 20)
HISTORY_START = "2024-01-01"
EIA_OVERLAP_DAYS = 14        # re-pull this many days back so EIA revisions are picked up
WEATHER_OVERLAP_DAYS = 3
PUBLICATION_LAG_HOURS = 1    # an hour stamped T is assumed published by T + 1 h (its end) + this lag
WINDOW_MINUTES = 45          # the run window opens this long before the origin: [origin - 45 min, origin)
MAX_DEMAND_SHORTFALL_H = 48  # refuse to forecast if the newest usable demand is older than this vs nominal
SCHEMA_VERSION = 1
TZ = config.TIMEZONE


class LiveInputError(RuntimeError):
    """An input needed for the forecast is missing; the job should fail loudly rather than save a bad record."""


# ---- secrets ---------------------------------------------------------------------------------------------
def require_eia_key() -> None:
    if not os.environ.get("EIA_API_KEY", "").strip():
        raise SystemExit("EIA_API_KEY is not set. In GitHub: Settings > Secrets and variables > Actions > "
                         "New repository secret, name EIA_API_KEY. Locally: put it in .env. Nothing was fetched.")


def scrub(text: str) -> str:
    """Remove the EIA key from any message before it is printed (HTTP errors embed the request URL)."""
    key = os.environ.get("EIA_API_KEY", "").strip()
    return text.replace(key, "***") if key else text


# ---- origin ------------------------------------------------------------------------------------------------
def origin_for(now) -> tuple[date, pd.Timestamp]:
    """(target day, origin as UTC) for a run at `now`: today's Chicago date + 1; origin 10:00 Chicago today."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    today = now.tz_convert(TZ).date()
    target = (pd.Timestamp(today) + pd.Timedelta(days=1)).date()
    return target, baselines.decision_origin(target)


def in_window(now) -> bool:
    """True iff `now` is in [origin - 45 min, origin) for this run's origin, i.e. Chicago time 09:15 <= t < 10:00."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    _, origin = origin_for(now)
    return origin - pd.Timedelta(minutes=WINDOW_MINUTES) <= now < origin


def origin_labels(origin: pd.Timestamp) -> dict:
    loc, ist = origin.tz_convert(TZ), origin + baselines.IST_OFFSET
    return {"origin_utc": origin.isoformat(), "origin_chicago": loc.isoformat(),
            "origin_ist": ist.tz_convert(None).strftime("%Y-%m-%dT%H:%M:%S") + "+05:30"}


# ---- history ---------------------------------------------------------------------------------------------
@dataclass
class History:
    demand: pd.Series          # hourly UTC grid, NaN where EIA has no value
    wx1: pd.DataFrame          # wide previous_day1
    wx2: pd.DataFrame          # wide previous_day2
    input_hashes: dict         # file name -> sha256


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _demand_series(s: pd.Series) -> pd.Series:
    s = s.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    grid = pd.date_range(s.index.min(), s.index.max(), freq="h", tz="UTC")
    out = s.reindex(grid).astype(float)
    out.index.name = "ts_utc"
    return out.rename("demand")


def load_history_cache(store: Path = LIVE_CACHE) -> History:
    d = pd.read_parquet(store / "eia_demand.parquet").set_index("ts_utc")["demand"]
    files = {"eia_demand.parquet": store / "eia_demand.parquet",
             "weather_prev1.parquet": store / "weather_prev1.parquet",
             "weather_prev2.parquet": store / "weather_prev2.parquet"}
    return History(_demand_series(d), F.to_wide(pd.read_parquet(files["weather_prev1.parquet"])),
                   F.to_wide(pd.read_parquet(files["weather_prev2.parquet"])),
                   {k: sha256_file(v) for k, v in files.items()})


def load_demand_cache(store: Path = LIVE_CACHE) -> pd.Series:
    return _demand_series(pd.read_parquet(store / "eia_demand.parquet").set_index("ts_utc")["demand"])


def load_history_processed() -> History:
    """Phase 1-3 files already in data/processed (dev and dry-run). Reads only the demand series: DF is not read."""
    e = config.PROCESSED / "eia_hourly.parquet"
    w1, w2 = config.PROCESSED / "weather_day_ahead.parquet", config.PROCESSED / "weather_previous_day2.parquet"
    d = pd.read_parquet(e)
    d = d[d["series"] == "demand"].set_index("ts_utc")["value"]
    return History(_demand_series(d), F.to_wide(pd.read_parquet(w1)), F.to_wide(pd.read_parquet(w2)),
                   {e.name: sha256_file(e), w1.name: sha256_file(w1), w2.name: sha256_file(w2)})


def refresh_demand(store: Path, now: pd.Timestamp) -> None:
    """Incrementally update <store>/eia_demand.parquet from the EIA API (demand type only)."""
    store.mkdir(parents=True, exist_ok=True)
    path = store / "eia_demand.parquet"
    old = pd.read_parquet(path).set_index("ts_utc")["demand"] if path.exists() else None
    start = (HISTORY_START + "T00") if old is None else \
        (old.index.max() - pd.Timedelta(days=EIA_OVERLAP_DAYS)).strftime("%Y-%m-%dT00")
    with tempfile.TemporaryDirectory() as tmp:  # raw pages are not kept
        new = eia.fetch_series(config.EIA_TYPE_DEMAND, start=start, refresh=True, cache_dir=Path(tmp))
    new = new.dropna(subset=["value"]).set_index("ts_utc")["value"]
    if new.empty:
        raise LiveInputError("EIA returned no demand rows")
    merged = new if old is None else pd.concat([old[old.index < new.index.min()], new])
    merged.rename("demand").reset_index().to_parquet(path, index=False)


def refresh_weather(store: Path, lead: int, now: pd.Timestamp) -> None:
    store.mkdir(parents=True, exist_ok=True)
    path = store / f"weather_prev{lead}.parquet"
    old = pd.read_parquet(path) if path.exists() else None
    if old is None:
        start = HISTORY_START
    else:
        ok = old.dropna(subset=F.VARS, how="all")["ts_utc"].max()
        start = (ok - pd.Timedelta(days=WEATHER_OVERLAP_DAYS)).date().isoformat()
    end = now.tz_convert("UTC").date().isoformat()
    new = F.fetch_previous_day(lead, end=end, start=start, refresh=True)
    if old is not None:
        old = old[old["ts_utc"] < new["ts_utc"].min()]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(["city", "ts_utc"]).reset_index(drop=True).to_parquet(path, index=False)


def refresh_history(now: pd.Timestamp, store: Path = LIVE_CACHE) -> History:
    refresh_demand(store, now)
    refresh_weather(store, 1, now)
    refresh_weather(store, 2, now)
    return load_history_cache(store)


# ---- live weather ----------------------------------------------------------------------------------------
def fetch_live_weather(hours: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """Open-Meteo forecast API at fetch time, four cities, covering `hours`. Returns (wide table, raw payloads)."""
    s, e = hours[0].date().isoformat(), hours[-1].date().isoformat()
    frames, raw = [], {}
    for city in config.CITIES:
        payload = weather._request(OM_LIVE_URL, weather.build_params(city, s, e))
        raw[city] = json.dumps(payload, sort_keys=True)
        frames.append(weather.parse_response(payload, city, "live"))
    return F.to_wide(pd.concat(frames, ignore_index=True)), raw


# ---- features and model ------------------------------------------------------------------------------------
def demand_cutoffs(demand: pd.Series, target: date, now: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """(nominal last usable stamp, effective last usable stamp). Effective = newest published demand hour that is
    both <= the nominal rule (origin - 3 h) and published by fetch time (hour ends at T + 1 h, plus a one-hour
    publication lag, so T <= floor(now) - 2 h). Inside the run window (>= 09:15 Chicago) the cap is the nominal
    stamp, so the shortfall is 0 unless EIA is later than that one hour."""
    nominal = baselines.last_usable_hour(target)
    cap = min(nominal, now.tz_convert("UTC").floor("h") - pd.Timedelta(hours=PUBLICATION_LAG_HOURS + 1))
    avail = demand.loc[demand.index <= cap].dropna()
    if avail.empty:
        raise LiveInputError("no published demand at or before the cutoff")
    eff = avail.index.max()
    if nominal - eff > pd.Timedelta(hours=MAX_DEMAND_SHORTFALL_H):
        raise LiveInputError(f"newest demand hour {eff} is more than {MAX_DEMAND_SHORTFALL_H} h older than the "
                             f"nominal last usable hour {nominal}: EIA data looks stale")
    return nominal, eff


def live_features(demand: pd.Series, wx_live: pd.DataFrame, target: date, last_usable: pd.Timestamp) -> pd.DataFrame:
    """Feature rows for the target day. Same building blocks and column order as `features.origin_features`;
    differs only in that the demand cutoff is `last_usable` (never later than the nominal rule) and weather comes
    from one live table instead of previous_day1/2 (the `weather_lead` flag still follows the Phase 3 rule)."""
    hours = baselines.day_hours(target)
    if last_usable > baselines.last_usable_hour(target):
        raise ValueError("last_usable is later than the nominal last usable hour")
    feats = F.calendar_features(hours).join(F.demand_lags(demand, hours, last_usable))
    wx = F.select_weather(hours, wx_live, wx_live)
    feats = feats.join(wx)
    t_w = F.weighted_temperature(wx)
    feats["temp_weighted"] = t_w
    m = t_w.mean()
    feats["hdd"] = max(0.0, F.HDD_CDD_BASE_C - m) if not np.isnan(m) else np.nan
    feats["cdd"] = max(0.0, m - F.HDD_CDD_BASE_C) if not np.isnan(m) else np.nan
    feats = feats[F.FEATURES]
    feats.insert(0, "origin_day", target)
    return feats


def train_models(demand: pd.Series, wx1: pd.DataFrame, wx2: pd.DataFrame, target: date,
                 train_start: date = TRAIN_START) -> tuple[dict, dict]:
    """Retrain the five Phase 3 quantile models on every complete target day whose last hour is <= the nominal
    last usable hour of this origin (so no input or target is at or after the origin). Phase 3 settings."""
    t0 = time.perf_counter()
    nominal = baselines.last_usable_hour(target)
    days, d = [], train_start
    while d < target:
        if baselines.day_hours(d)[-1] <= nominal:
            days.append(d)
        d = (pd.Timestamp(d) + pd.Timedelta(days=1)).date()
    table = F.build_feature_table(demand.loc[demand.index <= nominal], wx1, wx2, days)
    tr = L.training_rows(table, target)
    if len(tr) < 500:
        raise LiveInputError(f"only {len(tr)} usable training rows")
    models = L.fit_models(tr, tr["actual"].to_numpy())
    return models, {"n_train_rows": int(len(tr)), "n_train_days": len(days), "train_end_utc": tr.index.max().isoformat(),
                    "seconds": round(time.perf_counter() - t0, 1)}


def make_forecast(history: History, wx_live: pd.DataFrame, target: date, now: pd.Timestamp,
                  train_start: date = TRAIN_START) -> dict:
    now = pd.Timestamp(now)
    nominal, eff = demand_cutoffs(history.demand, target, now)
    demand = history.demand.loc[history.demand.index <= eff]  # nothing newer than the effective cutoff is read
    models, tinfo = train_models(demand, history.wx1, history.wx2, target, train_start)
    feats = live_features(demand, wx_live, target, eff)
    wxcols = ["temp_weighted"] + F.WX_COLS
    n_bad = int(feats[wxcols].isna().any(axis=1).sum())
    if n_bad:
        raise LiveInputError(f"live weather is missing for {n_bad} of {len(feats)} target hours")
    raw = L.predict_raw(models, feats)
    q, crossed = L.sort_quantiles(raw)
    return {"features": feats, "quantiles": q, "raw_crossed_hours": int(crossed.sum()), "train": tinfo,
            "nominal_last_usable": nominal, "effective_last_usable": eff,
            "lag_cells_missing": int(feats[F.LAG_FEATURES].isna().sum().sum())}


# ---- record --------------------------------------------------------------------------------------------------
def code_info() -> dict:
    sha = os.environ.get("GITHUB_SHA", "").strip()
    dirty = None
    try:
        root = str(config.ROOT)
        if not sha:
            sha = subprocess.run(["git", "-C", root, "rev-parse", "HEAD"], capture_output=True, text=True,
                                 check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", root, "status", "--porcelain", "--untracked-files=no"],
                                    capture_output=True, text=True, check=True).stdout.strip())
    except Exception:  # noqa: BLE001  git missing: record that fact rather than fail
        sha = sha or "unknown"
    return {"code_commit": sha, "code_dirty": dirty}


def build_record(target: date, origin: pd.Timestamp, now: pd.Timestamp, fc: dict, history: History,
                 raw_weather: dict, cinfo: dict) -> dict:
    now = pd.Timestamp(now).tz_convert("UTC")
    hours = baselines.day_hours(target)
    q = fc["quantiles"]
    hashes = dict(history.input_hashes)
    for city, txt in raw_weather.items():
        hashes[f"openmeteo_{city}.json"] = hashlib.sha256(txt.encode()).hexdigest()
    rows = []
    for i, h in enumerate(hours):
        rows.append({"target_hour_chicago": h.tz_convert(TZ).isoformat(), "target_hour_utc": h.isoformat(),
                     **{f"q{tau}": round(float(q[i, j]), 3) for j, tau in enumerate(L.QUANTILES)}})
    return {"schema_version": SCHEMA_VERSION, "target_day": target.isoformat(),
            **origin_labels(origin), "fetch_time_utc": now.isoformat(),
            "fetch_time_chicago": now.tz_convert(TZ).isoformat(),
            "minutes_before_origin": round((origin - now) / pd.Timedelta(minutes=1), 1),
            "forecasts": rows, **cinfo, "input_hashes": hashes,
            "demand": {"nominal_last_usable_utc": fc["nominal_last_usable"].isoformat(),
                       "last_used_utc": fc["effective_last_usable"].isoformat(),
                       "shortfall_hours": int((fc["nominal_last_usable"] - fc["effective_last_usable"])
                                              / pd.Timedelta(hours=1)),
                       "lag_feature_cells_missing": fc["lag_cells_missing"]},
            "model": {"quantiles": list(L.QUANTILES), "num_boost_round": L.NUM_BOOST_ROUND,
                      "params": L.SET_PARAMS, "n_features": len(F.FEATURES), **fc["train"],
                      "raw_crossed_hours": fc["raw_crossed_hours"]},
            "weather": {"source": OM_LIVE_URL, "note": "forecast at fetch time; trained on previous_day1/2"}}


def record_path(records_dir: Path, target: date) -> Path:
    return Path(records_dir) / target.isoformat() / "record.json"


def save_record(records_dir: Path, record: dict, feats: pd.DataFrame, raw_weather: dict) -> Path:
    d = record_path(records_dir, date.fromisoformat(record["target_day"])).parent
    d.mkdir(parents=True, exist_ok=True)
    feats.to_csv(d / "features.csv", index_label="ts_utc")
    for city, txt in raw_weather.items():
        (d / f"openmeteo_{city}.json").write_text(txt, encoding="utf-8")
    p = d / "record.json"
    tmp = d / "record.json.tmp"
    tmp.write_text(json.dumps(record, indent=1), encoding="utf-8")
    tmp.replace(p)  # written last: its existence means the record is complete
    return p


def run_snapshot(now, records_dir: Path, load_history, fetch_weather, dry_run: bool = False,
                 train_start: date = TRAIN_START) -> dict:
    """One snapshot. `load_history()` -> History and `fetch_weather(hours)` -> (wide, raw) are injected so tests and
    dry runs need no network. Returns {"status": "outside window"|"exists"|"saved"|"dry-run", ...}. Outside the run
    window nothing is fetched, trained or written."""
    now = pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    target, origin = origin_for(now)
    if not in_window(now):
        return {"status": "outside window", "target_day": target.isoformat()}
    if record_path(records_dir, target).exists():
        return {"status": "exists", "target_day": target.isoformat()}
    history = load_history()
    wx_live, raw = fetch_weather(baselines.day_hours(target))
    fc = make_forecast(history, wx_live, target, now, train_start)
    rec = build_record(target, origin, now, fc, history, raw, code_info())
    if dry_run:
        return {"status": "dry-run", "record": rec, "features": fc["features"]}
    path = save_record(records_dir, rec, fc["features"], raw)
    return {"status": "saved", "path": str(path), "target_day": target.isoformat()}


# ---- scoring ---------------------------------------------------------------------------------------------------
def load_records(records_dir: Path) -> list[dict]:
    out = []
    for p in sorted(Path(records_dir).glob("*/record.json")):
        out.append(json.loads(p.read_text(encoding="utf-8")))
    return out


def score_record(rec: dict, demand: pd.Series) -> dict:
    """Score one record against actual demand (matched on UTC hour stamps, so 23/25-hour days align). Returns
    {"status": "pending"} if any target hour has no actual yet."""
    day = date.fromisoformat(rec["target_day"])
    hours = pd.DatetimeIndex(pd.to_datetime([r["target_hour_utc"] for r in rec["forecasts"]], utc=True))
    y = demand.reindex(hours).to_numpy(float)
    if len(hours) != len(baselines.day_hours(day)) or np.isnan(y).any():
        return {"status": "pending", "n_missing": int(np.isnan(y).sum())}
    q = {tau: np.array([r[f"q{tau}"] for r in rec["forecasts"]], float) for tau in L.QUANTILES}
    lu = pd.Timestamp(rec["demand"]["last_used_utc"])
    window = demand.loc[(demand.index <= lu) & (demand.index > lu - pd.Timedelta(hours=365 * 24))]
    scale = metrics.mase_scale(window.to_numpy(float), 24)
    naive = baselines.seasonal_naive(demand, day, 1, lu).to_numpy(float)  # same information as the model had
    return {"status": "scored", "n_hours": int(len(y)),
            "avg_pinball": metrics.avg_pinball(y, q), "mase": metrics.mase(y, q[0.5], scale),
            "naive24_mase": float("nan") if np.isnan(naive).any() else metrics.mase(y, naive, scale),
            "coverage80": metrics.coverage(y, q[0.1], q[0.9]), "coverage90": metrics.coverage(y, q[0.05], q[0.95]),
            "mase_scale": scale}


def _wmean(rows: list[dict], key: str) -> float:
    r = [x for x in rows if not np.isnan(x[key])]
    return float(np.average([x[key] for x in r], weights=[x["n_hours"] for x in r])) if r else float("nan")


def _f(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def missed_days(have: set, now=None) -> list[date]:
    """Target days with no record. A day is missed iff its origin is after the first record's origin, its 10:00
    Chicago origin (the deadline) has already passed at `now`, and it has no record. Days after the last record
    count once their deadline has passed."""
    if not have:
        return []
    now = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    first_origin = baselines.decision_origin(min(have))
    out, d = [], min(have)
    while True:
        d = (pd.Timestamp(d) + pd.Timedelta(days=1)).date()
        origin = baselines.decision_origin(d)
        if origin > now:
            return out
        if origin > first_origin and d not in have:
            out.append(d)


def build_scorecard(records: list[dict], demand: pd.Series, now=None) -> str:
    scored = [{"rec": r, **score_record(r, demand)} for r in records]
    done = [s for s in scored if s["status"] == "scored"]
    pending = [s for s in scored if s["status"] != "scored"]
    have = {date.fromisoformat(r["target_day"]) for r in records}
    missed = missed_days(have, now)
    L_ = ["# Live day-ahead scorecard\n",
          "Model: Phase 3 LightGBM quantile (retrained at every run). Origin 10:00 America/Chicago on D-1; a record "
          "is saved only by a run between 09:15 and 10:00 Chicago time on D-1, so a day the job missed has no "
          "record. Actuals: EIA ERCO hourly demand. EIA's day-ahead forecast is not part of this record.\n",
          "## Counts\n",
          f"- Records: {len(records)}; scored: {len(done)}; waiting for actuals: {len(pending)}",
          f"- Missed days (no record, origin deadline passed): {len(missed)}\n",
          "## Rolling summary (scored days; hour-weighted)\n",
          "| window | days | hours | avg pinball | MASE | naive24 MASE | cov80 | cov90 |", "|---|---|---|---|---|---|---|---|"]
    for name, n in (("last 7 days", 7), ("last 30 days", 30), ("all", None)):
        w = done[-n:] if n else done
        if not w:
            L_.append(f"| {name} | 0 | 0 | n/a | n/a | n/a | n/a | n/a |")
            continue
        L_.append(f"| {name} | {len(w)} | {sum(x['n_hours'] for x in w)} | {_f(_wmean(w, 'avg_pinball'), 1)} | "
                  f"{_f(_wmean(w, 'mase'))} | {_f(_wmean(w, 'naive24_mase'))} | {_f(_wmean(w, 'coverage80'))} | "
                  f"{_f(_wmean(w, 'coverage90'))} |")
    L_ += ["\nnaive24 MASE is the seasonal-naive-24 forecast built from the same demand the model saw at that origin, "
           "on the same MASE scale; it is averaged over the days where it exists (not on the day after a "
           "spring-forward). Average pinball is over tau 0.1, 0.5, 0.9 (MWh/h). Coverage = share of hours inside "
           "q0.1-q0.9 (80%) and q0.05-q0.95 (90%).\n",
           "## Daily\n",
           "| target day | origin (Chicago) | hours | avg pinball | MASE | naive24 MASE | cov80 | cov90 | demand shortfall h | status |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for s in scored:
        r = s["rec"]
        sh = r["demand"]["shortfall_hours"]
        if s["status"] == "scored":
            L_.append(f"| {r['target_day']} | {r['origin_chicago'][:16]} | {s['n_hours']} | {_f(s['avg_pinball'], 1)} | "
                      f"{_f(s['mase'])} | {_f(s['naive24_mase'])} | {_f(s['coverage80'])} | {_f(s['coverage90'])} | {sh} | scored |")
        else:
            L_.append(f"| {r['target_day']} | {r['origin_chicago'][:16]} | {len(r['forecasts'])} | n/a | n/a | n/a | n/a | n/a | {sh} | "
                      f"waiting for actuals ({s['n_missing']} hours missing) |")
    L_.append("\n## Missed days\n")
    L_.append(", ".join(d.isoformat() for d in missed) if missed else "None.")
    return "\n".join(L_) + "\n"
