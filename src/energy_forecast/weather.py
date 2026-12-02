"""Open-Meteo client: archived forecasts (training inputs) and observed weather (QA/EDA only)."""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from . import config

KINDS = {
    "day_ahead": config.OM_PREVIOUS_RUNS_URL,  # Previous Runs API, 24 h lead: training inputs
    "forecast": config.OM_FORECAST_URL,   # Historical Forecast API: labeled same-day comparison only
    "observed": config.OM_OBSERVED_URL,   # Historical Weather API: observed/reanalysis
}
RATE_LOG: list[dict] = []
_SESSION = requests.Session()


def build_params(city: str, start: str, end: str) -> dict:
    lat, lon = config.CITIES[city]
    return {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, **config.OM_PARAMS}


def build_params_for(kind: str, city: str, start: str, end: str) -> dict:
    p = build_params(city, start, end)
    if kind == "day_ahead":
        p.update(config.OM_PARAMS_DAY_AHEAD)
    return p


def parse_response(payload: dict, city: str, kind: str) -> pd.DataFrame:
    """Parse an Open-Meteo hourly payload into DataFrame[ts_utc, city, kind, <vars>]."""
    h = payload["hourly"]
    df = pd.DataFrame({"ts_utc": pd.to_datetime(h["time"], utc=True)})
    for v in config.OM_HOURLY_VARS:
        raw = h.get(v + config.OM_LEAD_SUFFIX, h.get(v))  # day-ahead payloads carry the lead suffix
        df[v] = pd.to_numeric(pd.Series(raw if raw is not None else [None] * len(df)), errors="coerce")
    df.insert(1, "city", city)
    df.insert(2, "kind", kind)
    return df


def _request(url: str, params: dict, retries: int = 6) -> dict:
    r = None
    for attempt in range(retries):
        try:
            r = _SESSION.get(url, params=params, timeout=300)
        except requests.exceptions.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        RATE_LOG.append({"status": r.status_code, **{h: v for h, v in r.headers.items() if "ratelimit" in h.lower()}})
        if r.status_code == 429:
            time.sleep(min(90, 15 * (attempt + 1)))
            continue
        if r.status_code >= 500:
            time.sleep(5 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    if r is not None:
        r.raise_for_status()
    raise RuntimeError(f"Open-Meteo request failed after {retries} attempts")


def fetch_chunk(kind: str, city: str, start: str, end: str, refresh: bool = False) -> pd.DataFrame:
    cache = config.RAW_WEATHER / kind / f"{city}_{start}_{end}.json"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists() and not refresh:
        payload = json.loads(cache.read_text())
    else:
        payload = _request(KINDS[kind], build_params_for(kind, city, start, end))
        cache.write_text(json.dumps(payload))
    return parse_response(payload, city, kind)


def year_chunks(start: str, end: str) -> list[tuple[str, str]]:
    s, e = date.fromisoformat(start), date.fromisoformat(end)
    out = []
    for y in range(s.year, e.year + 1):
        a, b = max(s, date(y, 1, 1)), min(e, date(y, 12, 31))
        out.append((a.isoformat(), b.isoformat()))
    return out


def default_end(kind: str, today: date | None = None) -> str:
    today = today or date.today()
    lag = 1 if kind in ("forecast", "day_ahead") else config.OM_OBSERVED_LAG_DAYS
    return (today - timedelta(days=lag)).isoformat()


def fetch_all(kind: str, refresh: bool = False, workers: int = 4) -> pd.DataFrame:
    start = {"forecast": config.OM_FORECAST_START, "observed": config.OM_OBSERVED_START,
             "day_ahead": config.OM_DAY_AHEAD_START}[kind]
    end = default_end(kind)
    jobs = [(kind, c, a, b, refresh) for c in config.CITIES for a, b in year_chunks(start, end)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        frames = list(ex.map(lambda j: fetch_chunk(*j), jobs))
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["city", "ts_utc"]).reset_index(drop=True)
