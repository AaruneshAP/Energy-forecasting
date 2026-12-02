"""EIA API v2 client: metadata, paginated fetch with raw-JSON cache, response parsing."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

from . import config

_SESSION = requests.Session()
RATE_LOG: list[dict] = []  # observed rate-limit-ish headers, one entry per HTTP call
_LOCAL_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})T(\d{2})([+-]\d{2})$")


def api_key() -> str:
    load_dotenv(config.ROOT / ".env")
    key = os.environ.get("EIA_API_KEY", "").strip()
    if not key:
        raise RuntimeError("EIA_API_KEY missing: put it in .env (see .env.example)")
    return key


def _scrub(obj, key: str):
    """Make sure the key never lands in cached JSON."""
    text = json.dumps(obj)
    return json.loads(text.replace(key, "<REDACTED>")) if key in text else obj


def _get(path: str, params: dict, retries: int = 5) -> requests.Response:
    key = api_key()
    url = f"{config.EIA_BASE}/{path.strip('/')}/"
    r = None
    for attempt in range(retries):
        try:
            r = _SESSION.get(url, params={**params, "api_key": key}, timeout=120)
        except requests.exceptions.RequestException:
            time.sleep(min(60, 2 ** attempt * 2))
            r = None
            continue
        RATE_LOG.append({"status": r.status_code, "path": path, **{
            h: v for h, v in r.headers.items()
            if any(w in h.lower() for w in ("ratelimit", "rate-limit", "retry-after"))}})
        if r.status_code in (429, 500, 502, 503, 504):
            time.sleep(min(60, 2 ** attempt * 2))
            continue
        r.raise_for_status()
        return r
    if r is None:
        raise RuntimeError(f"EIA request to {path} failed after {retries} attempts (network errors)")
    r.raise_for_status()
    return r


def fetch_metadata(route: str = config.EIA_ROUTE) -> dict:
    return _scrub(_get(route, {}).json(), api_key())


def fetch_facet_values(facet: str, route: str = config.EIA_ROUTE) -> list[dict]:
    return _get(f"{route}/facet/{facet}", {}).json()["response"]["facets"]


def _parse_local_period(s: pd.Series) -> pd.Series:
    """'2024-03-10T01-06' (local hour + UTC offset) -> UTC timestamps."""
    def conv(v: str) -> str:
        m = _LOCAL_RE.match(v)
        if not m:
            raise ValueError(f"unexpected local-hourly period: {v!r}")
        d, h, off = m.groups()
        return f"{d}T{h}:00:00{off}:00"
    return pd.to_datetime(s.map(conv), utc=True)


def parse_response(payload: dict, frequency: str = config.EIA_FREQ_UTC) -> pd.DataFrame:
    """Parse one EIA JSON page into DataFrame[period_raw, ts_utc, respondent, type, value].

    'hourly' periods are UTC ('YYYY-MM-DDTHH'). 'local-hourly' periods carry a UTC offset
    ('YYYY-MM-DDTHH-06') and are converted to UTC.
    """
    rows = payload.get("response", {}).get("data", [])
    cols = ["period_raw", "ts_utc", "respondent", "type", "value"]
    if not rows:
        return pd.DataFrame({
            "period_raw": pd.Series(dtype="object"),
            "ts_utc": pd.Series(dtype="datetime64[ns, UTC]"),
            "respondent": pd.Series(dtype="object"),
            "type": pd.Series(dtype="object"),
            "value": pd.Series(dtype="float64"),
        })[cols]
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "period_raw": df["period"],
        "respondent": df["respondent"],
        "type": df["type"],
        "value": pd.to_numeric(df["value"], errors="coerce"),
    })
    if frequency == config.EIA_FREQ_LOCAL:
        out["ts_utc"] = _parse_local_period(df["period"])
    else:
        out["ts_utc"] = pd.to_datetime(df["period"], format="%Y-%m-%dT%H", utc=True)
    return out[cols]


def fetch_series(type_code: str, start: str = config.EIA_START, end: str | None = None,
                 frequency: str = config.EIA_FREQ_UTC, refresh: bool = False,
                 cache_dir: Path | None = None) -> pd.DataFrame:
    """Fetch every page for one series (respondent ERCO), caching raw JSON per page."""
    cache_dir = cache_dir or config.RAW_EIA
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = api_key()
    frames, offset = [], 0
    while True:
        tag = f"{frequency}_{type_code}_{start}_{end or 'latest'}_off{offset}"
        f = cache_dir / f"{tag}.json"
        if f.exists() and not refresh:
            payload = json.loads(f.read_text())
        else:
            params = {
                "frequency": frequency, "data[0]": "value",
                "facets[respondent][]": config.EIA_RESPONDENT, "facets[type][]": type_code,
                "start": start, "sort[0][column]": "period", "sort[0][direction]": "asc",
                "offset": offset, "length": config.EIA_PAGE_SIZE,
            }
            if end:
                params["end"] = end
            payload = _scrub(_get(config.EIA_ROUTE + "/data", params).json(), key)
            f.write_text(json.dumps(payload))
        df = parse_response(payload, frequency)
        frames.append(df)
        total = int(payload["response"].get("total", 0))
        offset += config.EIA_PAGE_SIZE
        if len(df) == 0 or offset >= total:
            break
    return pd.concat(frames, ignore_index=True)
