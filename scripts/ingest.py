"""Ingest EIA (ERCO demand + day-ahead forecast) and Open-Meteo (forecast + observed) data.

Raw JSON is cached under data/raw/; tidy parquet under data/processed/.
Usage: uv run python scripts/ingest.py [--refresh] [--skip-eia] [--skip-weather]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_forecast import config, eia, weather  # noqa: E402

# DST probe days (local-hourly series; start/end use the API's 'YYYY-MM-DDTHH-TZH' format).
DST_PROBES = {
    "spring_forward_2024-03-10": ("2024-03-10T00-06", "2024-03-10T23-05"),
    "fall_back_2024-11-03": ("2024-11-03T00-05", "2024-11-03T23-06"),
}


def ingest_eia(refresh: bool) -> None:
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    meta_dir = config.RAW_EIA / "_metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    (meta_dir / "route.json").write_text(json.dumps(eia.fetch_metadata()))
    (meta_dir / "facet_type.json").write_text(json.dumps(eia.fetch_facet_values("type")))
    (meta_dir / "facet_respondent.json").write_text(json.dumps(eia.fetch_facet_values("respondent")))

    frames = []
    for name, code in config.EIA_SERIES.items():
        df = eia.fetch_series(code, refresh=refresh)
        df["series"] = name
        frames.append(df)
        print(f"EIA {name} ({code}): {len(df)} rows, {df.ts_utc.min()} -> {df.ts_utc.max()}")
    pd_all = pd.concat(frames, ignore_index=True)
    pd_all.to_parquet(config.PROCESSED / "eia_hourly.parquet", index=False)

    probes = []
    for label, (s, e) in DST_PROBES.items():
        df = eia.fetch_series(config.EIA_TYPE_DEMAND, start=s, end=e, frequency=config.EIA_FREQ_LOCAL,
                              refresh=refresh, cache_dir=config.RAW_EIA / "local_probe")
        df["probe"] = label
        probes.append(df)
        print(f"EIA local-hourly probe {label}: {len(df)} rows")
    pd.concat(probes, ignore_index=True).to_parquet(
        config.PROCESSED / "eia_local_dst_probe.parquet", index=False)


def ingest_weather(refresh: bool) -> None:
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    for kind in weather.KINDS:  # day_ahead, forecast (same-day), observed
        df = weather.fetch_all(kind, refresh=refresh)
        df.to_parquet(config.PROCESSED / f"weather_{kind}.parquet", index=False)
        print(f"weather {kind}: {len(df)} rows, {df.ts_utc.min()} -> {df.ts_utc.max()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="ignore the raw cache and re-download")
    ap.add_argument("--skip-eia", action="store_true")
    ap.add_argument("--skip-weather", action="store_true")
    a = ap.parse_args()
    if not a.skip_eia:
        ingest_eia(a.refresh)
    if not a.skip_weather:
        ingest_weather(a.refresh)
    log = {"eia": eia.RATE_LOG, "open_meteo": weather.RATE_LOG}
    (config.RAW_EIA.parent / "rate_limit_log.json").write_text(json.dumps(log, indent=1))
    for k, v in log.items():
        statuses = sorted({e["status"] for e in v})
        print(f"{k}: {len(v)} HTTP calls, statuses seen {statuses}; "
              f"rate-limit headers {sorted({h for e in v for h in e if h not in ('status', 'path')}) or 'none'}")


if __name__ == "__main__":
    main()
