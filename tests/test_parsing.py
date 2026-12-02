import json
from pathlib import Path

import pandas as pd

from energy_forecast import config, eia, weather

FIX = Path(__file__).parent / "fixtures"


def load(name):
    return json.loads((FIX / name).read_text())


def test_eia_parse_utc_hourly():
    df = eia.parse_response(load("eia_sample.json"))
    assert list(df.columns) == ["period_raw", "ts_utc", "respondent", "type", "value"]
    assert len(df) == 5
    assert str(df.ts_utc.dt.tz) == "UTC"
    assert df.ts_utc.iloc[0] == pd.Timestamp("2019-01-01 00:00", tz="UTC")
    assert df.value.iloc[0] == 38397.0 and df.value.dtype == "float64"
    assert pd.isna(df.value.iloc[-1])  # null value preserved as NaN
    assert set(df.respondent) == {"ERCO"} and set(df.type) == {"D"}


def test_eia_parse_empty_page():
    df = eia.parse_response({"response": {"total": "0", "data": []}})
    assert df.empty and list(df.columns) == ["period_raw", "ts_utc", "respondent", "type", "value"]


def test_eia_parse_local_hourly_converts_offset_to_utc():
    df = eia.parse_response(load("eia_local_sample.json"), config.EIA_FREQ_LOCAL)
    # local 00:00 CST (-06) = 06:00Z ; local 01:00 CST = 07:00Z ; local 03:00 CDT (-05) = 08:00Z
    assert list(df.ts_utc) == [pd.Timestamp(f"2024-03-10 {h}:00", tz="UTC") for h in ("06", "07", "08")]


def test_open_meteo_parse():
    df = weather.parse_response(load("open_meteo_sample.json"), "houston", "forecast")
    assert list(df.columns) == ["ts_utc", "city", "kind", *config.OM_HOURLY_VARS]
    assert len(df) == 3 and set(df.city) == {"houston"} and set(df.kind) == {"forecast"}
    assert str(df.ts_utc.dt.tz) == "UTC"
    assert df.temperature_2m.iloc[0] == 23.1 and pd.isna(df.temperature_2m.iloc[2])


def test_open_meteo_params_are_explicit():
    p = weather.build_params("austin", "2022-01-01", "2022-12-31")
    assert (p["latitude"], p["longitude"]) == config.CITIES["austin"]
    assert p["timezone"] == "UTC" and p["hourly"].split(",") == config.OM_HOURLY_VARS


def test_year_chunks_cover_range_without_overlap():
    ch = weather.year_chunks("2022-01-01", "2024-03-05")
    assert ch == [("2022-01-01", "2022-12-31"), ("2023-01-01", "2023-12-31"), ("2024-01-01", "2024-03-05")]


def test_config_codes():
    assert config.EIA_RESPONDENT == "ERCO"
    assert (config.EIA_TYPE_DEMAND, config.EIA_TYPE_DAY_AHEAD_FORECAST) == ("D", "DF")


def test_day_ahead_parse_strips_lead_suffix_and_params():
    sfx = config.OM_LEAD_SUFFIX
    payload = load("open_meteo_sample.json")
    payload["hourly"] = {"time": payload["hourly"]["time"],
                         **{v + sfx: [None, 1.5, 2.5] for v in config.OM_HOURLY_VARS}}
    df = weather.parse_response(payload, "dallas", "day_ahead")
    assert list(df.columns) == ["ts_utc", "city", "kind", *config.OM_HOURLY_VARS]
    assert pd.isna(df.temperature_2m.iloc[0]) and df.temperature_2m.iloc[1] == 1.5
    p = weather.build_params_for("day_ahead", "dallas", "2024-01-01", "2024-12-31")
    assert p["hourly"].split(",") == [v + sfx for v in config.OM_HOURLY_VARS]
    assert weather.build_params_for("forecast", "dallas", "2024-01-01", "2024-12-31")["hourly"] == config.OM_PARAMS["hourly"]
    assert weather.KINDS["day_ahead"] == "https://previous-runs-api.open-meteo.com/v1/forecast"
