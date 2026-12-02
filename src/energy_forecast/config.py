"""Central configuration: paths, EIA route/series codes, weather locations and API parameters."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_EIA = DATA_DIR / "raw" / "eia"
RAW_WEATHER = DATA_DIR / "raw" / "weather"
PROCESSED = DATA_DIR / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

# --- EIA API v2 -------------------------------------------------------------
EIA_BASE = "https://api.eia.gov/v2"
# Confirmed 2026-12-02 by GET {EIA_BASE}/electricity/rto (lists child routes, incl. 'region-data').
EIA_ROUTE = "electricity/rto/region-data"
# Confirmed 2026-12-02 by GET {EIA_BASE}/electricity/rto/region-data/facet/respondent
# -> {'id': 'ERCO', 'name': 'Electric Reliability Council of Texas, Inc.'}
EIA_RESPONDENT = "ERCO"
# Confirmed 2026-12-02 by GET {EIA_BASE}/electricity/rto/region-data/facet/type
# -> D = 'Demand', DF = 'Day-ahead demand forecast' (also NG, TI; not used here).
EIA_TYPE_DEMAND = "D"
EIA_TYPE_DAY_AHEAD_FORECAST = "DF"
EIA_SERIES = {"demand": EIA_TYPE_DEMAND, "day_ahead_forecast": EIA_TYPE_DAY_AHEAD_FORECAST}
# Confirmed 2026-12-02 by sorted query (period asc, length=1..3) on type=DF, respondent=ERCO:
# first DF row is 2019-01-01T00 (UTC). Route metadata startPeriod is also 2019-01-01T00.
EIA_START = "2019-01-01T00"
# Hard JSON cap per request, from the API's own 'incomplete return' warning (confirmed 2026-12-02).
EIA_PAGE_SIZE = 5000
# Confirmed 2026-12-02 from route metadata: 'hourly' = UTC (YYYY-MM-DD"T"HH24);
# 'local-hourly' = local time with offset (YYYY-MM-DD"T"HH24TZH).
EIA_FREQ_UTC = "hourly"
EIA_FREQ_LOCAL = "local-hourly"

TIMEZONE = "America/Chicago"  # ERCOT / Central Time, used for the local-time column

# --- Open-Meteo -------------------------------------------------------------
# SAME-DAY COMPARISON ONLY (stitched short-lead hours of successive runs); not a day-ahead input.
OM_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
# Observed (reanalysis). Used ONLY for EDA / QA, never as a forecast input.
OM_OBSERVED_URL = "https://archive-api.open-meteo.com/v1/archive"
# Day-ahead weather (training inputs): Open-Meteo Previous Runs API. Each hourly variable is requested as
# '<var>_previous_day1' = the value forecast by the model run issued 1 day (24 h lead) earlier. Probed 2026-12-02:
# HTTP 200, values are null until 2024-01-19 12:00 UTC (Houston), so data does NOT start at 2024-01-01.
OM_PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
OM_LEAD_SUFFIX = "_previous_day1"
OM_DAY_AHEAD_START = "2024-01-01"  # requested start; first non-null data is later (see TRAIN_START)
# Training window start: first UTC midnight at which all 4 cities have non-null day-ahead weather
# (set from the ingested data; see reports/data_quality.md section 6).
TRAIN_START = "2024-01-20"
# The Historical Forecast API pull below is kept ONLY as a labeled same-day comparison, not a training input.
OM_FORECAST_START = "2022-01-01"
OM_OBSERVED_START = "2019-01-01"
OM_OBSERVED_LAG_DAYS = 6  # reanalysis archive lags real time by several days
OM_HOURLY_VARS = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m", "shortwave_radiation"]
# Exact request parameters sent (besides latitude/longitude/start_date/end_date):
OM_PARAMS = {
    "hourly": ",".join(OM_HOURLY_VARS),
    "timezone": "UTC",
    "timeformat": "iso8601",
    "temperature_unit": "celsius",
    "wind_speed_unit": "kmh",  # API default, made explicit
}
# Exact params for the day-ahead (Previous Runs) request, besides latitude/longitude/start_date/end_date:
OM_PARAMS_DAY_AHEAD = {**OM_PARAMS, "hourly": ",".join(v + OM_LEAD_SUFFIX for v in OM_HOURLY_VARS)}
CITIES = {  # (latitude, longitude) decimal degrees, city centres
    "houston": (29.7604, -95.3698),
    "dallas": (32.7767, -96.7970),
    "san_antonio": (29.4241, -98.4936),
    "austin": (30.2672, -97.7431),
}

# Population weights for the weighted temperature (Phase 3). Source: US Census Bureau, Vintage 2023 Metropolitan
# and Micropolitan Statistical Area population estimates, file
# https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/metro/totals/cbsa-est2023-alldata.csv
# column ESTIMATESBASE2020 (the April 1, 2020 estimates base, which is built from the 2020 Census count),
# read 2026-12-02. These are 2023 CBSA delineations, so they differ slightly from the 2020 delineations.
CITY_POPULATION_SOURCE = ("https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/metro/totals/"
                          "cbsa-est2023-alldata.csv (ESTIMATESBASE2020)")
CITY_POPULATION = {
    "houston": 7_149_604,      # CBSA 26420 Houston-Pasadena-The Woodlands, TX
    "dallas": 7_637_398,       # CBSA 19100 Dallas-Fort Worth-Arlington, TX
    "san_antonio": 2_558_115,  # CBSA 41700 San Antonio-New Braunfels, TX
    "austin": 2_283_379,       # CBSA 12420 Austin-Round Rock-San Marcos, TX
}
