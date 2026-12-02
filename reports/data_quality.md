# Data quality report

Respondent `ERCO`, route `electricity/rto/region-data`, series codes: demand=`D`, day-ahead forecast=`DF`. Local timezone for derived columns: `America/Chicago`.

## 1. Coverage per series (EIA, hourly UTC)

| series | start | end | rows | missing_hours | duplicates |
|---|---|---|---|---|---|
| day_ahead_forecast | 2019-01-01 00:00 UTC | 2026-12-02 06:00 UTC | 69271 | 144 | 0 |
| demand | 2019-01-01 00:00 UTC | 2026-12-02 05:00 UTC | 69413 | 1 | 0 |

## 2. Missing values, duplicates, negative demand

| series | null_values | missing_hours | duplicate_timestamps | negative_values | zero_values |
|---|---|---|---|---|---|
| day_ahead_forecast | 0 | 144 | 0 | 0 | 0 |
| demand | 0 | 1 | 0 | 0 | 0 |

Gaps in `day_ahead_forecast` (5 contiguous gaps; first 20):

| first_missing | last_missing | hours |
|---|---|---|
| 2025-12-05 07:00 UTC | 2025-12-07 06:00 UTC | 48 |
| 2026-08-06 06:00 UTC | 2026-08-07 05:00 UTC | 24 |
| 2026-08-09 06:00 UTC | 2026-08-10 05:00 UTC | 24 |
| 2026-09-04 06:00 UTC | 2026-09-05 05:00 UTC | 24 |
| 2026-10-05 06:00 UTC | 2026-10-06 05:00 UTC | 24 |

Gaps in `demand` (1 contiguous gaps; first 20):

| first_missing | last_missing | hours |
|---|---|---|
| 2021-11-07 06:00 UTC | 2021-11-07 06:00 UTC | 1 |

## 3. Overlap: actual demand vs day-ahead forecast

- Overlap window: **2019-01-01 00:00 UTC -> 2026-12-02 05:00 UTC** (69414 hourly slots)
- Hours with both actual and forecast present: 69269
- Slots missing in demand: 1; missing in forecast: 144

- EIA/ERCOT day-ahead forecast vs actual (baseline to beat): MAE 1184 MWh, MAPE 2.40%, bias +236 MWh

## 4. Outliers (flagged, not dropped)

Rule: |x - median| > 4 x MAD within the same local hour-of-week (168 groups); MAD is the raw median absolute deviation (no 1.4826 scaling). Computed over the full history, so seasonal swings and multi-year load growth (no detrending) inflate flag counts, especially in recent years and on the high side; the flags are candidates for review, not errors.

| series | rows | outliers | pct | high | low |
|---|---|---|---|---|---|
| day_ahead_forecast | 69271 | 239 | 0.35% | 239 | 0 |
| demand | 69413 | 251 | 0.36% | 251 | 0 |

Outliers per local year:

| year | day_ahead_forecast | demand |
|---|---|---|
| 2021 | 20 | 0 |
| 2022 | 12 | 23 |
| 2023 | 3 | 0 |
| 2024 | 32 | 36 |
| 2025 | 98 | 85 |
| 2026 | 74 | 107 |

## 5. Daylight-saving time

### How EIA timestamps its data

- Route frequency `hourly` is documented as *'One data point for each hour in UTC time'* (`YYYY-MM-DD"T"HH24`); `local-hourly` as local time with a UTC offset (`YYYY-MM-DD"T"HH24TZH`).
- All timestamps here come from `hourly` (UTC), so they are monotonic with no DST ambiguity. They are stored as tz-aware UTC in `ts_utc`; `ts_local` is `ts_utc` converted to `America/Chicago`.
- Empirical check against the `local-hourly` variant of the same series (demand), requested for the 2024 DST days:

| day | local_hourly_rows | period_values | same_utc_instants_in_hourly | values_equal |
|---|---|---|---|---|
| spring_forward 2024-03-10 | 23 | 2024-03-10T00-06, 2024-03-10T23-05 | 23/23 | True |
| fall_back 2024-11-03 | 25 | 2024-11-03T00-05, 2024-11-03T23-06 | 25/25 | True |

Interpretation: the local-hourly series skips local hour 02 on spring-forward (offset jumps -06 -> -05) and repeats local hour 01 on fall-back (-05 then -06); mapped to UTC its instants and values are identical to the `hourly` series, so `hourly` periods are true UTC instants.

### Hours per DST-transition day in the UTC-normalised data (local calendar day)

`day_ahead_forecast`

| year | kind | local_date | hours_present | hours_expected | ok |
|---|---|---|---|---|---|
| 2019 | spring_forward | 2019-03-10 | 23 | 23 | True |
| 2019 | fall_back | 2019-11-03 | 25 | 25 | True |
| 2020 | spring_forward | 2020-03-08 | 23 | 23 | True |
| 2020 | fall_back | 2020-11-01 | 25 | 25 | True |
| 2021 | spring_forward | 2021-03-14 | 23 | 23 | True |
| 2021 | fall_back | 2021-11-07 | 25 | 25 | True |
| 2022 | spring_forward | 2022-03-13 | 23 | 23 | True |
| 2022 | fall_back | 2022-11-06 | 25 | 25 | True |
| 2023 | spring_forward | 2023-03-12 | 23 | 23 | True |
| 2023 | fall_back | 2023-11-05 | 25 | 25 | True |
| 2024 | spring_forward | 2024-03-10 | 23 | 23 | True |
| 2024 | fall_back | 2024-11-03 | 25 | 25 | True |
| 2025 | spring_forward | 2025-03-09 | 23 | 23 | True |
| 2025 | fall_back | 2025-11-02 | 25 | 25 | True |
| 2026 | spring_forward | 2026-03-08 | 23 | 23 | True |
| 2026 | fall_back | 2026-11-01 | 25 | 25 | True |

`demand`

| year | kind | local_date | hours_present | hours_expected | ok |
|---|---|---|---|---|---|
| 2019 | spring_forward | 2019-03-10 | 23 | 23 | True |
| 2019 | fall_back | 2019-11-03 | 25 | 25 | True |
| 2020 | spring_forward | 2020-03-08 | 23 | 23 | True |
| 2020 | fall_back | 2020-11-01 | 25 | 25 | True |
| 2021 | spring_forward | 2021-03-14 | 23 | 23 | True |
| 2021 | fall_back | 2021-11-07 | 24 | 25 | False |
| 2022 | spring_forward | 2022-03-13 | 23 | 23 | True |
| 2022 | fall_back | 2022-11-06 | 25 | 25 | True |
| 2023 | spring_forward | 2023-03-12 | 23 | 23 | True |
| 2023 | fall_back | 2023-11-05 | 25 | 25 | True |
| 2024 | spring_forward | 2024-03-10 | 23 | 23 | True |
| 2024 | fall_back | 2024-11-03 | 25 | 25 | True |
| 2025 | spring_forward | 2025-03-09 | 23 | 23 | True |
| 2025 | fall_back | 2025-11-02 | 25 | 25 | True |
| 2026 | spring_forward | 2026-03-08 | 23 | 23 | True |
| 2026 | fall_back | 2026-11-01 | 25 | 25 | True |

## 6. Weather (Open-Meteo)

Variables: temperature_2m, relative_humidity_2m, wind_speed_10m, shortwave_radiation. Three sources:

- `day_ahead` = **Previous Runs API** (`https://previous-runs-api.open-meteo.com/v1/forecast`), variables requested as `<var>_previous_day1` (24 h lead). **This is the training input.**
- `forecast` = Historical Forecast API, kept **only as a same-day comparison** (not a day-ahead input).
- `observed` = Historical Weather archive (EDA/QA only; must never be a forecast input).

| kind | city | start | end | first_complete_hour | rows | duplicates | missing_hours | hours_with_any_null | null_temperature_2m | null_relative_humidity_2m | null_wind_speed_10m | null_shortwave_radiation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| day_ahead | austin | 2024-01-01 00:00 UTC | 2026-12-01 23:00 UTC | 2024-01-19 12:00 UTC | 25584 | 0 | 0 | 444 | 444 | 444 | 444 | 444 |
| day_ahead | dallas | 2024-01-01 00:00 UTC | 2026-12-01 23:00 UTC | 2024-01-19 12:00 UTC | 25584 | 0 | 0 | 444 | 444 | 444 | 444 | 444 |
| day_ahead | houston | 2024-01-01 00:00 UTC | 2026-12-01 23:00 UTC | 2024-01-19 12:00 UTC | 25584 | 0 | 0 | 444 | 444 | 444 | 444 | 444 |
| day_ahead | san_antonio | 2024-01-01 00:00 UTC | 2026-12-01 23:00 UTC | 2024-01-19 12:00 UTC | 25584 | 0 | 0 | 444 | 444 | 444 | 444 | 444 |
| forecast (same-day comparison) | austin | 2022-01-01 00:00 UTC | 2026-12-01 23:00 UTC | 2022-01-01 00:00 UTC | 43104 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| forecast (same-day comparison) | dallas | 2022-01-01 00:00 UTC | 2026-12-01 23:00 UTC | 2022-01-01 00:00 UTC | 43104 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| forecast (same-day comparison) | houston | 2022-01-01 00:00 UTC | 2026-12-01 23:00 UTC | 2022-01-01 00:00 UTC | 43104 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| forecast (same-day comparison) | san_antonio | 2022-01-01 00:00 UTC | 2026-12-01 23:00 UTC | 2022-01-01 00:00 UTC | 43104 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| observed | austin | 2019-01-01 00:00 UTC | 2026-11-26 23:00 UTC | 2019-01-01 00:00 UTC | 69288 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| observed | dallas | 2019-01-01 00:00 UTC | 2026-11-26 23:00 UTC | 2019-01-01 00:00 UTC | 69288 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| observed | houston | 2019-01-01 00:00 UTC | 2026-11-26 23:00 UTC | 2019-01-01 00:00 UTC | 69288 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| observed | san_antonio | 2019-01-01 00:00 UTC | 2026-11-26 23:00 UTC | 2019-01-01 00:00 UTC | 69288 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

### Day-ahead training window

- Requested start 2024-01-01, but the Previous Runs API returns only nulls before 2024-01-19 12:00 UTC (identical for all 4 cities). Training window therefore starts at **2024-01-20 00:00 UTC** (`config.TRAIN_START`).
- Null hours before that date: 444 per city; null values on/after it: 0.

Open-Meteo request parameters, observed and same-day comparison (besides lat/lon/start/end): `hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,shortwave_radiation`, `timezone=UTC`, `timeformat=iso8601`, `temperature_unit=celsius`, `wind_speed_unit=kmh`

Day-ahead request parameters: `hourly=temperature_2m_previous_day1,relative_humidity_2m_previous_day1,wind_speed_10m_previous_day1,shortwave_radiation_previous_day1`, `timezone=UTC`, `timeformat=iso8601`, `temperature_unit=celsius`, `wind_speed_unit=kmh`

Coordinates: houston (29.7604, -95.3698), dallas (32.7767, -96.797), san_antonio (29.4241, -98.4936), austin (30.2672, -97.7431)
