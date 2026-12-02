# Baselines at the real decision time (Phase 2 addendum)

**This file replaces the earlier midnight-origin version** (forecast issued 00:00 Chicago on day D, DF treated as available). The origin is now 10:00 America/Chicago on D-1, with an explicit 1-hour data lag. Models, 365-day window, monthly refit schedule and metrics are unchanged.

Decision time, all tables: **10:00 America/Chicago on D-1** = **21:30 IST in winter (CST, UTC-06:00)** or **20:30 IST in summer (CDT, UTC-05:00)**; IST is UTC+05:30. All stored timestamps are UTC; the deadline is computed in America/Chicago so DST shifts are applied per day.

## 1. Sources and evidence

### ERCOT day-ahead market close
- ERCOT Day-Ahead Market training slides (seen as a search result: [2025 Day-Ahead Market Operations](https://www.ercot.com/files/docs/2025/08/22/2025_10-Day-Ahead-Market-Operations.pdf)) show QSEs submitting DAM inputs by **10:00 on the day before the Operating Day**, results about 13:30. ERCOT Nodal Protocols Section 4 ([DOCX](https://www.ercot.com/files/docs/2024/06/28/04-071026_Nodal.docx)) let ERCOT revise the DAM deadline when necessary; ERCOT's [Recent Timeline Deviations](https://www.ercot.com/files/docs/2026/09/04/6.3-Day-Ahead-Market-Recent-Timeline-Deviations.pdf) lists one extension (2026-06-18, to 13:45).
- **Caveat:** ercot.com returned HTTP 403 to my fetcher, so I could not read these documents. The 10:00 time rests on search-result excerpts, not a quoted protocol clause, and the time zone (Central Prevailing Time) is ERCOT convention, not quoted. Please check Protocols Section 4. Extension days are not modelled: 10:00 is used every day.

### EIA DF vintage for day D
- Data in `data/` (pulled about 06:36 UTC on 2026-12-02): last DF period 2026-12-02 06:00 UTC, last demand period 2026-12-02 05:00 UTC. DF extends one hour beyond actuals, not a day.
- Live probe at the start of this run: 2026-12-02 08:44 UTC = 02:44 CST Chicago: latest D period 2026-12-02T08, latest DF period 2026-12-02T06 (both UTC).
- Live probe at the end of this run: 2026-12-02 09:46 UTC = 03:46 CST Chicago: latest D period 2026-12-02T08, latest DF period 2026-12-02T06 (both UTC).
- Reading: the API shows DF only for hours that have begun, posted in batches. The vintage for day D is **not visible at 10:00 on D-1**. Docs (web search; current 2026 text not read): EIA's archived 2016 guide says the day-ahead forecast for the current day is available after 8:30 am Eastern that day; archived EIA-930 instructions say the daily file, due 7:00 am Eastern, holds yesterday's forecast for today. The underlying forecast may exist on D-1, but EIA does not expose it by then, so DF is a **same-day benchmark** and never a model input.

## 2. Input rules

- Origin for target day D: 10:00 America/Chicago on D-1. Target: the hours of local day D. Leads observed: 14 to 38 h (14 to 37 h on 24-hour days; the 23-hour and 25-hour DST days end at 36 and 38).
- **Lag rule:** an actual-demand hour is usable only if its end is at least 1 hour before the origin. EIA periods are treated as hour-beginning, so the last usable stamp is origin minus 2 h (08:00-09:00 Chicago on D-1). If periods were hour-ending, one more hour would be admitted; I chose the stricter reading.
- **Seasonal naive:** per target hour, the most recent same local wall-clock hour (1-day steps for 24, 7-day steps for 168) whose stamp is usable.
- **AutoETS / MSTL:** fit on the 365-day window ending at the last usable hour; forecast steps counted from it.
- **DF:** never read after the origin; DF history in `origin_inputs` is cut at the last usable hour.

### Seasonal-naive fallback to an older day

| model | evaluated hours | newest candidate day | older day | share older | origins with any older-day hour | decision time |
|---|---|---|---|---|---|---|
| naive 24 | 25056 | 9396 | 15660 | 62.5% | 1044 of 1044 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| naive 168 | 25056 | 25056 | 0 | 0.0% | 0 of 1044 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |

naive 24 depth counts (k = days back: hours): {1: 9396, 2: 15660}. Hours of D-1 later than 08:00 local are not yet usable at the origin, so those target hours use D-2 (effective lag 48 h).

## 3. Models

- `AutoETS(season_length=24, model='ZZZ')` (selects a non-seasonal model on this data), `AutoETS(..., model='ZZA')`, `MSTL(season_length=[24, 168])`; statsforecast 2.0.3; 80% and 90% intervals (AutoETS analytic Gaussian; MSTL from its trend forecaster, so too narrow).
- Refit on the first evaluation day of each month (36 refits, 2024-01-20 to 2026-12-01); other days run the fitted model forward over the history usable at that day's decision time.
- Quantiles q0.05, q0.1, q0.5, q0.9, q0.95 from lo90, lo80, mean, hi80, hi90. Point models are degenerate (CRPS = MAE, avg pinball = MAE/2, no coverage). CRPS = 2 x midpoint-rule-weighted pinball over the 5 levels (weights 0.075, 0.225, 0.4, 0.225, 0.075). MASE scale: in-sample MAE of naive-24 over the 365 days ending at the last usable hour of each origin; hours weighted equally.

## 4. Window, hours scored and dropped

- Local days **2024-01-20 to 2026-12-01** (1047 origins, 25128 hours). Actual demand missing: 0 hours.
- A model's origin is not evaluated if any input is missing (nothing is filled); scoring uses only hours where every model has a value.

| model | origins not evaluated | hours | reason | decision time |
|---|---|---|---|---|
| eia_df | 11 | 264 | EIA has no DF value for at least one hour of the day | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| naive24 | 3 | 72 | a source hour is nonexistent (day after spring-forward) or missing | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| naive168 | 3 | 72 | a source hour is nonexistent (7 days after spring-forward) or missing | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| autoets | 0 | 0 | - | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| autoets_zza | 0 | 0 | - | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| mstl | 0 | 0 | - | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |

**Hours scored: 24720. Hours removed: 408 of 25128.**

## 5. Metrics (common hours only)

### 5a. Models against the EIA DF same-day benchmark

DF is **not available at 10:00 on D-1**; this shows how far each decision-time forecast is from one that cannot be used at decision time. d_* = model minus DF (negative = better).

| model | MASE | avg pinball | CRPS | cov80 | cov90 | d_MASE | d_pinball | d_CRPS | decision time |
|---|---|---|---|---|---|---|---|---|---|
| EIA DF (SAME-DAY benchmark, not available at decision time) | 0.4851 | 580.9 | 1161.8 | n/a | n/a | 0.0000 | 0.0 | 0.0 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| Seasonal naive 24 (day-ahead, lag rule) | 1.2996 | 1553.6 | 3107.3 | n/a | n/a | 0.8145 | 972.7 | 1945.4 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| Seasonal naive 168 (day-ahead, lag rule) | 1.8954 | 2270.3 | 4540.6 | n/a | n/a | 1.4103 | 1689.4 | 3378.8 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| AutoETS default ZZZ (day-ahead) | 3.3228 | 2579.7 | 5211.3 | 0.769 | 0.853 | 2.8378 | 1998.8 | 4049.5 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| AutoETS seasonal ZZA (day-ahead) | 1.3435 | 1090.3 | 2200.0 | 0.708 | 0.798 | 0.8585 | 509.4 | 1038.2 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| MSTL 24+168 (day-ahead) | 1.3718 | 1125.4 | 2270.4 | 0.662 | 0.762 | 0.8867 | 544.5 | 1108.6 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |

### 5b. Models against seasonal naive 24 (the baseline usable at decision time)

d_* = model minus naive 24 (negative = better).

| model | MASE | avg pinball | CRPS | cov80 | cov90 | d_MASE | d_pinball | d_CRPS | decision time |
|---|---|---|---|---|---|---|---|---|---|
| EIA DF (SAME-DAY benchmark, not available at decision time) | 0.4851 | 580.9 | 1161.8 | n/a | n/a | -0.8145 | -972.7 | -1945.4 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| Seasonal naive 24 (day-ahead, lag rule) | 1.2996 | 1553.6 | 3107.3 | n/a | n/a | 0.0000 | 0.0 | 0.0 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| Seasonal naive 168 (day-ahead, lag rule) | 1.8954 | 2270.3 | 4540.6 | n/a | n/a | 0.5958 | 716.7 | 1433.4 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| AutoETS default ZZZ (day-ahead) | 3.3228 | 2579.7 | 5211.3 | 0.769 | 0.853 | 2.0233 | 1026.1 | 2104.1 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| AutoETS seasonal ZZA (day-ahead) | 1.3435 | 1090.3 | 2200.0 | 0.708 | 0.798 | 0.0440 | -463.3 | -907.2 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| MSTL 24+168 (day-ahead) | 1.3718 | 1125.4 | 2270.4 | 0.662 | 0.762 | 0.0722 | -428.2 | -836.8 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |

Coverage has no DF or naive counterpart, so no coverage differences are given.

## 6. Change from the midnight-origin run

| model | MASE old (midnight origin) | MASE new | avg pinball old | avg pinball new | decision time (new) |
|---|---|---|---|---|---|
| eia_df | 0.4850 | 0.4851 | 580.9 | 580.9 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| naive24 | 0.9860 | 1.2996 | 1179.4 | 1553.6 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| naive168 | 1.8950 | 1.8954 | 2270.3 | 2270.3 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| autoets | 2.4323 | 3.3228 | 1885.0 | 2579.7 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| autoets_zza | 0.9830 | 1.3435 | 778.7 | 1090.3 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| mstl | 0.8550 | 1.3718 | 700.1 | 1125.4 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |

## 7. Runtime

Total wall time 61.4 min (8 worker processes). Seconds per model, summed over workers (fit + forward for statsforecast models; CPU-seconds, so the sum exceeds wall time):

| model / step | seconds | decision time |
|---|---|---|
| autoets | 3612 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| autoets_zza | 2243 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| mstl | 20497 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
| naive_df_and_scale | 15 | 10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT) |
