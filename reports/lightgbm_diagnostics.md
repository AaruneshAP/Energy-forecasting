# LightGBM diagnostics (Phase 3 fix-up)

Evaluation hours: 16344 (2025-01-20 to 2026-12-01). Crossing = raw quantile forecast of the lower level is strictly above the next level's, before sorting. No model change was made to reduce it.

## 1. Quantile crossing

### By adjacent pair

| pair | hours crossed | rate |
|---|---|---|
| q0.05/0.1 | 1731 | 10.59% |
| q0.1/0.5 | 416 | 2.55% |
| q0.5/0.9 | 393 | 2.40% |
| q0.9/0.95 | 2691 | 16.46% |
| any pair (row not monotone) | 5048 | 30.89% |

Largest single violation per crossed row (MWh/h): median 389, 95th percentile 1688, max 5602. For scale, the mean actual demand is 57333.

### By local hour

| local hour | hours | q0.05/0.1 | q0.1/0.5 | q0.5/0.9 | q0.9/0.95 | any |
|---|---|---|---|---|---|---|
| 0 | 681 | 5.7% | 1.0% | 2.3% | 22.3% | 30.5% |
| 1 | 683 | 9.7% | 1.5% | 1.8% | 17.3% | 29.0% |
| 2 | 679 | 13.8% | 1.9% | 1.9% | 9.0% | 26.2% |
| 3 | 681 | 17.3% | 3.4% | 0.9% | 7.3% | 28.3% |
| 4 | 681 | 21.3% | 4.3% | 1.5% | 6.6% | 32.6% |
| 5 | 681 | 20.9% | 4.4% | 1.9% | 5.4% | 30.8% |
| 6 | 681 | 17.3% | 2.3% | 2.8% | 8.7% | 30.0% |
| 7 | 681 | 12.2% | 2.1% | 2.9% | 9.0% | 25.4% |
| 8 | 681 | 10.9% | 2.1% | 2.1% | 10.6% | 24.5% |
| 9 | 681 | 10.1% | 2.5% | 1.8% | 11.5% | 24.7% |
| 10 | 681 | 9.8% | 3.1% | 1.3% | 12.0% | 26.1% |
| 11 | 681 | 12.0% | 3.7% | 2.3% | 10.7% | 27.5% |
| 12 | 681 | 12.9% | 3.5% | 2.6% | 13.5% | 31.4% |
| 13 | 681 | 12.0% | 3.7% | 2.6% | 16.7% | 33.2% |
| 14 | 681 | 11.9% | 3.8% | 2.6% | 19.4% | 35.7% |
| 15 | 681 | 11.6% | 4.1% | 3.2% | 23.6% | 41.3% |
| 16 | 681 | 8.4% | 3.2% | 3.2% | 27.0% | 40.2% |
| 17 | 681 | 6.2% | 1.8% | 3.5% | 27.6% | 37.6% |
| 18 | 681 | 5.3% | 2.2% | 2.8% | 28.3% | 37.3% |
| 19 | 681 | 4.0% | 1.6% | 3.1% | 27.6% | 34.7% |
| 20 | 681 | 3.7% | 1.2% | 2.2% | 24.7% | 30.7% |
| 21 | 681 | 3.7% | 1.0% | 3.1% | 21.0% | 28.2% |
| 22 | 681 | 4.3% | 0.7% | 3.5% | 19.2% | 27.2% |
| 23 | 681 | 9.3% | 2.1% | 1.6% | 16.0% | 28.2% |

### By month

| month | hours | q0.05/0.1 | q0.1/0.5 | q0.5/0.9 | q0.9/0.95 | any |
|---|---|---|---|---|---|---|
| 2025-01 | 288 | 3.1% | 3.1% | 0.7% | 18.1% | 24.3% |
| 2025-02 | 672 | 16.7% | 2.7% | 7.7% | 11.5% | 36.8% |
| 2025-03 | 743 | 20.3% | 9.6% | 2.0% | 5.8% | 34.6% |
| 2025-04 | 720 | 11.0% | 3.2% | 4.0% | 12.1% | 29.9% |
| 2025-05 | 744 | 12.9% | 0.9% | 2.2% | 10.9% | 26.5% |
| 2025-06 | 720 | 5.3% | 0.6% | 4.3% | 26.1% | 35.0% |
| 2025-07 | 744 | 5.8% | 3.6% | 2.0% | 22.2% | 32.7% |
| 2025-08 | 744 | 5.9% | 1.3% | 1.6% | 20.3% | 28.6% |
| 2025-09 | 720 | 10.3% | 1.8% | 1.4% | 9.6% | 22.5% |
| 2025-10 | 744 | 17.1% | 3.8% | 1.5% | 6.6% | 28.1% |
| 2025-11 | 721 | 13.9% | 3.7% | 2.6% | 8.9% | 28.2% |
| 2025-12 | 744 | 7.5% | 2.3% | 7.0% | 12.5% | 28.2% |
| 2026-01 | 744 | 12.0% | 5.4% | 1.9% | 10.2% | 28.0% |
| 2026-02 | 672 | 13.4% | 1.2% | 2.7% | 6.4% | 23.2% |
| 2026-03 | 743 | 14.7% | 1.7% | 2.2% | 11.4% | 28.9% |
| 2026-04 | 720 | 14.7% | 1.1% | 0.8% | 20.8% | 35.8% |
| 2026-05 | 744 | 14.0% | 2.6% | 0.7% | 18.5% | 33.9% |
| 2026-06 | 720 | 3.3% | 0.6% | 2.2% | 25.8% | 31.5% |
| 2026-07 | 744 | 5.8% | 1.6% | 0.7% | 23.4% | 31.2% |
| 2026-08 | 744 | 3.1% | 0.3% | 1.2% | 54.8% | 59.0% |
| 2026-09 | 720 | 5.6% | 1.4% | 2.2% | 28.6% | 37.1% |
| 2026-10 | 744 | 12.6% | 4.7% | 1.5% | 9.9% | 25.1% |
| 2026-11 | 721 | 11.0% | 1.5% | 1.7% | 4.4% | 17.6% |
| 2026-12 | 24 | 4.2% | 0.0% | 4.2% | 0.0% | 8.3% |

### Is it concentrated?

- by hour: highest 15 (41.3%), lowest 8 (24.5%); median 30.2%; 0 of 24 above 50%. The 6 hours with the most crossings hold 31% of all crossed rows (6 of 24 hours would hold 25% if spread evenly).
- by month: highest 2026-08 (59.0%), lowest 2026-12 (8.3%); median 28.8%; 1 of 24 above 50%. The 5 months with the most crossings hold 29% of all crossed rows (['2026-08', '2026-09', '2026-04', '2025-03', '2025-06']).
- By calendar month (pooled over years): 01 27%, 02 30%, 03 32%, 04 33%, 05 30%, 06 33%, 07 32%, 08 44%, 09 30%, 10 27%, 11 23%, 12 28%.

## 2. Feature ablation

Same evaluation hours (scored on the hours every model has a value, as in `lightgbm.md`), same monthly refit schedule, same LightGBM settings and training rows (rows are filtered on the full feature set so the hour sets are identical). Only the columns differ. 'Without weather' drops the 18 weather columns and the 2 degree-day columns (both come from weather).

| feature set | n features | MASE | avg pinball | CRPS | cov80 | cov90 | crossed rows |
|---|---|---|---|---|---|---|---|
| full | 28 | 0.8301 | 692.8 | 1388.5 | 0.592 | 0.766 | 5048 of 16344 |
| without weather | 8 | 1.2360 | 973.6 | 1973.6 | 0.684 | 0.808 | 4340 of 16344 |
| without demand lags | 25 | 1.2891 | 1077.3 | 2159.5 | 0.376 | 0.588 | 4960 of 16344 |
| calendar only | 5 | 2.0622 | 1679.1 | 3394.8 | 0.560 | 0.662 | 2319 of 16344 |

Hours scored for every row: 16296. Columns dropped per set: weather -> temp_weighted, ... 4 vars x 4 cities, weather_lead, hdd, cdd; lags -> lag_same_hour, mean_last24, same_hour_mean7d; calendar only keeps hour_local, dow, month, is_weekend, is_holiday.

Fit + predict seconds per set: full 0, without weather 31, without demand lags 55, calendar only 26. Total 113 s.
