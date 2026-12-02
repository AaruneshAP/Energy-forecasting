# LightGBM diagnostics (Phase 3 fix-up)

Evaluation hours: 16344 (2025-01-20 to 2026-12-01). Crossing = raw quantile forecast of the lower level is strictly above the next level's, before sorting. No model change was made to reduce it.

## 1. Quantile crossing

### By adjacent pair

| pair | hours crossed | rate |
|---|---|---|
| q0.05/0.1 | 1725 | 10.55% |
| q0.1/0.5 | 399 | 2.44% |
| q0.5/0.9 | 457 | 2.80% |
| q0.9/0.95 | 2588 | 15.83% |
| any pair (row not monotone) | 4926 | 30.14% |

Largest single violation per crossed row (MWh/h): median 385, 95th percentile 1688, max 5617. For scale, the mean actual demand is 57333.

### By local hour

| local hour | hours | q0.05/0.1 | q0.1/0.5 | q0.5/0.9 | q0.9/0.95 | any |
|---|---|---|---|---|---|---|
| 0 | 681 | 4.3% | 0.7% | 2.2% | 21.1% | 27.0% |
| 1 | 683 | 8.8% | 1.2% | 2.2% | 14.2% | 25.0% |
| 2 | 679 | 13.8% | 1.3% | 3.2% | 7.1% | 25.0% |
| 3 | 681 | 16.4% | 4.0% | 2.8% | 4.3% | 26.3% |
| 4 | 681 | 21.9% | 3.5% | 2.5% | 4.7% | 30.5% |
| 5 | 681 | 22.9% | 5.1% | 2.1% | 4.6% | 32.0% |
| 6 | 681 | 15.1% | 3.7% | 2.9% | 8.4% | 28.3% |
| 7 | 681 | 13.1% | 2.8% | 2.3% | 7.3% | 25.3% |
| 8 | 681 | 11.5% | 2.1% | 2.5% | 8.4% | 23.3% |
| 9 | 681 | 9.5% | 1.2% | 2.5% | 10.9% | 23.3% |
| 10 | 681 | 13.7% | 2.6% | 1.5% | 10.9% | 27.6% |
| 11 | 681 | 11.7% | 2.1% | 2.3% | 10.7% | 25.4% |
| 12 | 681 | 12.2% | 2.9% | 2.1% | 13.2% | 28.8% |
| 13 | 681 | 12.5% | 4.1% | 3.1% | 15.4% | 33.9% |
| 14 | 681 | 11.2% | 3.8% | 4.0% | 22.2% | 37.9% |
| 15 | 681 | 9.0% | 3.8% | 4.3% | 22.9% | 37.9% |
| 16 | 681 | 9.0% | 3.1% | 3.7% | 25.6% | 39.6% |
| 17 | 681 | 7.0% | 1.5% | 4.0% | 28.2% | 38.8% |
| 18 | 681 | 3.4% | 2.2% | 4.4% | 28.3% | 36.7% |
| 19 | 681 | 2.5% | 1.5% | 3.4% | 25.3% | 31.0% |
| 20 | 681 | 4.1% | 1.2% | 2.6% | 23.9% | 30.2% |
| 21 | 681 | 4.1% | 1.0% | 3.1% | 24.7% | 31.9% |
| 22 | 681 | 5.4% | 1.6% | 2.6% | 20.3% | 28.5% |
| 23 | 681 | 10.3% | 1.6% | 0.9% | 17.6% | 28.9% |

### By month

| month | hours | q0.05/0.1 | q0.1/0.5 | q0.5/0.9 | q0.9/0.95 | any |
|---|---|---|---|---|---|---|
| 2025-01 | 288 | 6.6% | 5.2% | 1.4% | 16.0% | 28.8% |
| 2025-02 | 672 | 15.6% | 3.3% | 8.0% | 9.4% | 32.6% |
| 2025-03 | 743 | 20.3% | 10.0% | 2.2% | 2.4% | 33.4% |
| 2025-04 | 720 | 9.2% | 4.3% | 2.6% | 9.9% | 25.3% |
| 2025-05 | 744 | 10.8% | 2.4% | 3.5% | 14.2% | 29.3% |
| 2025-06 | 720 | 1.9% | 0.3% | 4.6% | 28.6% | 34.3% |
| 2025-07 | 744 | 9.0% | 1.7% | 0.8% | 23.7% | 34.0% |
| 2025-08 | 744 | 5.4% | 1.9% | 3.0% | 25.5% | 34.7% |
| 2025-09 | 720 | 8.8% | 2.2% | 1.5% | 11.5% | 23.2% |
| 2025-10 | 744 | 20.2% | 1.7% | 0.7% | 6.0% | 27.2% |
| 2025-11 | 721 | 14.7% | 3.9% | 3.1% | 7.9% | 28.8% |
| 2025-12 | 744 | 11.7% | 1.5% | 4.0% | 19.5% | 33.5% |
| 2026-01 | 744 | 7.9% | 2.7% | 3.5% | 7.0% | 20.6% |
| 2026-02 | 672 | 12.9% | 2.2% | 2.8% | 7.6% | 24.0% |
| 2026-03 | 743 | 15.3% | 1.5% | 1.1% | 10.4% | 27.3% |
| 2026-04 | 720 | 11.5% | 1.1% | 0.4% | 17.5% | 29.2% |
| 2026-05 | 744 | 13.8% | 2.2% | 0.7% | 23.1% | 36.8% |
| 2026-06 | 720 | 5.8% | 0.1% | 2.4% | 20.4% | 27.8% |
| 2026-07 | 744 | 4.2% | 1.3% | 0.9% | 23.9% | 29.8% |
| 2026-08 | 744 | 2.0% | 0.0% | 9.4% | 37.5% | 47.4% |
| 2026-09 | 720 | 7.5% | 1.2% | 4.9% | 25.0% | 37.2% |
| 2026-10 | 744 | 15.3% | 3.9% | 0.5% | 9.7% | 26.1% |
| 2026-11 | 721 | 10.4% | 3.2% | 1.8% | 6.2% | 20.7% |
| 2026-12 | 24 | 0.0% | 0.0% | 8.3% | 12.5% | 20.8% |

### Is it concentrated?

- by hour: highest 16 (39.6%), lowest 8 (23.3%); median 28.9%; 0 of 24 above 50%. The 6 hours with the most crossings hold 31% of all crossed rows (6 of 24 hours would hold 25% if spread evenly).
- by month: highest 2026-08 (47.4%), lowest 2026-01 (20.6%); median 29.0%; 0 of 24 above 50%. The 5 months with the most crossings hold 29% of all crossed rows (['2026-08', '2026-05', '2026-09', '2025-08', '2025-07']).
- By calendar month (pooled over years): 01 23%, 02 28%, 03 30%, 04 27%, 05 33%, 06 31%, 07 32%, 08 41%, 09 30%, 10 27%, 11 25%, 12 33%.

## 2. Feature ablation

Same evaluation hours (scored on the hours every model has a value, as in `lightgbm.md`), same monthly refit schedule, same LightGBM settings and training rows (rows are filtered on the full feature set so the hour sets are identical). Only the columns differ. 'Without weather' drops the 18 weather columns and the 2 degree-day columns (both come from weather).

| feature set | n features | MASE | avg pinball | CRPS | cov80 | cov90 | crossed rows |
|---|---|---|---|---|---|---|---|
| full | 28 | 0.8379 | 697.5 | 1398.4 | 0.590 | 0.764 | 4926 of 16344 |
| without weather | 8 | 1.2331 | 976.4 | 1975.5 | 0.691 | 0.811 | 4457 of 16344 |
| without demand lags | 25 | 1.2762 | 1073.8 | 2147.9 | 0.375 | 0.593 | 4707 of 16344 |
| calendar only | 5 | 2.0627 | 1675.4 | 3390.3 | 0.563 | 0.657 | 2495 of 16344 |

Hours scored for every row: 16296. Columns dropped per set: weather -> temp_weighted, ... 4 vars x 4 cities, weather_lead, hdd, cdd; lags -> lag_same_hour, mean_last24, same_hour_mean7d; calendar only keeps hour_local, dow, month, is_weekend, is_holiday.

Fit + predict seconds per set: full 0, without weather 29, without demand lags 52, calendar only 24. Total 105 s.
