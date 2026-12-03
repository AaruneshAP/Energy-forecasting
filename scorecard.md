# Live day-ahead scorecard

Model: Phase 3 LightGBM quantile (retrained at every run). Origin 10:00 America/Chicago on D-1; a record is saved only by a run between 09:15 and 10:00 Chicago time on D-1, so a day the job missed has no record. Actuals: EIA ERCO hourly demand. EIA's day-ahead forecast is not part of this record.

## Counts

- Records: 1; scored: 0; waiting for actuals: 1
- Missed days (no record, between the first and last record): 0

## Rolling summary (scored days; hour-weighted)

| window | days | hours | avg pinball | MASE | naive24 MASE | cov80 | cov90 |
|---|---|---|---|---|---|---|---|
| last 7 days | 0 | 0 | n/a | n/a | n/a | n/a | n/a |
| last 30 days | 0 | 0 | n/a | n/a | n/a | n/a | n/a |
| all | 0 | 0 | n/a | n/a | n/a | n/a | n/a |

naive24 MASE is the seasonal-naive-24 forecast built from the same demand the model saw at that origin, on the same MASE scale; it is averaged over the days where it exists (not on the day after a spring-forward). Average pinball is over tau 0.1, 0.5, 0.9 (MWh/h). Coverage = share of hours inside q0.1-q0.9 (80%) and q0.05-q0.95 (90%).

## Daily

| target day | origin (Chicago) | hours | avg pinball | MASE | naive24 MASE | cov80 | cov90 | demand shortfall h | status |
|---|---|---|---|---|---|---|---|---|---|
| 2026-12-03 | 2026-12-02T10:00 | 24 | n/a | n/a | n/a | n/a | n/a | 0 | waiting for actuals (13 hours missing) |

## Missed days

None.
