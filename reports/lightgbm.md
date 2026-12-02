# LightGBM quantile model, day-ahead (Phase 3)

Origin: 10:00 America/Chicago on D-1 (CST 21:30 IST / CDT 20:30 IST). Target: the 24 local hours of day D (23/25 on DST days). Demand inputs only from hours that ended at least 1 h before the origin. EIA DF is not an input.

## 1. Open-Meteo Previous Runs semantics

Source: <https://open-meteo.com/en/docs/previous-runs-api> (read 2026-12-02). Quoted: "Requesting temperature_2m_previous_day1 returns the value predicted 24 hours before valid time; _previous_day2 returns 48 hours before, and so on up to day 7"; "_previous_day0 is the current model run". Most models are archived from January 2024. So for valid time t, previous_dayN was produced N x 24 h before t. Caveat: the docs do not say how the lead maps to a model run's *publication* time (a run is available some hours after its nominal time), so 'issued before the origin' is read as 'nominal forecast time before the origin'. I did not check which underlying weather model the previous-day values come from (the API's default selection, as in Phase 1).

## 2. Weather coverage

- previous_day1 (Phase 1 file): first complete hour 2024-01-19 12:00 UTC, last 2026-12-01 23:00 UTC.
- previous_day2 (fetched this run, 12 city-year files cached in `data/raw/weather/previous_day2/`, request end 2026-12-02): first complete hour 2024-01-20 12:00 UTC, last 2026-12-02 23:00 UTC. It starts about 24 h later than previous_day1, as expected for a 48 h lead.
- Lead-rule table `data/processed/weather_lead_rule.parquet`: 2024-01-20 00:00 to 2026-12-02 23:00 UTC, 100608 rows (4 cities x 25152 hours), columns ts_utc, city, the four variables, lead, issued_before_valid_h.
- Nulls in that table (selected lead only), per variable: temperature_2m 64, relative_humidity_2m 64, wind_speed_10m 64, shortwave_radiation 64.
- First non-null hour per city in the lead-rule table: 2024-01-20 06:00 UTC (all four cities identical: True).
- Lead counts, per city, all hours in the table: lead 1 = 10477, lead 2 = 14675.
- Lead counts in the evaluation target hours (16344 rows): lead 1 = 6808, lead 2 = 9536.

## 3. Features and the weather lead rule

**28 features**, all known at the origin:

| group | count | columns |
|---|---|---|
| calendar | 5 | hour_local, dow, month, is_weekend, is_holiday (local hour, day of week, month, weekend flag, US federal holiday flag from `pandas` USFederalHolidayCalendar, observed dates) |
| demand lags | 3 | lag_same_hour = most recent usable value of the same local hour; mean_last24 = mean of the last 24 usable hours; same_hour_mean7d = mean of the 7 most recent usable values of the same local hour |
| weather | 18 | temp_weighted (population-weighted, weights houston 0.364, dallas 0.389, san_antonio 0.130, austin 0.116), 4 variables x 4 cities (temperature_2m, relative_humidity_2m, wind_speed_10m, shortwave_radiation), weather_lead (1 or 2) |
| degree days | 2 | hdd = max(0, 18 - T), cdd = max(0, T - 18), T = mean of the target day's weighted temperatures; **base 18 deg C**; one value per target day |

Population weights: US Census Bureau metro-area figures, houston 7,149,604, dallas 7,637,398, san_antonio 2,558,115, austin 2,283,379. Source: https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/metro/totals/cbsa-est2023-alldata.csv (ESTIMATESBASE2020), the April 1 2020 estimates base (built from the 2020 Census), 2023 CBSA delineations.

Demand lag handling: usable means stamp <= origin - 3 h (hour-beginning stamps, so the hour ended at least 2 h before the origin). Target hours 00:00-07:00 local read D-1; hours 08:00-23:00 read D-2 (D-1 has not ended yet). A wall-clock hour that does not exist (02:00 on the spring-forward day) is skipped to the next older day; the repeated 01:00 on a fall-back day uses the standard-time occurrence. A genuinely missing value is never filled; the row is dropped.

**Weather lead rule.** previous_day1 (issued 24 h before the target hour) for target hours before 10:00 local on D; previous_day2 (48 h) from 10:00 local. Evidence, over the evaluation rows:

| local hour | rows | lead min | lead max |
|---|---|---|---|
| 00 | 681 | 1 | 1 |
| 01 | 683 | 1 | 1 |
| 02 | 679 | 1 | 1 |
| 03 | 681 | 1 | 1 |
| 04 | 681 | 1 | 1 |
| 05 | 681 | 1 | 1 |
| 06 | 681 | 1 | 1 |
| 07 | 681 | 1 | 1 |
| 08 | 681 | 1 | 1 |
| 09 | 681 | 1 | 2 |
| 10 | 681 | 2 | 2 |
| 11 | 681 | 2 | 2 |
| 12 | 681 | 2 | 2 |
| 13 | 681 | 2 | 2 |
| 14 | 681 | 2 | 2 |
| 15 | 681 | 2 | 2 |
| 16 | 681 | 2 | 2 |
| 17 | 681 | 2 | 2 |
| 18 | 681 | 2 | 2 |
| 19 | 681 | 2 | 2 |
| 20 | 681 | 2 | 2 |
| 21 | 681 | 2 | 2 |
| 22 | 681 | 2 | 2 |
| 23 | 681 | 2 | 2 |

Every hour from 2024-01-20 to 2026-12-02 satisfies `valid time - 24 h x lead < origin` (unit test `test_weather_rule_forecasts_were_issued_before_origin_on_every_day`). DST days (unit tests, `tests/test_lgbm_features.py`): spring forward 2024-03-10 (23 h): 9 hours use lead 1 (local 00, 01, 03-09), 14 use lead 2; fall back 2024-11-03 (25 h): hours before 09:00 CST use lead 1 (10 rows), 09:00 CST and later lead 2. **One deviation from the literal rule:** on a fall-back day, 09:00 CST (15:00 UTC) is 24 h after the origin exactly (10:00 CDT = 15:00 UTC), so previous_day1 would be issued at the origin, not before it; that one hour per year uses previous_day2.

## 4. Windows, refits and hyperparameters

- Initial training: target days 2024-01-20 to 2025-01-19 (the data hours up to the last usable hour at the first evaluation origin). Evaluation: 2025-01-20 to 2026-12-01 (the last complete day of demand in `data/`, last demand hour 2026-12-02 05:00 UTC), 681 origins.
- Weather starts 2024-01-19 12:00 UTC (previous_day1) and 2024-01-20 12:00 UTC (previous_day2); training starts 2024-01-20 as specified (hours 00-09 local that day use previous_day1).
- Refit on the first evaluation day of every calendar month (reusing `backtest.refit_schedule`); expanding window of every usable row with stamp <= last usable hour at that origin. 24 refits, 5 models each. Daily forecasts in between use the last fit.

| refit origin day | forecasts until | days | training rows | training data ends (UTC) | fit seconds |
|---|---|---|---|---|---|
| 2025-01-20 | 2025-01-31 | 12 | 8768 | 2025-01-19 13:00 | 1.6 |
| 2025-02-01 | 2025-02-28 | 28 | 9056 | 2025-01-31 13:00 | 1.3 |
| 2025-03-01 | 2025-03-31 | 31 | 9728 | 2025-02-28 13:00 | 1.4 |
| 2025-04-01 | 2025-04-30 | 30 | 10471 | 2025-03-31 12:00 | 1.6 |
| 2025-05-01 | 2025-05-31 | 31 | 11191 | 2025-04-30 12:00 | 1.5 |
| 2025-06-01 | 2025-06-30 | 30 | 11935 | 2025-05-31 12:00 | 1.5 |
| 2025-07-01 | 2025-07-31 | 31 | 12655 | 2025-06-30 12:00 | 1.6 |
| 2025-08-01 | 2025-08-31 | 31 | 13399 | 2025-07-31 12:00 | 1.6 |
| 2025-09-01 | 2025-09-30 | 30 | 14143 | 2025-08-31 12:00 | 1.8 |
| 2025-10-01 | 2025-10-31 | 31 | 14863 | 2025-09-30 12:00 | 2.4 |
| 2025-11-01 | 2025-11-30 | 30 | 15607 | 2025-10-31 12:00 | 1.8 |
| 2025-12-01 | 2025-12-31 | 31 | 16328 | 2025-11-30 13:00 | 1.8 |
| 2026-01-01 | 2026-01-31 | 31 | 17072 | 2025-12-31 13:00 | 2.0 |
| 2026-02-01 | 2026-02-28 | 28 | 17816 | 2026-01-31 13:00 | 1.9 |
| 2026-03-01 | 2026-03-31 | 31 | 18488 | 2026-02-28 13:00 | 2.1 |
| 2026-04-01 | 2026-04-30 | 30 | 19231 | 2026-03-31 12:00 | 2.1 |
| 2026-05-01 | 2026-05-31 | 31 | 19951 | 2026-04-30 12:00 | 2.1 |
| 2026-06-01 | 2026-06-30 | 30 | 20695 | 2026-05-31 12:00 | 2.1 |
| 2026-07-01 | 2026-07-31 | 31 | 21415 | 2026-06-30 12:00 | 2.2 |
| 2026-08-01 | 2026-08-31 | 31 | 22159 | 2026-07-31 12:00 | 2.3 |
| 2026-09-01 | 2026-09-30 | 30 | 22903 | 2026-08-31 12:00 | 2.2 |
| 2026-10-01 | 2026-10-31 | 31 | 23623 | 2026-09-30 12:00 | 2.4 |
| 2026-11-01 | 2026-11-30 | 30 | 24367 | 2026-10-31 12:00 | 2.4 |
| 2026-12-01 | 2026-12-01 | 1 | 25088 | 2026-11-30 13:00 | 2.5 |

Hyperparameters. Library: lightgbm 4.7.0, native `lgb.train`. One Booster per quantile (alpha = 0.05, 0.1, 0.5, 0.9, 0.95), `objective=quantile`, `num_boost_round=100`, no tuning, no early stopping, no categorical declaration (hour, dow, month are numeric). Parameters set by me: `{'objective': 'quantile', 'seed': 0, 'deterministic': True, 'force_row_wise': True, 'num_threads': 1, 'verbose': -1}` (seed, deterministic, force_row_wise and num_threads only make runs reproducible). Everything LightGBM actually used (read back from the fitted model; `alpha` shown for q=0.5):

```
alpha=0.5, auc_mu_weights=, bagging_by_query=0, bagging_fraction=1, bagging_freq=0, bagging_seed=7719, bin_construct_sample_cnt=200000, boost_from_average=1, boosting=gbdt, cat_l2=10, cat_smooth=10, categorical_feature=, cegb_penalty_feature_coupled=, cegb_penalty_feature_lazy=, cegb_penalty_split=0, cegb_tradeoff=1, data=, data_random_seed=38, data_sample_strategy=bagging, deterministic=1, device_type=cpu, drop_rate=0.1, drop_seed=21238, early_stopping_min_delta=0, early_stopping_round=0, enable_bundle=1, eval_at=, extra_seed=11797, extra_trees=0, fair_c=1, feature_contri=, feature_fraction=1, feature_fraction_bynode=1, feature_fraction_seed=2437, feature_pre_filter=1, first_metric_only=0, force_col_wise=0, force_row_wise=1, forcedbins_filename=, forcedsplits_filename=, gpu_device_id=-1, gpu_device_id_list=, gpu_platform_id=-1, gpu_use_dp=0, group_column=, header=0, histogram_pool_size=-1, ignore_column=, interaction_constraints=, is_enable_sparse=1, is_unbalance=0, label_column=, label_gain=, lambda_l1=0, lambda_l2=0, lambdarank_norm=1, lambdarank_position_bias_regularization=0, lambdarank_truncation_level=30, learning_rate=0.1, linear_lambda=0, linear_tree=0, local_listen_port=12400, machine_list_filename=, machines=, max_bin=255, max_bin_by_feature=, max_cat_threshold=32, max_cat_to_onehot=4, max_delta_step=0, max_depth=-1, max_drop=50, metric=quantile, min_data_in_bin=3, min_data_in_leaf=20, min_data_per_group=100, min_gain_to_split=0, min_sum_hessian_in_leaf=0.001, monotone_constraints=, monotone_constraints_method=basic, monotone_penalty=0, multi_error_top_k=1, neg_bagging_fraction=1, num_class=1, num_gpu=1, num_grad_quant_bins=4, num_iterations=100, num_leaves=31, num_machines=1, num_threads=1, objective=quantile, objective_seed=8855, other_rate=0.1, parser_config_file=, path_smooth=0, poisson_max_delta_step=0.7, pos_bagging_fraction=1, pre_partition=0, precise_float_parser=0, quant_train_renew_leaf=0, refit_decay_rate=0.9, reg_sqrt=0, saved_feature_importance_type=0, scale_pos_weight=1, seed=0, sigmoid=1, skip_drop=0.5, stochastic_rounding=1, time_out=120, top_k=20, top_rate=0.2, tree_learner=serial, tweedie_variance_power=1.5, two_round=0, uniform_drop=0, use_missing=1, use_quantized_grad=0, valid=, verbosity=-1, weight_column=, xgboost_dart_mode=0, zero_as_missing=0
```

## 5. Hours scored and dropped

- Evaluation target hours: 16344 (681 days).
- Rows LightGBM could not forecast (any input or the actual missing): 0.
- Hours forecast by LightGBM: 16344.
- Hours then unavailable for a baseline (Phase 2 backtest does not evaluate an origin if any input is missing: nonexistent/missing seasonal-naive source hour, or NaN or short training window): naive24 48, autoets_zza 0, mstl 0; no MASE scale: 0.
- **Hours scored: 16296; dropped: 48 of 16344.** Everything is scored on the same hours. Nothing is filled or imputed. Baselines are the Phase 2 forecasts, not refit.

Origins with dropped (but LightGBM-usable) hours, with hours: 2025-03-10 (24), 2026-03-09 (24).

## 6. Metrics, same hours

MASE scale = Phase 2's per-origin in-sample MAE of naive-24 over the 365 days ending at the last usable hour. Average pinball over tau 0.1, 0.5, 0.9. CRPS from the five quantiles (midpoint rule, weights 0.075/0.225/0.4/0.225/0.075). Coverage = share of actuals inside the q0.1-q0.9 (80%) and q0.05-q0.95 (90%) bands; seasonal naive is a point forecast and has none. `d_*` = LightGBM minus the row's model (negative = LightGBM better).

| model | hours | MASE | avg pinball | CRPS | cov80 | cov90 | d_MASE | d_pinball | d_CRPS | d_cov80 | d_cov90 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| LightGBM quantile (day-ahead) | 16296 | 0.8379 | 697.5 | 1398.4 | 0.590 | 0.764 | 0.0000 | 0.0 | 0.0 | 0.000 | 0.000 |
| Seasonal naive 24 | 16296 | 1.3314 | 1608.1 | 3216.3 | n/a | n/a | -0.4935 | -910.6 | -1817.9 | n/a | n/a |
| AutoETS ZZA | 16296 | 1.3487 | 1105.3 | 2230.3 | 0.725 | 0.809 | -0.5107 | -407.8 | -831.9 | -0.135 | -0.046 |
| MSTL 24+168 | 16296 | 1.3808 | 1153.9 | 2326.7 | 0.644 | 0.742 | -0.5429 | -456.4 | -928.3 | -0.054 | 0.022 |

This table replaces `reports/baselines_metrics.csv` for the comparison (same baselines, restricted to the Phase 3 evaluation hours). The EIA DF same-day benchmark is not scored here.

## 7. Quantile crossing

Sorting is applied to every prediction. Rows (hours) where the raw five quantiles were not already non-decreasing: **4926 of 16344 (30.14%)** over all forecast hours; 4911 of 16296 (30.14%) on the scored hours. All reported metrics use the sorted values.

## 8. Runtime

Total 178 s (3.0 min), single thread for LightGBM:

| stage | seconds |
|---|---|
| load + weather | 0.4 |
| features | 116.9 |
| fit + predict (5 quantiles x refits) | 60.2 |
