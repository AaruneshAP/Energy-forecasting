"""Phase 3: LightGBM quantile model with a leakage-free day-ahead feature set, rolling monthly refit.

Reads data/ (EIA demand, Open-Meteo previous_day1 from Phase 1, previous_day2 fetched here if not cached, Phase 2
baseline forecasts). Writes reports/lightgbm.md, reports/model_metrics.csv, data/processed/weather_lead_rule.parquet
and data/processed/lgbm_forecasts.parquet. Notes/log: private/.
Usage: uv run python scripts/train_lgbm.py
"""
from __future__ import annotations

import datetime as dt
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energy_forecast import backtest as bt  # noqa: E402
from energy_forecast import baselines, config, features as F, lgbm_model as L  # noqa: E402

PRIVATE = config.ROOT / "private"
EVAL_START = "2025-01-20"
INIT_TRAIN = ("2024-01-20", "2025-01-19")
DAY2_END = dt.date.today().isoformat()  # request through today so the last demand day has day-2 weather
BASELINES = ("naive24", "autoets_zza", "mstl")
LABELS = {"lightgbm": "LightGBM quantile (day-ahead)", "naive24": "Seasonal naive 24",
          "autoets_zza": "AutoETS ZZA", "mstl": "MSTL 24+168"}


def log(msg: str) -> None:
    PRIVATE.mkdir(exist_ok=True)
    with (PRIVATE / "lgbm_progress.log").open("a", encoding="utf-8") as fh:
        fh.write(f"{dt.datetime.now(dt.timezone.utc):%H:%M:%S}Z {msg}\n")


def f(x, nd=4):
    return "n/a" if pd.isna(x) else f"{x:.{nd}f}"


def main() -> None:
    (PRIVATE / "lgbm_progress.log").write_text("", encoding="utf-8")
    t_all = time.perf_counter()
    stage = {}
    L_ = []
    a = L_.append

    # ---- data ----------------------------------------------------------------------------------------------
    t = time.perf_counter()
    hourly = baselines.load_hourly()
    demand = hourly["demand"]  # DF is never passed on
    day1 = pd.read_parquet(config.PROCESSED / "weather_day_ahead.parquet")
    n_cached = len(list((config.RAW_WEATHER / "previous_day2").glob("*.json"))) if (
        config.RAW_WEATHER / "previous_day2").exists() else 0
    day2 = F.fetch_previous_day(2, end=DAY2_END)  # cached after the first run
    day2.to_parquet(config.PROCESSED / "weather_previous_day2.parquet", index=False)
    wx1, wx2 = F.to_wide(day1), F.to_wide(day2)
    stage["load + weather"] = time.perf_counter() - t
    log(f"loaded; previous_day2 cache files before this run: {n_cached}")

    # ---- processed lead-rule table -----------------------------------------------------------------------
    first_ok = max(wx1.dropna().index.min(), wx2.dropna().index.min())
    lead_tab = F.lead_rule_table(wx1, wx2, "2024-01-20 00:00", wx2.index.max().strftime("%Y-%m-%d %H:%M"))
    lead_tab.to_parquet(config.PROCESSED / "weather_lead_rule.parquet", index=False)

    # ---- features ----------------------------------------------------------------------------------------
    t = time.perf_counter()
    all_days = bt.eval_days(hourly, INIT_TRAIN[0])
    eval_days = [d for d in all_days if d >= pd.Timestamp(EVAL_START).date()]
    table = F.build_feature_table(demand, wx1, wx2, all_days)
    table["reason"] = F.missing_reason(table)
    table.to_parquet(config.PROCESSED / "lgbm_features.parquet")  # gitignored; reused by lgbm_diagnostics.py
    stage["features"] = time.perf_counter() - t
    log(f"feature table {table.shape}")

    # ---- backtest ------------------------------------------------------------------------------------------
    t = time.perf_counter()
    fc, sched = L.run_backtest(table, eval_days, log=log)
    stage["fit + predict (5 quantiles x refits)"] = time.perf_counter() - t
    fc.to_parquet(config.PROCESSED / "lgbm_forecasts.parquet")

    # ---- scoring -------------------------------------------------------------------------------------------
    base = pd.read_parquet(config.PROCESSED / "baseline_forecasts.parquet")
    base = base[base["origin_day"] >= pd.Timestamp(EVAL_START).date()]
    tab, info, scored = L.compare(fc, base, BASELINES)
    ev = table[table["origin_day"].isin(eval_days)]
    out = tab.reset_index().rename(columns={"index": "model"})
    out.insert(1, "label", out["model"].map(LABELS))
    out.insert(2, "window", f"{eval_days[0]} to {eval_days[-1]}, 10:00 America/Chicago on D-1 origin")
    out.round(6).to_csv(config.REPORTS / "model_metrics.csv", index=False)

    # ---- report ----------------------------------------------------------------------------------------------
    runtime = time.perf_counter() - t_all
    lead_ev = ev["weather_lead"].value_counts().sort_index()
    lh = ev.groupby("hour_local")["weather_lead"].agg(["min", "max", "size"])
    n_eval = len(ev)
    reasons = ev["reason"].value_counts()
    crossed_all, crossed_scored = int(fc["crossed"].sum()), int(scored["crossed"].sum())
    last_demand = demand.last_valid_index()

    a("# LightGBM quantile model, day-ahead (Phase 3)\n")
    a("Origin: 10:00 America/Chicago on D-1 (CST 21:30 IST / CDT 20:30 IST). Target: the 24 local hours of day D "
      "(23/25 on DST days). Demand inputs only from hours that ended at least 1 h before the origin. EIA DF is "
      "not an input.\n")

    a("## 1. Open-Meteo Previous Runs semantics\n")
    a("Source: <https://open-meteo.com/en/docs/previous-runs-api> (read 2026-12-02). Quoted: \"Requesting "
      "temperature_2m_previous_day1 returns the value predicted 24 hours before valid time; _previous_day2 returns "
      "48 hours before, and so on up to day 7\"; \"_previous_day0 is the current model run\". Most models are "
      "archived from January 2024. So for valid time t, previous_dayN was produced N x 24 h before t. "
      "Caveat: the docs do not say how the lead maps to a model run's *publication* time (a run is available some "
      "hours after its nominal time), so 'issued before the origin' is read as 'nominal forecast time before the "
      "origin'. I did not check which underlying weather model the previous-day values come from (the API's "
      "default selection, as in Phase 1).\n")

    a("## 2. Weather coverage\n")
    d1ok = wx1.dropna().index
    d2ok = wx2.dropna().index
    a(f"- previous_day1 (Phase 1 file): first complete hour {d1ok.min():%Y-%m-%d %H:%M} UTC, last {d1ok.max():%Y-%m-%d %H:%M} UTC.")
    a(f"- previous_day2 (fetched this run, 12 city-year files cached in `data/raw/weather/previous_day2/`, request end "
      f"{DAY2_END}): first complete hour {d2ok.min():%Y-%m-%d %H:%M} UTC, last {d2ok.max():%Y-%m-%d %H:%M} UTC. "
      f"It starts about 24 h later than previous_day1, as expected for a 48 h lead.")
    a(f"- Lead-rule table `data/processed/weather_lead_rule.parquet`: {lead_tab.ts_utc.min():%Y-%m-%d %H:%M} to "
      f"{lead_tab.ts_utc.max():%Y-%m-%d %H:%M} UTC, {len(lead_tab)} rows (4 cities x {len(lead_tab) // 4} hours), "
      "columns ts_utc, city, the four variables, lead, issued_before_valid_h.")
    nn = lead_tab[F.VARS].isna().sum()
    a("- Nulls in that table (selected lead only), per variable: " +
      ", ".join(f"{k} {int(v)}" for k, v in nn.items()) + ".")
    first_valid = lead_tab.dropna(subset=F.VARS).groupby("city")["ts_utc"].min()
    a(f"- First non-null hour per city in the lead-rule table: {first_valid.min():%Y-%m-%d %H:%M} UTC "
      f"(all four cities identical: {first_valid.nunique() == 1}).")
    lc = lead_tab[lead_tab.city == "houston"]["lead"].value_counts().sort_index()
    a(f"- Lead counts, per city, all hours in the table: lead 1 = {int(lc.get(1, 0))}, lead 2 = {int(lc.get(2, 0))}.")
    a(f"- Lead counts in the evaluation target hours ({n_eval} rows): lead 1 = {int(lead_ev.get(1, 0))}, "
      f"lead 2 = {int(lead_ev.get(2, 0))}.\n")

    a("## 3. Features and the weather lead rule\n")
    a(f"**{len(F.FEATURES)} features**, all known at the origin:\n")
    a("| group | count | columns |")
    a("|---|---|---|")
    a(f"| calendar | {len(F.CALENDAR_FEATURES)} | {', '.join(F.CALENDAR_FEATURES)} (local hour, day of week, month, "
      "weekend flag, US federal holiday flag from `pandas` USFederalHolidayCalendar, observed dates) |")
    a(f"| demand lags | {len(F.LAG_FEATURES)} | lag_same_hour = most recent usable value of the same local hour; "
      "mean_last24 = mean of the last 24 usable hours; same_hour_mean7d = mean of the 7 most recent usable values "
      "of the same local hour |")
    a(f"| weather | {len(F.WEATHER_FEATURES)} | temp_weighted (population-weighted, weights "
      + ", ".join(f"{c} {w:.3f}" for c, w in F.CITY_WEIGHT.items()) +
      "), 4 variables x 4 cities (" + ", ".join(F.VARS) + "), weather_lead (1 or 2) |")
    a(f"| degree days | {len(F.DEGREE_DAY_FEATURES)} | hdd = max(0, 18 - T), cdd = max(0, T - 18), T = mean of the "
      "target day's weighted temperatures; **base 18 deg C**; one value per target day |")
    a("\nPopulation weights: US Census Bureau metro-area figures, " + ", ".join(
        f"{c} {v:,}" for c, v in config.CITY_POPULATION.items()) + f". Source: {config.CITY_POPULATION_SOURCE}, "
      "the April 1 2020 estimates base (built from the 2020 Census), 2023 CBSA delineations.\n")
    a("Demand lag handling: usable means stamp <= origin - 3 h (hour-beginning stamps, so the hour ended at least "
      "2 h before the origin). Target hours 00:00-07:00 local read D-1; hours 08:00-23:00 read D-2 (D-1 has not "
      "ended yet). A wall-clock hour that does not exist (02:00 on the spring-forward day) is skipped to the next "
      "older day; the repeated 01:00 on a fall-back day uses the standard-time occurrence. A genuinely missing "
      "value is never filled; the row is dropped.\n")
    a("**Weather lead rule.** previous_day1 (issued 24 h before the target hour) for target hours before 10:00 local "
      "on D; previous_day2 (48 h) from 10:00 local. Evidence, over the evaluation rows:\n")
    a("| local hour | rows | lead min | lead max |")
    a("|---|---|---|---|")
    for h, r in lh.iterrows():
        a(f"| {h:02d} | {int(r['size'])} | {int(r['min'])} | {int(r['max'])} |")
    a("\nEvery hour from 2024-01-20 to 2026-12-02 satisfies `valid time - 24 h x lead < origin` (unit test "
      "`test_weather_rule_forecasts_were_issued_before_origin_on_every_day`). DST days (unit tests, "
      "`tests/test_lgbm_features.py`): spring forward 2024-03-10 (23 h): 9 hours use lead 1 (local 00, 01, 03-09), "
      "14 use lead 2; fall back 2024-11-03 (25 h): hours before 09:00 CST use lead 1 (10 rows), 09:00 CST and later "
      "lead 2. **One deviation from the literal rule:** on a fall-back day, 09:00 CST (15:00 UTC) is 24 h after "
      "the origin exactly (10:00 CDT = 15:00 UTC), so previous_day1 would be issued at the origin, not before it; "
      "that one hour per year uses previous_day2.\n")

    a("## 4. Windows, refits and hyperparameters\n")
    a(f"- Initial training: target days {INIT_TRAIN[0]} to {INIT_TRAIN[1]} (the data hours up to the last usable hour "
      f"at the first evaluation origin). Evaluation: {eval_days[0]} to {eval_days[-1]} "
      f"(the last complete day of demand in `data/`, last demand hour {last_demand:%Y-%m-%d %H:%M} UTC), "
      f"{len(eval_days)} origins.")
    a("- Weather starts 2024-01-19 12:00 UTC (previous_day1) and 2024-01-20 12:00 UTC (previous_day2); training "
      "starts 2024-01-20 as specified (hours 00-09 local that day use previous_day1).")
    a(f"- Refit on the first evaluation day of every calendar month (reusing `backtest.refit_schedule`); expanding "
      f"window of every usable row with stamp <= last usable hour at that origin. {len(sched)} refits, "
      "5 models each. Daily forecasts in between use the last fit.\n")
    a("| refit origin day | forecasts until | days | training rows | training data ends (UTC) | fit seconds |")
    a("|---|---|---|---|---|---|")
    for s in sched:
        a(f"| {s['refit_day']} | {s['last_forecast_day']} | {s['n_days']} | {s['train_rows']} | "
          f"{s['train_end']:%Y-%m-%d %H:%M} | {s['fit_seconds']:.1f} |")
    m0 = L.fit_one(table[table.reason == ""].iloc[:200], table[table.reason == ""]["actual"].iloc[:200].to_numpy(), 0.5)
    p = L.all_params(m0)
    a("\nHyperparameters. Library: lightgbm 4.7.0, native `lgb.train`. One Booster per quantile "
      "(alpha = 0.05, 0.1, 0.5, 0.9, 0.95), `objective=quantile`, `num_boost_round=100`, no tuning, no early "
      "stopping, no categorical declaration (hour, dow, month are numeric). Parameters set by me: "
      f"`{L.SET_PARAMS}` (seed, deterministic, force_row_wise and num_threads only make runs reproducible). "
      "Everything LightGBM actually used (read back from the fitted model; `alpha` shown for q=0.5):\n")
    a("```")
    a(", ".join(f"{k}={v}" for k, v in sorted(p.items())))
    a("```\n")

    a("## 5. Hours scored and dropped\n")
    a(f"- Evaluation target hours: {n_eval} ({len(eval_days)} days).")
    a(f"- Rows LightGBM could not forecast (any input or the actual missing): {int((ev.reason != '').sum())}.")
    for k, v in reasons.items():
        if k:
            a(f"  - {k}: {int(v)} hours")
    a(f"- Hours forecast by LightGBM: {info['lgbm_hours']}.")
    a(f"- Hours then unavailable for a baseline (Phase 2 backtest does not evaluate an origin if any input is "
      f"missing: nonexistent/missing seasonal-naive source hour, or NaN or short training window): "
      + ", ".join(f"{m} {v}" for m, v in info["unavailable"].items()) + f"; no MASE scale: {info['no_mase_scale']}.")
    a(f"- **Hours scored: {info['hours_scored']}; dropped: {n_eval - info['hours_scored']} of {n_eval}.** Everything is "
      "scored on the same hours. Nothing is filled or imputed. Baselines are the Phase 2 forecasts, not refit.\n")
    why_drop = ev[ev.reason == ""].index.difference(scored.index)
    if len(why_drop):
        ds = pd.Series(ev.loc[why_drop, "origin_day"].astype(str)).value_counts().sort_index()
        a("Origins with dropped (but LightGBM-usable) hours, with hours: " +
          ", ".join(f"{k} ({v})" for k, v in ds.items()) + ".\n")

    a("## 6. Metrics, same hours\n")
    a("MASE scale = Phase 2's per-origin in-sample MAE of naive-24 over the 365 days ending at the last usable hour. "
      "Average pinball over tau 0.1, 0.5, 0.9. CRPS from the five quantiles (midpoint rule, weights "
      "0.075/0.225/0.4/0.225/0.075). Coverage = share of actuals inside the q0.1-q0.9 (80%) and q0.05-q0.95 (90%) "
      "bands; seasonal naive is a point forecast and has none. `d_*` = LightGBM minus the row's model "
      "(negative = LightGBM better).\n")
    a("| model | hours | MASE | avg pinball | CRPS | cov80 | cov90 | d_MASE | d_pinball | d_CRPS | d_cov80 | d_cov90 |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for m, r in tab.iterrows():
        a(f"| {LABELS[m]} | {int(r.hours_scored)} | {f(r.mase)} | {f(r.avg_pinball, 1)} | {f(r.crps, 1)} | "
          f"{f(r.coverage80, 3)} | {f(r.coverage90, 3)} | {f(r.mase_lgbm_minus_model)} | "
          f"{f(r.avg_pinball_lgbm_minus_model, 1)} | {f(r.crps_lgbm_minus_model, 1)} | "
          f"{f(r.coverage80_lgbm_minus_model, 3)} | {f(r.coverage90_lgbm_minus_model, 3)} |")
    a("\nThis table replaces `reports/baselines_metrics.csv` for the comparison (same baselines, restricted to the "
      "Phase 3 evaluation hours). The EIA DF same-day benchmark is not scored here.\n")

    a("## 7. Quantile crossing\n")
    a(f"Sorting is applied to every prediction. Rows (hours) where the raw five quantiles were not already "
      f"non-decreasing: **{crossed_all} of {len(fc)} ({crossed_all / len(fc):.2%})** over all forecast hours; "
      f"{crossed_scored} of {len(scored)} ({crossed_scored / len(scored):.2%}) on the scored hours. All reported "
      "metrics use the sorted values.\n")

    a("## 8. Runtime\n")
    a(f"Total {runtime:.0f} s ({runtime / 60:.1f} min), single thread for LightGBM:\n")
    a("| stage | seconds |")
    a("|---|---|")
    for k, v in stage.items():
        a(f"| {k} | {v:.1f} |")
    (config.REPORTS / "lightgbm.md").write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))
    print(f"\nruntime_seconds={runtime:.1f}")
    print("stages", {k: round(v, 1) for k, v in stage.items()})
    print("crossed", crossed_all, len(fc), crossed_scored, len(scored))
    print("window start check", first_ok)


if __name__ == "__main__":
    main()
