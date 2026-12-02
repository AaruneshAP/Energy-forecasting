"""Phase 2 addendum: rolling-origin backtest at the real decision time (10:00 America/Chicago on D-1).

Writes reports/baselines.md and reports/baselines_metrics.csv. Progress log: private/backtest_progress.log.
"""
from __future__ import annotations

import datetime as dt
import sys
import time
from datetime import date
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from energy_forecast import backtest as bt  # noqa: E402
from energy_forecast import baselines, config  # noqa: E402

PRIVATE = config.ROOT / "private"
LOG = PRIVATE / "backtest_progress.log"
OLD_CSV = PRIVATE / "baselines_metrics_midnight_origin.csv"  # copy of the earlier midnight-origin result

DT_SHORT = "10:00 Chicago = 21:30 IST (CST) / 20:30 IST (CDT)"
LABELS = {
    "eia_df": "EIA DF (SAME-DAY benchmark, not available at decision time)",
    "naive24": "Seasonal naive 24 (day-ahead, lag rule)",
    "naive168": "Seasonal naive 168 (day-ahead, lag rule)",
    "autoets": "AutoETS default ZZZ (day-ahead)",
    "autoets_zza": "AutoETS seasonal ZZA (day-ahead)",
    "mstl": "MSTL 24+168 (day-ahead)",
}


def log(msg: str) -> None:
    PRIVATE.mkdir(exist_ok=True)
    with LOG.open("a", encoding="utf-8") as fh:
        fh.write(f"{dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M:%S}Z {msg}\n")


def probe_eia() -> str:
    """One tiny live look at how far ahead the EIA API shows DF (skipped if offline / no key)."""
    try:
        from energy_forecast import eia
        now = dt.datetime.now(dt.timezone.utc)
        out = {}
        for t in ("D", "DF"):
            p = {"frequency": "hourly", "data[0]": "value", "facets[respondent][]": config.EIA_RESPONDENT,
                 "facets[type][]": t, "sort[0][column]": "period", "sort[0][direction]": "desc", "length": 1,
                 "start": (now - dt.timedelta(days=2)).strftime("%Y-%m-%dT00")}
            out[t] = eia._get(config.EIA_ROUTE + "/data", p).json()["response"]["data"][0]["period"]
        chi = now.astimezone(ZoneInfo(config.TIMEZONE))
        return (f"{now:%Y-%m-%d %H:%M} UTC = {chi:%H:%M} {chi.tzname()} Chicago: latest D period {out['D']}, "
                f"latest DF period {out['DF']} (both UTC)")
    except Exception as e:  # noqa: BLE001
        return f"probe skipped ({type(e).__name__})"


def f(x, nd=4):
    return "n/a" if pd.isna(x) else f"{x:.{nd}f}"


def metrics_table(tab, ref, a):
    a("| model | MASE | avg pinball | CRPS | cov80 | cov90 | d_MASE | d_pinball | d_CRPS | decision time |")
    a("|---|---|---|---|---|---|---|---|---|---|")
    for m, r in tab.iterrows():
        a(f"| {LABELS[m]} | {f(r.mase)} | {f(r.avg_pinball, 1)} | {f(r.crps, 1)} | {f(r.coverage80, 3)} | "
          f"{f(r.coverage90, 3)} | {f(r[f'mase_diff_vs_{ref}'])} | {f(r[f'avg_pinball_diff_vs_{ref}'], 1)} | "
          f"{f(r[f'crps_diff_vs_{ref}'], 1)} | {DT_SHORT} |")


def main() -> None:
    LOG.parent.mkdir(exist_ok=True)
    LOG.write_text("", encoding="utf-8")
    t_start = time.perf_counter()
    log("backtest start")
    probe_start = probe_eia()
    log(f"EIA probe (start): {probe_start}")
    hourly = baselines.load_hourly()
    days = bt.eval_days(hourly)
    chunks = bt.refit_schedule(days)
    res, timing = bt.run_backtest(hourly, days, log=log)
    runtime = time.perf_counter() - t_start
    probe_end = probe_eia()
    log(f"EIA probe (end): {probe_end}")
    log(f"backtest done in {runtime:.0f}s")

    tab, info = bt.score(res)
    res.to_parquet(config.PROCESSED / "baseline_forecasts.parquet")  # gitignored (data/)
    out = tab.reset_index()
    out.insert(1, "label", out["model"].map(LABELS))
    out.insert(2, "decision_time", "10:00 America/Chicago on D-1 (CST UTC-6 / CDT UTC-5) = 21:30 / 20:30 IST (UTC+05:30)")
    out.round(6).to_csv(config.REPORTS / "baselines_metrics.csv", index=False)

    last_demand, last_df = hourly["demand"].last_valid_index(), hourly["df"].last_valid_index()
    L: list[str] = []
    a = L.append
    a("# Baselines at the real decision time (Phase 2 addendum)\n")
    a("**This file replaces the earlier midnight-origin version** (forecast issued 00:00 Chicago on day D, DF "
      "treated as available). The origin is now 10:00 America/Chicago on D-1, with an explicit data lag (usable hours end at least 2 h before the origin). "
      "Models, 365-day window, monthly refit schedule and metrics are unchanged.\n")
    a("Decision time, all tables: **10:00 America/Chicago on D-1** = **21:30 IST in winter (CST, UTC-06:00)** or "
      "**20:30 IST in summer (CDT, UTC-05:00)**; IST is UTC+05:30. All stored timestamps are UTC; the deadline is "
      "computed in America/Chicago so DST shifts are applied per day.\n")

    a("## 1. Sources and evidence\n")
    a("### ERCOT day-ahead market close")
    a("- ERCOT Day-Ahead Market training slides (seen as a search result: "
      "[2025 Day-Ahead Market Operations](https://www.ercot.com/files/docs/2025/08/22/2025_10-Day-Ahead-Market-Operations.pdf)) "
      "show QSEs submitting DAM inputs by **10:00 on the day before the Operating Day**, results about 13:30. "
      "ERCOT Nodal Protocols Section 4 ([DOCX](https://www.ercot.com/files/docs/2024/06/28/04-071026_Nodal.docx)) "
      "let ERCOT revise the DAM deadline when necessary; ERCOT's "
      "[Recent Timeline Deviations](https://www.ercot.com/files/docs/2026/09/04/6.3-Day-Ahead-Market-Recent-Timeline-Deviations.pdf) "
      "lists one extension (2026-06-18, to 13:45).")
    a("- **Caveat:** ercot.com returned HTTP 403 to my fetcher, so I could not read these documents. The 10:00 time "
      "rests on search-result excerpts, not a quoted protocol clause, and the time zone (Central Prevailing Time) is "
      "ERCOT convention, not quoted. Please check Protocols Section 4. Extension days are not modelled: 10:00 is "
      "used every day.\n")
    a("### EIA DF vintage for day D")
    a(f"- Data in `data/` (pulled about 06:36 UTC on 2026-12-02): last DF period {last_df:%Y-%m-%d %H:%M} UTC, last "
      f"demand period {last_demand:%Y-%m-%d %H:%M} UTC. DF extends one hour beyond actuals, not a day.")
    a(f"- Live probe at the start of this run: {probe_start}.")
    a(f"- Live probe at the end of this run: {probe_end}.")
    a("- Reading: the API shows DF only for hours that have begun, posted in batches. The vintage for day D is "
      "**not visible at 10:00 on D-1**. Docs (web search; current 2026 text not read): EIA's archived 2016 guide says "
      "the day-ahead forecast for the current day is available after 8:30 am Eastern that day; archived EIA-930 "
      "instructions say the daily file, due 7:00 am Eastern, holds yesterday's forecast for today. The underlying "
      "forecast may exist on D-1, but EIA does not expose it by then, so DF is a **same-day benchmark** and never a "
      "model input.\n")

    a("## 2. Input rules\n")
    a(f"- Origin for target day D: 10:00 America/Chicago on D-1. Target: the hours of local day D. Leads observed: "
      f"{int(res.lead_h.min())} to {int(res.lead_h.max())} h (14 to 37 h on 24-hour days; the 23-hour and 25-hour "
      "DST days end at 36 and 38).")
    a("- **Lag rule:** an actual-demand hour is usable only if its end is at least 2 hours before the origin (1 h "
      "for EIA to publish it, 1 h margin). EIA periods are treated as hour-beginning, so the last usable stamp is "
      "origin minus 3 h (07:00-08:00 Chicago on D-1). If periods were hour-ending, one more hour would be admitted; "
      "I chose the stricter reading.")
    a("- **Seasonal naive:** per target hour, the most recent same local wall-clock hour (1-day steps for 24, 7-day "
      "steps for 168) whose stamp is usable.")
    a("- **AutoETS / MSTL:** fit on the 365-day window ending at the last usable hour; forecast steps counted from it.")
    a("- **DF:** never read after the origin; DF history in `origin_inputs` is cut at the last usable hour.\n")
    ev = res[res.naive24.notna()]
    d24 = ev.naive24_depth.value_counts().sort_index()
    ev7 = res[res.naive168.notna()]
    d168 = ev7.naive168_depth.value_counts().sort_index()
    n, n7 = len(ev), len(ev7)
    a("### Seasonal-naive fallback to an older day\n")
    a("| model | evaluated hours | newest candidate day | older day | share older | origins with any older-day hour | decision time |")
    a("|---|---|---|---|---|---|---|")
    a(f"| naive 24 | {n} | {int(d24.get(1, 0))} | {int(n - d24.get(1, 0))} | {1 - d24.get(1, 0) / n:.1%} | "
      f"{ev[ev.naive24_depth > 1].origin_day.nunique()} of {ev.origin_day.nunique()} | {DT_SHORT} |")
    a(f"| naive 168 | {n7} | {int(d168.get(1, 0))} | {int(n7 - d168.get(1, 0))} | {1 - d168.get(1, 0) / n7:.1%} | "
      f"{ev7[ev7.naive168_depth > 1].origin_day.nunique()} of {ev7.origin_day.nunique()} | {DT_SHORT} |")
    a(f"\nnaive 24 depth counts (k = days back: hours): {dict(d24.to_dict())}. Hours of D-1 later than 07:00 local "
      "are not yet usable at the origin, so those target hours use D-2 (effective lag 48 h).\n")

    a("## 3. Models\n")
    a("- `AutoETS(season_length=24, model='ZZZ')` (selects a non-seasonal model on this data), `AutoETS(..., "
      "model='ZZA')`, `MSTL(season_length=[24, 168])`; statsforecast 2.0.3; 80% and 90% intervals (AutoETS analytic "
      "Gaussian; MSTL from its trend forecaster, so too narrow).")
    a(f"- Refit on the first evaluation day of each month ({len(chunks)} refits, {chunks[0][0]} to {chunks[-1][0]}); "
      "other days run the fitted model forward over the history usable at that day's decision time.")
    a("- Quantiles q0.05, q0.1, q0.5, q0.9, q0.95 from lo90, lo80, mean, hi80, hi90. Point models are degenerate "
      "(CRPS = MAE, avg pinball = MAE/2, no coverage). CRPS = 2 x midpoint-rule-weighted pinball over the 5 levels "
      "(weights 0.075, 0.225, 0.4, 0.225, 0.075). MASE scale: in-sample MAE of naive-24 over the 365 days ending at "
      "the last usable hour of each origin; hours weighted equally.\n")

    a("## 4. Window, hours scored and dropped\n")
    a(f"- Local days **{days[0]} to {days[-1]}** ({len(days)} origins, {info['total_hours']} hours). Actual demand "
      f"missing: {info['actual_missing']} hours.")
    a("- A model's origin is not evaluated if any input is missing (nothing is filled); scoring uses only hours where "
      "every model has a value.\n")
    a("| model | origins not evaluated | hours | reason | decision time |")
    a("|---|---|---|---|---|")
    why = {"eia_df": "EIA has no DF value for at least one hour of the day",
           "naive24": "a source hour is nonexistent (day after spring-forward) or missing",
           "naive168": "a source hour is nonexistent (7 days after spring-forward) or missing",
           "autoets": "NaN or short training window", "autoets_zza": "NaN or short training window",
           "mstl": "NaN or short training window"}
    for m in bt.ALL_MODELS:
        no, nh = info["per_model_unavailable_origins"][m], info["per_model_unavailable_hours"][m]
        a(f"| {m} | {no} | {nh} | {why[m] if no else '-'} | {DT_SHORT} |")
    a(f"\n**Hours scored: {info['hours_scored']}. Hours removed: {info['hours_dropped']} of {info['total_hours']}.**\n")

    a("## 5. Metrics (common hours only)\n")
    a("### 5a. Models against the EIA DF same-day benchmark\n")
    a("DF is **not available at 10:00 on D-1**; this shows how far each decision-time forecast is from one that "
      "cannot be used at decision time. d_* = model minus DF (negative = better).\n")
    metrics_table(tab, "eia_df", a)
    a("\n### 5b. Models against seasonal naive 24 (the baseline usable at decision time)\n")
    a("d_* = model minus naive 24 (negative = better).\n")
    metrics_table(tab, "naive24", a)
    a("\nCoverage has no DF or naive counterpart, so no coverage differences are given.\n")

    a("## 6. Change from the midnight-origin run\n")
    if OLD_CSV.exists():
        old = pd.read_csv(OLD_CSV).set_index("model")
        a("| model | MASE old (midnight origin) | MASE new | avg pinball old | avg pinball new | decision time (new) |")
        a("|---|---|---|---|---|---|")
        for m in tab.index:
            a(f"| {m} | {f(old.loc[m, 'mase'])} | {f(tab.loc[m, 'mase'])} | {f(old.loc[m, 'avg_pinball'], 1)} | "
              f"{f(tab.loc[m, 'avg_pinball'], 1)} | {DT_SHORT} |")
    a("\n## 7. Runtime\n")
    a(f"Total wall time {runtime / 60:.1f} min (8 worker processes). Seconds per model, summed over workers "
      "(fit + forward for statsforecast models; CPU-seconds, so the sum exceeds wall time):\n")
    a("| model / step | seconds | decision time |")
    a("|---|---|---|")
    for k, v in timing.items():
        a(f"| {k} | {v:.0f} | {DT_SHORT} |")
    (config.REPORTS / "baselines.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\nruntime_seconds={runtime:.1f}")
    print("timing", {k: round(v, 1) for k, v in timing.items()})


if __name__ == "__main__":
    main()
