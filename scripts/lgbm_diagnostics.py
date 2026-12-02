"""Phase 3 fix-up: quantile-crossing diagnosis and feature ablation, on the same evaluation hours.

Needs data/processed/lgbm_features.parquet and lgbm_forecasts.parquet from scripts/train_lgbm.py.
Writes reports/lightgbm_diagnostics.md and reports/ablation_metrics.csv. No tuning: every setting is the one
used by the full model; only the feature columns differ.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from energy_forecast import config, features as F, lgbm_model as L  # noqa: E402

EVAL_START = "2025-01-20"
BASELINES = ("naive24", "autoets_zza", "mstl")
SETS = {
    "full": F.FEATURES,
    "without weather": [c for c in F.FEATURES if c not in F.WEATHER_FEATURES + F.DEGREE_DAY_FEATURES],
    "without demand lags": [c for c in F.FEATURES if c not in F.LAG_FEATURES],
    "calendar only": F.CALENDAR_FEATURES,
}
PAIRS = [(0.05, 0.1), (0.1, 0.5), (0.5, 0.9), (0.9, 0.95)]


def f(x, nd=4):
    return "n/a" if pd.isna(x) else f"{x:.{nd}f}"


def main() -> None:
    t0 = time.perf_counter()
    table = pd.read_parquet(config.PROCESSED / "lgbm_features.parquet")
    fc = pd.read_parquet(config.PROCESSED / "lgbm_forecasts.parquet")
    base = pd.read_parquet(config.PROCESSED / "baseline_forecasts.parquet")
    base = base[base["origin_day"] >= pd.Timestamp(EVAL_START).date()]
    days = sorted(fc["origin_day"].unique())
    L_ = []
    a = L_.append

    # ---- crossing diagnosis --------------------------------------------------------------------------------
    raw = fc[[f"raw_q{q}" for q in L.QUANTILES]].to_numpy()
    n = len(fc)
    loc = fc.index.tz_convert(config.TIMEZONE)
    pair_cross = pd.DataFrame({f"{lo}/{hi}": raw[:, L.QUANTILES.index(lo)] > raw[:, L.QUANTILES.index(hi)]
                               for lo, hi in PAIRS}, index=fc.index)
    pair_cross["any"] = fc["crossed"].to_numpy()
    mag = np.maximum(np.max(raw[:, :-1] - raw[:, 1:], axis=1), 0)  # largest violation per row, MW
    a("# LightGBM diagnostics (Phase 3 fix-up)\n")
    a(f"Evaluation hours: {n} ({days[0]} to {days[-1]}). Crossing = raw quantile forecast of the lower level is "
      "strictly above the next level's, before sorting. No model change was made to reduce it.\n")
    a("## 1. Quantile crossing\n")
    a("### By adjacent pair\n")
    a("| pair | hours crossed | rate |")
    a("|---|---|---|")
    for c in pair_cross.columns[:-1]:
        a(f"| q{c} | {int(pair_cross[c].sum())} | {pair_cross[c].mean():.2%} |")
    a(f"| any pair (row not monotone) | {int(pair_cross['any'].sum())} | {pair_cross['any'].mean():.2%} |")
    a(f"\nLargest single violation per crossed row (MWh/h): median {np.median(mag[mag > 0]):.0f}, "
      f"95th percentile {np.percentile(mag[mag > 0], 95):.0f}, max {mag.max():.0f}. For scale, the mean actual "
      f"demand is {fc['actual'].mean():.0f}.\n")

    def breakdown(key, label):
        g = pair_cross.groupby(key)
        t = g.mean()
        t.insert(0, "hours", g.size())
        a(f"### By {label}\n")
        a("| " + label + " | hours | " + " | ".join(f"q{c}" for c in pair_cross.columns[:-1]) + " | any |")
        a("|---|---|" + "---|" * (len(pair_cross.columns)))
        for k, r in t.iterrows():
            a(f"| {k} | {int(r['hours'])} | " + " | ".join(f"{r[c]:.1%}" for c in pair_cross.columns) + " |")
        a("")
        return t["any"]

    by_hour = breakdown(loc.hour, "local hour")
    by_month = breakdown(pd.Index(loc.strftime("%Y-%m")), "month")
    by_moy = pair_cross["any"].groupby(loc.month).mean()

    def conc(s, name):
        top = s.sort_values(ascending=False)
        share = (s * 0 + 1)  # placeholder to keep types simple
        return (f"{name}: highest {top.index[0]} ({top.iloc[0]:.1%}), lowest {top.index[-1]} ({top.iloc[-1]:.1%}); "
                f"median {s.median():.1%}; {int((s > 0.5).sum())} of {len(s)} above 50%")
    a("### Is it concentrated?\n")
    cm = pair_cross["any"].groupby(pd.Index(loc.strftime("%Y-%m"))).sum()
    ch = pair_cross["any"].groupby(loc.hour).sum()
    a(f"- {conc(by_hour, 'by hour')}. The 6 hours with the most crossings hold {ch.nlargest(6).sum() / ch.sum():.0%} "
      "of all crossed rows (6 of 24 hours would hold 25% if spread evenly).")
    a(f"- {conc(by_month, 'by month')}. The 5 months with the most crossings hold "
      f"{cm.nlargest(5).sum() / cm.sum():.0%} of all crossed rows ({cm.nlargest(5).index.tolist()}).")
    a(f"- By calendar month (pooled over years): " + ", ".join(f"{k:02d} {v:.0%}" for k, v in by_moy.items()) + ".\n")

    # ---- ablation ---------------------------------------------------------------------------------------------
    a("## 2. Feature ablation\n")
    a("Same evaluation hours (scored on the hours every model has a value, as in `lightgbm.md`), same monthly "
      "refit schedule, same LightGBM settings and training rows (rows are filtered on the full feature set so the "
      "hour sets are identical). Only the columns differ. 'Without weather' drops the 18 weather columns and the "
      "2 degree-day columns (both come from weather).\n")
    a("| feature set | n features | MASE | avg pinball | CRPS | cov80 | cov90 | crossed rows |")
    a("|---|---|---|---|---|---|---|---|")
    rows, secs = [], {}
    for name, cols in SETS.items():
        t = time.perf_counter()
        if name == "full":
            res = fc
        else:
            res, _ = L.run_backtest(table, days, cols=cols)
        secs[name] = time.perf_counter() - t
        tab, info, _ = L.compare(res, base, BASELINES)
        r = tab.loc["lightgbm"]
        rows.append({"feature_set": name, "n_features": len(cols), "hours_scored": info["hours_scored"],
                     **{k: r[k] for k in ("mase", "avg_pinball", "crps", "coverage80", "coverage90")},
                     "crossed_rows": int(res["crossed"].sum()), "forecast_rows": len(res)})
        a(f"| {name} | {len(cols)} | {f(r.mase)} | {f(r.avg_pinball, 1)} | {f(r.crps, 1)} | {f(r.coverage80, 3)} | "
          f"{f(r.coverage90, 3)} | {int(res['crossed'].sum())} of {len(res)} |")
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    out.round(6).to_csv(config.REPORTS / "ablation_metrics.csv", index=False)
    a(f"\nHours scored for every row: {rows[0]['hours_scored']}. Columns dropped per set: "
      "weather -> " + ", ".join(F.WEATHER_FEATURES[:1] + ["... 4 vars x 4 cities", "weather_lead", "hdd", "cdd"]) +
      "; lags -> " + ", ".join(F.LAG_FEATURES) + "; calendar only keeps " + ", ".join(F.CALENDAR_FEATURES) + ".\n")
    a("Fit + predict seconds per set: " + ", ".join(f"{k} {v:.0f}" for k, v in secs.items()) +
      f". Total {time.perf_counter() - t0:.0f} s.")
    (config.REPORTS / "lightgbm_diagnostics.md").write_text("\n".join(L_) + "\n", encoding="utf-8")
    print("\n".join(L_))


if __name__ == "__main__":
    main()
