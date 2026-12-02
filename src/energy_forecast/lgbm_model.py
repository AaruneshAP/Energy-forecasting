"""LightGBM quantile model and rolling monthly-refit backtest (Phase 3).

One LightGBM regressor per quantile (objective="quantile"), library-default hyperparameters, no tuning.
Quantile forecasts are sorted per hour at prediction time so they never cross; how often that was needed is
recorded. Training rows for a refit are target hours whose stamp is <= the last usable hour at that refit's first
origin, i.e. everything whose actual demand was already observable then (expanding window).
"""
from __future__ import annotations

import time
from datetime import date

import numpy as np
import pandas as pd

from . import backtest as bt
from . import baselines, features, metrics

QUANTILES = (0.05, 0.1, 0.5, 0.9, 0.95)
# Parameters we set explicitly. Everything else is the LightGBM 4.x default (the full resolved set is read back
# from the fitted model by `all_params`). seed / deterministic / force_row_wise / num_threads only make runs
# reproducible. The native lgb.train API is used (the scikit-learn wrapper would need scikit-learn installed).
SET_PARAMS = {"objective": "quantile", "seed": 0, "deterministic": True, "force_row_wise": True,
              "num_threads": 1, "verbose": -1}
NUM_BOOST_ROUND = 100  # LightGBM default num_iterations


def fit_one(X: pd.DataFrame, y: np.ndarray, q: float, cols=features.FEATURES):
    import lightgbm as lgb
    ds = lgb.Dataset(X[list(cols)], label=y)
    return lgb.train({**SET_PARAMS, "alpha": q}, ds, num_boost_round=NUM_BOOST_ROUND)


def all_params(booster) -> dict:
    """Every parameter LightGBM actually used, parsed from the model file's 'parameters:' block."""
    txt = booster.model_to_string().split("parameters:")[-1].split("end of parameters")[0]
    out = {}
    for line in txt.splitlines():
        line = line.strip()
        if line.startswith("[") and ": " in line:
            k, v = line[1:].split("]", 1)[0].split(": ", 1)[0], line.split(": ", 1)[1].rstrip("]")
            out[k] = v
    return out


def fit_models(X: pd.DataFrame, y: np.ndarray, cols=features.FEATURES) -> dict:
    return {q: fit_one(X, y, q, cols) for q in QUANTILES}


def predict_raw(models: dict, X: pd.DataFrame, cols=features.FEATURES) -> np.ndarray:
    return np.column_stack([models[q].predict(X[list(cols)]) for q in QUANTILES])


def predict_sorted(models: dict, X: pd.DataFrame, cols=features.FEATURES) -> tuple[np.ndarray, np.ndarray]:
    """Return (sorted, crossed): sorted is (n, 5) with columns in QUANTILES order, ascending along each row;
    crossed is a boolean (n,) flagging rows where the raw predictions were not already non-decreasing."""
    return sort_quantiles(predict_raw(models, X, cols))


def sort_quantiles(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    crossed = (np.diff(raw, axis=1) < 0).any(axis=1)
    return np.sort(raw, axis=1), crossed


# ---- rolling backtest -------------------------------------------------------------------------------------
def training_rows(table: pd.DataFrame, first_day: date) -> pd.DataFrame:
    """Rows usable for a refit at the origin of `first_day`: stamp <= last usable hour there, all inputs and the
    target present."""
    lu = baselines.last_usable_hour(first_day)
    t = table.loc[table.index <= lu]
    return t[features.missing_reason(t) == ""]


def run_backtest(table: pd.DataFrame, days: list[date], log=lambda m: None, cols=features.FEATURES) -> tuple[pd.DataFrame, list[dict]]:
    """Monthly refit on an expanding window, daily forecasts in between. `table` is the feature table
    (`features.build_feature_table`). Returns (forecast rows for usable hours, refit log)."""
    out, sched = [], []
    for chunk in bt.refit_schedule(days):
        tr = training_rows(table, chunk[0])
        t0 = time.perf_counter()
        models = fit_models(tr, tr["actual"].to_numpy(), cols)
        fit_s = time.perf_counter() - t0
        sched.append({"refit_day": chunk[0], "last_forecast_day": chunk[-1], "n_days": len(chunk),
                      "train_start": tr.index.min(), "train_end": tr.index.max(), "train_rows": len(tr),
                      "fit_seconds": fit_s})
        log(f"refit {chunk[0]}: {len(tr)} train rows, {fit_s:.1f}s")
        for d in chunk:
            rows = table[table["origin_day"] == d]
            ok = rows[features.missing_reason(rows) == ""]
            if ok.empty:
                continue
            raw = predict_raw(models, ok, cols)
            q, crossed = sort_quantiles(raw)
            f = pd.DataFrame(q, index=ok.index, columns=[f"q{q_}" for q_ in QUANTILES])
            for j, q_ in enumerate(QUANTILES):
                f[f"raw_q{q_}"] = raw[:, j]
            f["crossed"] = crossed
            f["origin_day"] = d
            f["refit_day"] = chunk[0]
            f["actual"] = ok["actual"].to_numpy()
            out.append(f)
    return pd.concat(out), sched


# ---- scoring ----------------------------------------------------------------------------------------------
def score_quantiles(y, q: dict, scale) -> dict:
    return {"mase": metrics.mase(y, q[0.5], scale), "avg_pinball": metrics.avg_pinball(y, q),
            "crps": metrics.crps_quantile(y, q), "coverage80": metrics.coverage(y, q[0.1], q[0.9]),
            "coverage90": metrics.coverage(y, q[0.05], q[0.95])}


def compare(fc: pd.DataFrame, base: pd.DataFrame, models=("naive24", "autoets_zza", "mstl")):
    """Score LightGBM and the baselines on the same hours. `fc` = run_backtest output; `base` = the Phase 2
    baseline_forecasts frame (indexed or with ts_utc). Hours are kept only if LightGBM, every listed baseline and
    the MASE scale all have a value. Returns (metrics table, info dict, joined frame)."""
    b = base.set_index("ts_utc")
    j = fc.join(b.drop(columns=["actual", "origin_day"]), how="left")
    avail = pd.DataFrame({m: bt.model_available(j, m) for m in models})
    keep = avail.all(axis=1) & j["mase_scale"].notna()
    s = j[keep]
    scale = s["mase_scale"].to_numpy()
    y = s["actual"].to_numpy()
    rows = {"lightgbm": score_quantiles(y, {q: s[f"q{q}"].to_numpy() for q in QUANTILES}, scale)}
    for m in models:
        r = score_quantiles(y, bt.quantiles_for(s, m), scale)
        if m not in bt.STAT_MODELS:  # point forecast: no interval
            r["coverage80"] = r["coverage90"] = np.nan
        rows[m] = r
    tab = pd.DataFrame(rows).T
    tab.insert(0, "hours_scored", len(s))
    for c in ("mase", "avg_pinball", "crps", "coverage80", "coverage90"):
        tab[f"{c}_lgbm_minus_model"] = tab.loc["lightgbm", c] - tab[c]
    info = {"lgbm_hours": len(j), "hours_scored": int(keep.sum()), "dropped_hours": int((~keep).sum()),
            "unavailable": {m: int((~avail[m]).sum()) for m in models},
            "no_mase_scale": int(j["mase_scale"].isna().sum())}
    return tab, info, j[keep]
