"""Rolling-origin backtest at the real decision time: one forecast per local day D, issued at 10:00
America/Chicago on D-1 (leads 14-37 h), statsforecast models refit monthly. All timestamps are UTC; the 10:00
deadline is computed in America/Chicago so DST is handled."""
from __future__ import annotations

import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import date

import numpy as np
import pandas as pd

from . import baselines, config, metrics

WINDOW_DAYS = 365                 # trailing training window for statsforecast models and the MASE scale
WINDOW_HOURS = WINDOW_DAYS * 24
LEVELS = [80, 90]
STAT_MODELS = ("autoets", "autoets_zza", "mstl")
POINT_MODELS = ("naive24", "naive168", "eia_df")
ALL_MODELS = ("eia_df", "naive24", "naive168", "autoets", "autoets_zza", "mstl")
FC_COLS = ["mean", "lo80", "hi80", "lo90", "hi90"]


# ---- origins -------------------------------------------------------------------------------------------
def eval_days(hourly: pd.DataFrame, start: str = config.TRAIN_START) -> list[date]:
    """Local days from `start` through the latest complete day (all hours of actual demand present)."""
    last = hourly["demand"].last_valid_index()
    d = pd.Timestamp(start).date()
    days = []
    while baselines.day_hours(d)[-1] <= last:
        days.append(d)
        d = (pd.Timestamp(d) + pd.Timedelta(days=1)).date()
    return days


def refit_schedule(days: list[date]) -> list[list[date]]:
    """Refit at the first evaluation day of every calendar month; each chunk forecasts daily until the next."""
    chunks: list[list[date]] = []
    for d in days:
        if not chunks or (d.year, d.month) != (chunks[-1][0].year, chunks[-1][0].month):
            chunks.append([])
        chunks[-1].append(d)
    return chunks


def origin_inputs(hourly: pd.DataFrame, day: date, window_days: int = WINDOW_DAYS) -> dict:
    """Everything a forecast for `day`, issued at the decision time, may see: demand and DF with hour-beginning
    stamps <= last usable hour (origin - 3h). The DF value for `day` is the benchmark, not an input."""
    origin = baselines.decision_origin(day)
    lu = baselines.last_usable_hour(day)
    demand = hourly["demand"].loc[hourly.index <= lu]
    df_hist = hourly["df"].loc[hourly.index <= lu]
    window = demand.loc[demand.index > lu - pd.Timedelta(hours=window_days * 24)]
    n24, d24 = baselines.seasonal_naive(demand, day, 1, lu, return_depth=True)
    n168, d168 = baselines.seasonal_naive(demand, day, 7, lu, return_depth=True)
    return {"origin": origin, "last_usable": lu, "window": window, "df_history": df_hist,
            "naive24": n24, "naive168": n168, "depth24": d24, "depth168": d168}


# ---- statsforecast worker ------------------------------------------------------------------------------
def _forward(model, y: np.ndarray, steps: np.ndarray) -> np.ndarray:
    r = model.forward(y, h=int(steps.max()), level=LEVELS)
    cols = [r["mean"], r["lo-80"], r["hi-80"], r["lo-90"], r["hi-90"]]
    return np.column_stack([c[steps - 1] for c in cols])


def _run_chunk(args) -> dict:
    """Fit AutoETS (ZZZ), AutoETS (ZZA) and MSTL once at the chunk's first origin on the 365-day window ending at
    that origin's last usable hour, then forecast each day by running the fitted model forward over the history
    usable at that day's decision time. Returns forecasts and per-model seconds (fit + forward)."""
    vals, t0_ns, chunk = args  # chunk: list of (ordinal, last_usable_ns, hour_stamps_ns)
    warnings.filterwarnings("ignore")
    from statsforecast.models import MSTL, AutoETS

    t0 = pd.Timestamp(t0_ns, tz="UTC")
    models = {"autoets": AutoETS(season_length=24), "autoets_zza": AutoETS(season_length=24, model="ZZA"),
              "mstl": MSTL(season_length=[24, 168])}
    secs = dict.fromkeys(models, 0.0)
    prepared = []
    for ordinal, lu_ns, hours_ns in chunk:
        i = int((pd.Timestamp(lu_ns, tz="UTC") - t0) / pd.Timedelta(hours=1))  # index of last usable hour
        w = vals[i + 1 - WINDOW_HOURS: i + 1] if i + 1 >= WINDOW_HOURS else None
        steps = ((np.asarray(hours_ns) - lu_ns) // 3_600_000_000_000).astype(int)
        prepared.append((ordinal, w, steps))
    first = prepared[0][1]
    fit_ok = first is not None and not np.isnan(first).any()
    if fit_ok:
        for k, m in models.items():
            t = time.perf_counter()
            m.fit(first)
            secs[k] += time.perf_counter() - t
    out = {}
    for ordinal, w, steps in prepared:
        ok = fit_ok and w is not None and len(w) == WINDOW_HOURS and not np.isnan(w).any()
        res = {}
        for k, m in models.items():
            if ok:
                t = time.perf_counter()
                res[k] = _forward(m, w, steps)
                secs[k] += time.perf_counter() - t
            else:
                res[k] = None
        res["reason"] = None if ok else "NaN or short training window"
        out[ordinal] = res
    out["_secs"] = secs
    return out


# ---- backtest ------------------------------------------------------------------------------------------
def run_backtest(hourly: pd.DataFrame, days: list[date], workers: int | None = None,
                 log=lambda msg: None) -> tuple[pd.DataFrame, dict]:
    """One row per forecast hour: actual, per-model forecasts (NaN = model not evaluated at that origin), per-origin
    MASE scale, lead, seasonal-naive fallback depth. Also returns timing {model: cpu_seconds, ...}."""
    vals = hourly["demand"].to_numpy(float)
    t0 = hourly.index[0]
    chunks = refit_schedule(days)
    jobs = []
    for ch in chunks:
        jobs.append((vals, t0.value, [(d.toordinal(), baselines.last_usable_hour(d).value,
                                       [h.value for h in baselines.day_hours(d)]) for d in ch]))
    timing = {m: 0.0 for m in STAT_MODELS}
    stat = {}
    t_start = time.perf_counter()
    log(f"start: {len(jobs)} refit chunks, {len(days)} origins")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_run_chunk, j): n for n, j in enumerate(jobs)}
        done = 0
        for f in as_completed(futs):
            r = f.result()
            for k, v in r.pop("_secs").items():
                timing[k] += v
            stat.update(r)
            done += 1
            log(f"chunk {done}/{len(jobs)} done (refit {chunks[futs[f]][0]}) "
                f"elapsed {time.perf_counter() - t_start:.0f}s")

    t = time.perf_counter()
    rows = []
    for d in days:
        inp = origin_inputs(hourly, d)
        hours = baselines.day_hours(d)
        actual = hourly["demand"].reindex(hours).to_numpy()
        point = {"eia_df": baselines.df_forecast(hourly["df"], d).to_numpy(),
                 "naive24": inp["naive24"].to_numpy(), "naive168": inp["naive168"].to_numpy()}
        try:
            scale = metrics.mase_scale(inp["window"].to_numpy(), 24)
        except ValueError:
            scale = np.nan
        frame = pd.DataFrame({"ts_utc": hours, "origin_day": d, "decision_utc": inp["origin"],
                              "lead_h": ((hours - inp["origin"]) / pd.Timedelta(hours=1)).astype(int),
                              "actual": actual, "mase_scale": scale,
                              "naive24_depth": inp["depth24"], "naive168_depth": inp["depth168"]})
        reasons = {}
        for k, v in point.items():
            frame[k] = v
            if np.isnan(v).any():
                reasons[k] = "missing source/DF hour(s)"
                frame[k] = np.nan  # origin-level: any missing input -> origin not evaluated for this model
        s = stat[d.toordinal()]
        for k in STAT_MODELS:
            arr = s[k]
            for j, c in enumerate(FC_COLS):
                frame[f"{k}_{c}"] = np.nan if arr is None else arr[:, j]
            if arr is None:
                reasons[k] = s["reason"]
        frame["reasons"] = ";".join(f"{k}:{v}" for k, v in reasons.items())
        rows.append(frame)
    timing["naive_df_and_scale"] = time.perf_counter() - t
    log(f"naive/DF/scale assembly done in {timing['naive_df_and_scale']:.1f}s")
    return pd.concat(rows, ignore_index=True), timing


# ---- scoring -------------------------------------------------------------------------------------------
def quantiles_for(df: pd.DataFrame, model: str) -> dict:
    """tau -> forecast array. Point models are degenerate distributions (every quantile = the point forecast);
    AutoETS/MSTL use the 80% and 90% interval bounds and the mean (as the median)."""
    if model in STAT_MODELS:
        g = lambda c: df[f"{model}_{c}"].to_numpy()
        return {0.05: g("lo90"), 0.1: g("lo80"), 0.5: g("mean"), 0.9: g("hi80"), 0.95: g("hi90")}
    f = df[model].to_numpy()
    return {t: f for t in (0.05, 0.1, 0.5, 0.9, 0.95)}


def model_available(df: pd.DataFrame, model: str) -> pd.Series:
    col = f"{model}_mean" if model in STAT_MODELS else model
    return df[col].notna()


def _row(s: pd.DataFrame, m: str) -> dict:
    y = s["actual"].to_numpy()
    q = quantiles_for(s, m)
    r = {"model": m, "hours_scored": int(len(s)),
         "mase": metrics.mase(y, q[0.5], s["mase_scale"].to_numpy()),
         "avg_pinball": metrics.avg_pinball(y, q), "crps": metrics.crps_quantile(y, q)}
    if m in STAT_MODELS:
        r["coverage80"] = metrics.coverage(y, q[0.1], q[0.9])
        r["coverage90"] = metrics.coverage(y, q[0.05], q[0.95])
    else:
        r["coverage80"] = r["coverage90"] = np.nan  # point forecast: no interval
    return r


def score(df: pd.DataFrame, models=ALL_MODELS, refs=("eia_df", "naive24")) -> tuple[pd.DataFrame, dict]:
    """Score every model on the hours where actual demand and every model have a value. Adds *_diff_vs_<ref>."""
    avail = pd.DataFrame({m: model_available(df, m) for m in models})
    actual_ok = df["actual"].notna() & df["mase_scale"].notna()
    common = actual_ok & avail.all(axis=1)
    s = df[common]
    tab = pd.DataFrame([_row(s, m) for m in models]).set_index("model")
    for ref in refs:
        for c in ("mase", "avg_pinball", "crps", "coverage80", "coverage90"):
            tab[f"{c}_diff_vs_{ref}"] = tab[c] - tab.loc[ref, c]
    info = {"total_hours": int(len(df)), "actual_missing": int((~actual_ok).sum()),
            "hours_scored": int(common.sum()), "hours_dropped": int((~common).sum()),
            "per_model_unavailable_hours": {m: int((~avail[m]).sum()) for m in models},
            "per_model_unavailable_origins": {m: int(df.loc[~avail[m], "origin_day"].nunique()) for m in models}}
    return tab, info
