"""Build reports/data_quality.md from the processed parquet files (run scripts/ingest.py first)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_forecast import config, quality  # noqa: E402


def md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(none)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines) + "\n"


def fmt(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d %H:%M UTC")


def main() -> None:
    eia = pd.read_parquet(config.PROCESSED / "eia_hourly.parquet")
    probe = pd.read_parquet(config.PROCESSED / "eia_local_dst_probe.parquet")
    wx = {k: pd.read_parquet(config.PROCESSED / f"weather_{k}.parquet") for k in ("day_ahead", "forecast", "observed")}
    out = ["# Data quality report", "",
           f"Respondent `{config.EIA_RESPONDENT}`, route `{config.EIA_ROUTE}`, "
           f"series codes: demand=`{config.EIA_TYPE_DEMAND}`, day-ahead forecast=`{config.EIA_TYPE_DAY_AHEAD_FORECAST}`. "
           f"Local timezone for derived columns: `{config.TIMEZONE}`.", ""]

    # ---- per-series coverage ------------------------------------------------
    series = {name: quality.normalize_timestamps(g.reset_index(drop=True))
              for name, g in eia.groupby("series")}
    cov = [quality.series_coverage(g.ts_utc, name) for name, g in series.items()]
    out += ["## 1. Coverage per series (EIA, hourly UTC)", ""]
    cov_df = pd.DataFrame(cov)
    cov_df["start"] = cov_df["start"].map(fmt)
    cov_df["end"] = cov_df["end"].map(fmt)
    out += [md_table(cov_df)]

    out += ["## 2. Missing values, duplicates, negative demand", ""]
    rows = []
    for name, g in series.items():
        miss = quality.find_missing_hours(g.ts_utc)
        rows.append({"series": name, "null_values": int(g.value.isna().sum()),
                     "missing_hours": len(miss), "duplicate_timestamps": int(g.ts_utc.duplicated().sum()),
                     "negative_values": len(quality.negative_values(g)),
                     "zero_values": int((g.value == 0).sum())})
    out += [md_table(pd.DataFrame(rows))]
    for name, g in series.items():
        miss = quality.find_missing_hours(g.ts_utc)
        if len(miss):
            # collapse into contiguous gaps
            s = pd.Series(miss)
            gid = (s.diff() != pd.Timedelta(hours=1)).cumsum()
            gaps = s.groupby(gid).agg(["min", "max", "count"]).reset_index(drop=True)
            gaps["min"], gaps["max"] = gaps["min"].map(fmt), gaps["max"].map(fmt)
            out += [f"Gaps in `{name}` ({len(gaps)} contiguous gaps; first 20):", "",
                    md_table(gaps.head(20).rename(columns={"min": "first_missing", "max": "last_missing",
                                                          "count": "hours"}))]

    # ---- overlap -------------------------------------------------------------
    d, f = series["demand"], series["day_ahead_forecast"]
    ov = quality.overlap_window(d.ts_utc, f.ts_utc)
    out += ["## 3. Overlap: actual demand vs day-ahead forecast", ""]
    if ov:
        lo, hi = ov
        d_in = d[(d.ts_utc >= lo) & (d.ts_utc <= hi)]
        f_in = f[(f.ts_utc >= lo) & (f.ts_utc <= hi)]
        both = set(d_in.ts_utc) & set(f_in.ts_utc)
        full = pd.date_range(lo, hi, freq="h", tz="UTC")
        out += [f"- Overlap window: **{fmt(lo)} -> {fmt(hi)}** ({len(full)} hourly slots)",
                f"- Hours with both actual and forecast present: {len(both)}",
                f"- Slots missing in demand: {len(full.difference(pd.DatetimeIndex(d_in.ts_utc)))}; "
                f"missing in forecast: {len(full.difference(pd.DatetimeIndex(f_in.ts_utc)))}", ""]
        m = d_in.merge(f_in, on="ts_utc", suffixes=("_d", "_f"))
        err = (m.value_f - m.value_d)
        out += [f"- EIA/ERCOT day-ahead forecast vs actual (baseline to beat): "
                f"MAE {err.abs().mean():.0f} MWh, MAPE {(err.abs() / m.value_d).mean() * 100:.2f}%, "
                f"bias {err.mean():+.0f} MWh", ""]
    else:
        out += ["No overlap.", ""]

    # ---- outliers --------------------------------------------------------------
    out += ["## 4. Outliers (flagged, not dropped)", "",
            "Rule: |x - median| > 4 x MAD within the same local hour-of-week (168 groups); MAD is the raw "
            "median absolute deviation (no 1.4826 scaling). Computed over the full history, so seasonal swings "
            "and multi-year load growth (no detrending) inflate flag counts, especially in recent years and on the high side; "
            "the flags are candidates for review, not errors.", ""]
    flagged_parts, rows = [], []
    for name, g in series.items():
        fl = quality.flag_outliers(g)
        fl["series"] = name
        flagged_parts.append(fl)
        rows.append({"series": name, "rows": len(fl), "outliers": int(fl.is_outlier.sum()),
                     "pct": f"{fl.is_outlier.mean() * 100:.2f}%",
                     "high": int((fl.is_outlier & (fl.value > fl.groupby('hour_of_week').value.transform('median'))).sum()),
                     "low": int((fl.is_outlier & (fl.value < fl.groupby('hour_of_week').value.transform('median'))).sum())})
    out += [md_table(pd.DataFrame(rows))]
    allfl = pd.concat(flagged_parts, ignore_index=True)
    allfl.to_parquet(config.PROCESSED / "eia_hourly_flagged.parquet", index=False)
    byyear = (allfl[allfl.is_outlier].assign(year=lambda x: x.ts_local.dt.year)
              .pivot_table(index="year", columns="series", values="value", aggfunc="count", fill_value=0)
              .reset_index())
    out += ["Outliers per local year:", "", md_table(byyear)]

    # ---- DST --------------------------------------------------------------------
    out += ["## 5. Daylight-saving time", ""]
    spring = probe[probe.probe.str.startswith("spring")]
    fall = probe[probe.probe.str.startswith("fall")]
    out += ["### How EIA timestamps its data", "",
            "- Route frequency `hourly` is documented as *'One data point for each hour in UTC time'* "
            "(`YYYY-MM-DD\"T\"HH24`); `local-hourly` as local time with a UTC offset (`YYYY-MM-DD\"T\"HH24TZH`).",
            f"- All timestamps here come from `hourly` (UTC), so they are monotonic with no DST ambiguity. "
            f"They are stored as tz-aware UTC in `ts_utc`; `ts_local` is `ts_utc` converted to `{config.TIMEZONE}`.",
            "- Empirical check against the `local-hourly` variant of the same series (demand), requested for the 2024 DST days:", ""]
    chk = []
    for label, g in (("spring_forward 2024-03-10", spring), ("fall_back 2024-11-03", fall)):
        dd = d.set_index("ts_utc").value
        g = g.drop_duplicates("ts_utc").set_index("ts_utc").value
        common = g.index.intersection(dd.index)
        chk.append({"day": label, "local_hourly_rows": len(g),
                    "period_values": ", ".join(probe[probe.probe.str.startswith(label.split()[0])].period_raw.iloc[[0, -1]]),
                    "same_utc_instants_in_hourly": f"{len(common)}/{len(g)}",
                    "values_equal": bool((g.loc[common] == dd.loc[common]).all())})
    out += [md_table(pd.DataFrame(chk))]
    out += ["Interpretation: the local-hourly series skips local hour 02 on spring-forward (offset jumps -06 -> -05) and "
            "repeats local hour 01 on fall-back (-05 then -06); mapped to UTC its instants and values are identical to "
            "the `hourly` series, so `hourly` periods are true UTC instants.", ""]
    out += ["### Hours per DST-transition day in the UTC-normalised data (local calendar day)", ""]
    for name, g in series.items():
        c = quality.dst_day_hour_counts(g.ts_utc)
        c["ok"] = c.hours_present == c.hours_expected
        out += [f"`{name}`", "", md_table(c)]

    # ---- weather ------------------------------------------------------------------
    out += ["## 6. Weather (Open-Meteo)", "",
            f"Variables: {', '.join(config.OM_HOURLY_VARS)}. Three sources:", "",
            f"- `day_ahead` = **Previous Runs API** (`{config.OM_PREVIOUS_RUNS_URL}`), variables requested as "
            f"`<var>{config.OM_LEAD_SUFFIX}` (24 h lead). **This is the training input.**",
            "- `forecast` = Historical Forecast API, kept **only as a same-day comparison** (not a day-ahead input).",
            "- `observed` = Historical Weather archive (EDA/QA only; must never be a forecast input).", ""]
    rows = []
    for kind, df in wx.items():
        for city, g in df.groupby("city"):
            g = g.drop_duplicates("ts_utc")
            miss = quality.find_missing_hours(g.ts_utc)
            nulls = g[config.OM_HOURLY_VARS].isna()
            ok = g[~g[config.OM_HOURLY_VARS].isna().any(axis=1)]
            rows.append({"kind": {"forecast": "forecast (same-day comparison)"}.get(kind, kind), "city": city,
                         "start": fmt(g.ts_utc.min()), "end": fmt(g.ts_utc.max()),
                         "first_complete_hour": fmt(ok.ts_utc.min()),
                         "rows": len(g), "duplicates": int(df[df.city == city].ts_utc.duplicated().sum()),
                         "missing_hours": len(miss), "hours_with_any_null": int(nulls.any(axis=1).sum()),
                         **{f"null_{v}": int(nulls[v].sum()) for v in config.OM_HOURLY_VARS}})
    out += [md_table(pd.DataFrame(rows))]
    da = wx["day_ahead"]
    lead_nulls = da[da.ts_utc < pd.Timestamp(config.TRAIN_START, tz="UTC")]
    post_nulls = da[(da.ts_utc >= pd.Timestamp(config.TRAIN_START, tz="UTC"))][config.OM_HOURLY_VARS].isna().sum().sum()
    out += ["### Day-ahead training window", "",
            f"- Requested start {config.OM_DAY_AHEAD_START}, but the Previous Runs API returns only nulls before "
            f"{fmt(da.dropna().ts_utc.min())} (identical for all 4 cities). Training window therefore starts at "
            f"**{config.TRAIN_START} 00:00 UTC** (`config.TRAIN_START`).",
            f"- Null hours before that date: {int(lead_nulls[config.OM_HOURLY_VARS].isna().any(axis=1).sum() / 4)} per city; "
            f"null values on/after it: {int(post_nulls)}.", "",
            "Open-Meteo request parameters, observed and same-day comparison (besides lat/lon/start/end): "
            + ", ".join(f"`{k}={v}`" for k, v in config.OM_PARAMS.items()), "",
            "Day-ahead request parameters: "
            + ", ".join(f"`{k}={v}`" for k, v in config.OM_PARAMS_DAY_AHEAD.items()), "",
            "Coordinates: " + ", ".join(f"{c} ({la}, {lo})" for c, (la, lo) in config.CITIES.items()), ""]

    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "data_quality.md").write_text("\n".join(out), encoding="utf-8")
    print("wrote", config.REPORTS / "data_quality.md")


if __name__ == "__main__":
    main()
