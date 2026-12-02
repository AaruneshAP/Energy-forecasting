"""Exploratory analysis -> reports/eda.md + reports/figures/*.png (small PNGs)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from energy_forecast import config, quality  # noqa: E402

DPI, SIZE = 70, (6.4, 3.6)
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def save(fig, name: str) -> str:
    config.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(config.FIGURES / name, dpi=DPI)
    plt.close(fig)
    return f"figures/{name}"


def main() -> None:
    eia = pd.read_parquet(config.PROCESSED / "eia_hourly.parquet")
    d = quality.normalize_timestamps(eia[eia.series == "demand"].drop_duplicates("ts_utc")).set_index("ts_utc")
    d = d.dropna(subset=["value"])
    d["mw"] = d["value"]
    loc = d["ts_local"]
    d["hour"], d["dow"], d["month"], d["year"] = loc.dt.hour, loc.dt.day_of_week, loc.dt.month, loc.dt.year
    d["season"] = np.where(d.month.isin([6, 7, 8]), "summer (Jun-Aug)",
                           np.where(d.month.isin([12, 1, 2]), "winter (Dec-Feb)", "other"))
    d["hour_of_week"] = d.dow * 24 + d.hour
    obs = pd.read_parquet(config.PROCESSED / "weather_observed.parquet")
    fc = pd.read_parquet(config.PROCESSED / "weather_forecast.parquet")  # same-day comparison source
    figs, facts = {}, {}

    # 1. hourly profile (local hour of day)
    fig, ax = plt.subplots(figsize=SIZE)
    for s, g in d[d.season != "other"].groupby("season"):
        ax.plot(g.groupby("hour").mw.mean() / 1000, label=s, marker="o", ms=3)
    ax.plot(d.groupby("hour").mw.mean() / 1000, label="all", color="grey", ls="--")
    ax.set(title="ERCOT mean demand by local hour", xlabel="local hour", ylabel="GW")
    ax.legend()
    figs["hourly"] = save(fig, "hourly_profile.png")
    hp = d.groupby("hour").mw.mean()
    facts["peak_hour"], facts["trough_hour"] = int(hp.idxmax()), int(hp.idxmin())
    sp = d[d.season == "summer (Jun-Aug)"].groupby("hour").mw.mean()
    wp = d[d.season == "winter (Dec-Feb)"].groupby("hour").mw.mean()
    facts["summer_peak_hour"], facts["winter_peak_hour"] = int(sp.idxmax()), int(wp.idxmax())

    # 2. daily profile: daily energy through time + day-of-week
    daily = d.mw.resample("D").agg(["sum", "count"])
    daily = daily[daily["count"] == 24]["sum"] / 1000  # complete UTC days only, GWh
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(daily.index, daily.values, lw=0.4)
    ax.plot(daily.rolling(30, center=True).mean(), color="C3", lw=1.2, label="30-day mean")
    ax.set(title="Daily demand (complete UTC days)", ylabel="GWh/day")
    ax.legend()
    figs["daily"] = save(fig, "daily_demand.png")
    dow = d.groupby("dow").mw.mean()
    facts["weekend_vs_weekday_pct"] = float((dow[[5, 6]].mean() / dow[[0, 1, 2, 3, 4]].mean() - 1) * 100)

    # 3. weekly profile (168 hours)
    how = d.groupby("hour_of_week").mw.mean() / 1000
    fig, ax = plt.subplots(figsize=SIZE)
    ax.plot(how.index, how.values, lw=1)
    for k in range(1, 7):
        ax.axvline(k * 24, color="grey", lw=0.4)
    ax.set(title="Mean demand by hour of week (local, Mon 00:00 = 0)", xlabel="hour of week", ylabel="GW")
    ax.set_xticks([12 + 24 * k for k in range(7)], DAYS)
    figs["weekly"] = save(fig, "weekly_profile.png")

    # 4. seasonality: month x year
    my = d.groupby(["year", "month"]).mw.mean().unstack(0) / 1000
    fig, ax = plt.subplots(figsize=SIZE)
    for y in my.columns:
        ax.plot(my.index, my[y], marker="o", ms=3, label=str(y))
    ax.set(title="Mean demand by month, per year", xlabel="month", ylabel="GW")
    ax.legend(ncol=2, fontsize=7)
    figs["season"] = save(fig, "seasonality_month_year.png")
    yr = d.groupby("year").mw.agg(["mean", "max", "count"])
    facts["year_table"] = yr

    # 5. temperature vs demand (observed temperature: EDA only, never a model input)
    temp = obs.groupby("ts_utc").temperature_2m.mean().rename("temp_c")
    j = d[["mw", "hour"]].join(temp, how="inner").dropna()
    fig, ax = plt.subplots(figsize=SIZE)
    hb = ax.hexbin(j.temp_c, j.mw / 1000, gridsize=45, bins="log", mincnt=1, cmap="viridis")
    bins = np.arange(np.floor(j.temp_c.min()), np.ceil(j.temp_c.max()) + 1, 2)
    med = j.groupby(pd.cut(j.temp_c, bins), observed=True).mw.median() / 1000
    ax.plot([i.mid for i in med.index], med.values, color="red", lw=1.5, label="median per 2C bin")
    ax.set(title="Demand vs mean temperature of 4 cities (observed)", xlabel="temperature (C)", ylabel="GW")
    ax.legend()
    figs["temp"] = save(fig, "temperature_vs_demand.png")
    facts["temp_corr"] = float(j.temp_c.corr(j.mw))
    facts["temp_of_min_median_demand"] = float(med.idxmin().mid)
    facts["n_temp_pairs"] = len(j)

    # 6. forecast weather vs observed (sanity: how far the archived forecast is from observed)
    f_t = fc.groupby("ts_utc").temperature_2m.mean().rename("fc")
    cmp = pd.concat([temp, f_t], axis=1, join="inner").dropna()
    facts["fc_vs_obs_temp_mae"] = float((cmp.fc - cmp.temp_c).abs().mean())
    facts["fc_vs_obs_temp_bias"] = float((cmp.fc - cmp.temp_c).mean())
    facts["fc_overlap_rows"] = len(cmp)

    # ---- report ----
    yt = facts["year_table"].reset_index()
    yt["mean"], yt["max"] = yt["mean"].round(0).astype(int), yt["max"].round(0).astype(int)
    lines = [
        "# EDA: ERCOT hourly demand", "",
        f"Data: EIA `{config.EIA_RESPONDENT}` demand `{config.EIA_TYPE_DEMAND}`, {d.index.min():%Y-%m-%d} -> "
        f"{d.index.max():%Y-%m-%d} UTC, {len(d):,} hourly rows. Local-time features use `{config.TIMEZONE}`. "
        "Temperature is the mean of Houston/Dallas/San Antonio/Austin **observed** values, used for exploration only.", "",
        "## Hourly profile", f"![hourly]({figs['hourly']})", "",
        f"- Mean demand peaks at local hour {facts['peak_hour']:02d}:00 and bottoms at {facts['trough_hour']:02d}:00.",
        f"- Peak hour by season: summer {facts['summer_peak_hour']:02d}:00, winter {facts['winter_peak_hour']:02d}:00.", "",
        "## Daily profile", f"![daily]({figs['daily']})", "",
        f"- Weekend demand is {facts['weekend_vs_weekday_pct']:+.1f}% vs weekdays on average.", "",
        "## Weekly profile", f"![weekly]({figs['weekly']})", "",
        "## Seasonality", f"![season]({figs['season']})", "",
        "Per-year mean / max demand (MWh/h):", "",
        "| year | mean | max | hours |", "|---|---|---|---|",
        *[f"| {r.year} | {r['mean']:,} | {r['max']:,} | {r['count']:,} |" for _, r in yt.iterrows()], "",
        "## Temperature vs demand", f"![temp]({figs['temp']})", "",
        f"- Pearson r (temperature, demand): {facts['temp_corr']:.2f} over {facts['n_temp_pairs']:,} hours "
        "(linear r understates a U-shaped relation: demand rises with both heat and cold).",
        f"- Median demand is lowest in the temperature bin around {facts['temp_of_min_median_demand']:.0f} C.", "",
        "## Same-day archived forecast (Historical Forecast API) vs observed temperature",
        f"- Over {facts['fc_overlap_rows']:,} overlapping hours, 4-city mean temperature: MAE "
        f"{facts['fc_vs_obs_temp_mae']:.2f} C, bias {facts['fc_vs_obs_temp_bias']:+.2f} C (forecast - observed).", "",
    ]
    (config.REPORTS / "eda.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", config.REPORTS / "eda.md")


if __name__ == "__main__":
    main()
