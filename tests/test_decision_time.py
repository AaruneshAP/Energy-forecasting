"""Decision-time tests: origin = 10:00 America/Chicago on D-1, with a 1-hour lag on actual demand."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from energy_forecast import backtest, baselines


def utc(s):
    return pd.Timestamp(s, tz="UTC")


def make_hourly(start="2024-04-01", end="2024-07-31 23:00", seed=1, unique=False) -> pd.DataFrame:
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    if unique:  # demand value = hours since start: every source hour is identifiable
        vals = np.arange(len(idx), dtype=float)
        return pd.DataFrame({"demand": vals, "df": vals + 0.5}, index=idx)
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"demand": rng.normal(50000, 5000, len(idx)),
                         "df": rng.normal(50000, 5000, len(idx))}, index=idx)


# ---- origin, DST, time zones ---------------------------------------------------------------------------
@pytest.mark.parametrize("day,origin,ist", [
    (date(2024, 1, 16), "2024-01-15 16:00", "21:30"),   # CST, UTC-6
    (date(2024, 7, 16), "2024-07-15 15:00", "20:30"),   # CDT, UTC-5
    (date(2024, 3, 10), "2024-03-09 16:00", "21:30"),   # D-1 still CST
    (date(2024, 3, 11), "2024-03-10 15:00", "20:30"),   # D-1 is the spring-forward day, 10:00 is CDT
    (date(2024, 11, 3), "2024-11-02 15:00", "20:30"),
    (date(2024, 11, 4), "2024-11-03 16:00", "21:30"),   # D-1 is the fall-back day, 10:00 is CST
])
def test_decision_origin_utc_and_ist_label(day, origin, ist):
    assert baselines.decision_origin(day) == utc(origin)
    label = baselines.decision_times_label(day)
    assert f"{ist} IST (UTC+05:30)" in label and "10:00" in label
    # IST really is UTC+05:30 at that instant
    assert (baselines.decision_origin(day) + baselines.IST_OFFSET).strftime("%H:%M") == ist


def test_leads_are_14_to_37_hours():
    h = baselines.day_hours(date(2024, 6, 15))
    lead = (h - baselines.decision_origin(date(2024, 6, 15))) / pd.Timedelta(hours=1)
    assert lead.min() == 14 and lead.max() == 37
    # DST days: 23-hour day ends at lead 36, 25-hour day at lead 38
    for day, last in [(date(2024, 3, 10), 36), (date(2024, 11, 3), 38)]:
        hh = baselines.day_hours(day)
        assert (hh[0] - baselines.decision_origin(day)) / pd.Timedelta(hours=1) == 14
        assert (hh[-1] - baselines.decision_origin(day)) / pd.Timedelta(hours=1) == last


# ---- usable-hour rule: end >= 2 h before the origin (stamp <= origin - 3 h) -------------------------------------------------------------------------------------
@pytest.mark.parametrize("day", [date(2024, 6, 15), date(2024, 5, 20), date(2024, 7, 20)])
def test_lag_rule_last_usable_hour_ends_two_hours_before_origin(day):
    h = make_hourly()
    origin = baselines.decision_origin(day)
    lu = baselines.last_usable_hour(day)
    assert lu == origin - pd.Timedelta(hours=3)
    assert lu + pd.Timedelta(hours=1) == origin - pd.Timedelta(hours=2)  # its end is exactly 2 h before origin
    assert lu.tz_convert(baselines.TZ).hour == 7  # 07:00 America/Chicago on D-1
    inp = backtest.origin_inputs(h, day, window_days=30)
    assert inp["window"].index.max() == lu and len(inp["window"]) == 30 * 24
    assert inp["df_history"].index.max() == lu
    # the hours stamped origin-2h and origin-1h (ending 1 h and 0 h before the origin) and the origin are not usable
    for bad in (origin - pd.Timedelta(hours=2), origin - pd.Timedelta(hours=1), origin):
        assert bad not in inp["window"].index


def test_lag_rule_boundary_hours():
    """Hour stamped origin-3h is an input (changing it changes the window); origin-2h is not."""
    day, h = date(2024, 6, 15), make_hourly()
    origin = baselines.decision_origin(day)
    base = backtest.origin_inputs(h, day, window_days=30)
    p = h.copy()
    p.loc[origin - pd.Timedelta(hours=2), "demand"] = 1e9
    assert backtest.origin_inputs(p, day, window_days=30)["window"].equals(base["window"])
    q = h.copy()
    q.loc[origin - pd.Timedelta(hours=3), "demand"] = 1e9
    assert not backtest.origin_inputs(q, day, window_days=30)["window"].equals(base["window"])


def test_naive_falls_back_to_older_day_for_hours_not_yet_usable():
    day, h = date(2024, 6, 15), make_hourly(unique=True)
    lu = baselines.last_usable_hour(day)  # 2024-06-14 12:00Z = 07:00 CDT on D-1
    f, depth = baselines.seasonal_naive(h["demand"], day, 1, lu, return_depth=True)
    hours = baselines.day_hours(day)
    loc = hours.tz_convert(baselines.TZ)
    for k in range(24):
        assert loc[k].hour == k
        src = hours[k] - pd.Timedelta(hours=24 if k <= 7 else 48)  # no DST in June
        assert depth[k] == (1 if k <= 7 else 2)
        assert f.iloc[k] == h.loc[src, "demand"]
        assert src <= lu
    assert (depth == 1).sum() == 8 and (depth == 2).sum() == 16
    # 168: D-7 is always long before the origin -> never falls back
    f7, d7 = baselines.seasonal_naive(h["demand"], day, 7, lu, return_depth=True)
    assert (d7 == 1).all() and f7.iloc[5] == h.loc[hours[5] - pd.Timedelta(days=7), "demand"]


def test_naive_fallback_dst_alignment_on_decision_origin():
    h = make_hourly("2024-02-01", "2024-12-31 23:00", unique=True)
    # target = 25-hour fall-back day: both repeated 01:00 hours read the same wall-clock source, nothing is NaN
    day = date(2024, 11, 3)
    lu = baselines.last_usable_hour(day)
    f, depth = baselines.seasonal_naive(h["demand"], day, 1, lu, return_depth=True)
    assert len(f) == 25 and not f.isna().any()
    assert f.loc[utc("2024-11-03 06:00")] == f.loc[utc("2024-11-03 07:00")]
    # target = 23-hour spring-forward day: 23 values, all sources usable
    day = date(2024, 3, 10)
    f, depth = baselines.seasonal_naive(h["demand"], day, 1, baselines.last_usable_hour(day), return_depth=True)
    assert len(f) == 23 and not f.isna().any()
    # day after spring-forward: nonexistent 02:00 source is NaN, not silently replaced
    day = date(2024, 3, 11)
    f = baselines.seasonal_naive(h["demand"], day, 1, baselines.last_usable_hour(day))
    assert f.isna().sum() == 1 and np.isnan(f.loc[utc("2024-03-11 07:00")])


# ---- leakage -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("day", [date(2024, 6, 15), date(2024, 5, 20), date(2024, 7, 4)])
def test_no_leakage_after_last_usable_hour(day):
    """Perturbing any value after the last usable hour (everything the lag rule excludes, including the
    benchmark day itself) must not change inputs or forecasts of this origin."""
    h = make_hourly()
    lu = baselines.last_usable_hour(day)
    base = backtest.origin_inputs(h, day, window_days=30)
    p = h.copy()
    after = p.index > lu
    p.loc[after, "demand"] = 1e9
    p.loc[after, "df"] = -1e9
    p.loc[lu + pd.Timedelta(hours=1), "demand"] = np.nan
    got = backtest.origin_inputs(p, day, window_days=30)
    for k in ("window", "df_history", "naive24", "naive168"):
        pd.testing.assert_series_equal(got[k], base[k])
    np.testing.assert_array_equal(got["depth24"], base["depth24"])
    assert got["last_usable"] == base["last_usable"] == lu
    # the value at the last usable hour is an input, so changing it does change the inputs (the check has teeth)
    q = h.copy()
    q.loc[lu, "demand"] = 1e9
    assert not backtest.origin_inputs(q, day, window_days=30)["window"].equals(base["window"])


def test_no_leakage_stat_model_forecast_identical():
    from statsforecast.models import AutoETS

    day, h = date(2024, 6, 15), make_hourly()
    lu = baselines.last_usable_hour(day)
    p = h.copy()
    p.loc[p.index > lu, "demand"] = 1e9
    y = backtest.origin_inputs(h, day, window_days=30)["window"].to_numpy()
    y2 = backtest.origin_inputs(p, day, window_days=30)["window"].to_numpy()
    np.testing.assert_array_equal(y, y2)
    steps = (baselines.day_hours(day) - lu) // pd.Timedelta(hours=1)
    a = backtest._forward(AutoETS(season_length=24, model="ANA").fit(y), y, np.asarray(steps))
    b = backtest._forward(AutoETS(season_length=24, model="ANA").fit(y2), y2, np.asarray(steps))
    np.testing.assert_array_equal(a, b)
    assert steps.min() == 17 and a.shape == (24, 5)
