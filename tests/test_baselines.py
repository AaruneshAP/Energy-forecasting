from datetime import date

import numpy as np
import pandas as pd
import pytest

from energy_forecast import backtest, baselines


def make_hourly(start="2024-01-01", end="2024-12-31 23:00", seed=0) -> pd.DataFrame:
    idx = pd.date_range(start, end, freq="h", tz="UTC")
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"demand": rng.normal(50000, 5000, len(idx)),
                         "df": rng.normal(50000, 5000, len(idx))}, index=idx)


def utc(s):
    return pd.Timestamp(s, tz="UTC")


# ---- DST alignment -----------------------------------------------------------------------------------------
def test_day_lengths_on_dst_days():
    assert len(baselines.day_hours(date(2024, 3, 10))) == 23
    assert len(baselines.day_hours(date(2024, 11, 3))) == 25
    assert len(baselines.day_hours(date(2024, 6, 1))) == 24
    # origin is local midnight: 06:00Z in winter (CST), 05:00Z in summer (CDT)
    assert baselines.origin_utc(date(2024, 1, 15)) == utc("2024-01-15 06:00")
    assert baselines.origin_utc(date(2024, 7, 15)) == utc("2024-07-15 05:00")


def test_seasonal_naive_spring_forward_23h_day():
    h = make_hourly()
    f = baselines.seasonal_naive(h["demand"], date(2024, 3, 10), 1)
    assert len(f) == 23 and f.index[0] == utc("2024-03-10 06:00") and f.index[-1] == utc("2024-03-11 04:00")
    # local 00:00 CST of Mar 10 <- local 00:00 CST of Mar 9
    assert f.iloc[0] == h.loc[utc("2024-03-09 06:00"), "demand"]
    # local 03:00 CDT (08:00Z) of Mar 10 <- local 03:00 CST (09:00Z) of Mar 9, same wall-clock hour
    assert f.loc[utc("2024-03-10 08:00")] == h.loc[utc("2024-03-09 09:00"), "demand"]
    assert not f.isna().any()


def test_seasonal_naive_day_after_spring_forward_has_nan_for_nonexistent_hour():
    h = make_hourly()
    f = baselines.seasonal_naive(h["demand"], date(2024, 3, 11), 1)  # 02:00 does not exist on Mar 10
    assert len(f) == 24
    assert f.isna().sum() == 1 and np.isnan(f.loc[utc("2024-03-11 07:00")])  # 02:00 CDT
    assert f.loc[utc("2024-03-11 08:00")] == h.loc[utc("2024-03-10 08:00"), "demand"]  # 03:00 CDT both days
    assert baselines.seasonal_naive(h["demand"], date(2024, 3, 17), 7).isna().sum() == 1  # 168: source is Mar 10


def test_seasonal_naive_fall_back_25h_day():
    h = make_hourly()
    f = baselines.seasonal_naive(h["demand"], date(2024, 11, 3), 1)
    assert len(f) == 25 and f.index[0] == utc("2024-11-03 05:00") and f.index[-1] == utc("2024-11-04 05:00")
    # both 01:00 hours (CDT 06:00Z, CST 07:00Z) read the single 01:00 CDT (06:00Z) of Nov 2
    src = h.loc[utc("2024-11-02 06:00"), "demand"]
    assert f.loc[utc("2024-11-03 06:00")] == src and f.loc[utc("2024-11-03 07:00")] == src
    # 02:00 CST (08:00Z) <- 02:00 CDT (07:00Z) of Nov 2
    assert f.loc[utc("2024-11-03 08:00")] == h.loc[utc("2024-11-02 07:00"), "demand"]
    # day after: 25-hour source, ambiguous 01:00 resolves to the standard-time occurrence (07:00Z)
    g = baselines.seasonal_naive(h["demand"], date(2024, 11, 4), 1)
    assert len(g) == 24 and g.loc[utc("2024-11-04 07:00")] == h.loc[utc("2024-11-03 07:00"), "demand"]
    assert g.loc[utc("2024-11-04 06:00")] == h.loc[utc("2024-11-03 05:00"), "demand"]  # 00:00 CST <- 00:00 CDT


def test_df_alignment_on_dst_days():
    h = make_hourly()
    for day, n in [(date(2024, 3, 10), 23), (date(2024, 11, 3), 25)]:
        f = baselines.df_forecast(h["df"], day)
        assert len(f) == n and (f.index == baselines.day_hours(day)).all()
        np.testing.assert_array_equal(f.to_numpy(), h["df"].loc[f.index].to_numpy())
        assert not f.isna().any()
    gap = h.copy()
    gap.loc[utc("2024-11-03 10:00"), "df"] = np.nan
    assert baselines.df_forecast(gap["df"], date(2024, 11, 3)).isna().sum() == 1


# ---- schedule ----------------------------------------------------------------------------------------------
def test_eval_days_end_at_latest_complete_day_and_refit_monthly():
    h = make_hourly("2024-01-01", "2024-03-03 05:00")  # last actual = 23:00 local Mar 2 (CST)
    days = backtest.eval_days(h, "2024-01-20")
    assert days[0] == date(2024, 1, 20) and days[-1] == date(2024, 3, 2)
    h.loc[utc("2024-03-03 05:00"), "demand"] = np.nan  # 23:00 local Mar 2 now missing -> day incomplete
    assert backtest.eval_days(h, "2024-01-20")[-1] == date(2024, 3, 1)
    chunks = backtest.refit_schedule(days)
    assert [c[0] for c in chunks] == [date(2024, 1, 20), date(2024, 2, 1), date(2024, 3, 1)]
    assert sum(len(c) for c in chunks) == len(days)
