"""Phase 3 tests (offline): leakage, weather lead rule, DF exclusion, quantile sorting, feature definitions."""
import inspect
from datetime import date

import numpy as np
import pandas as pd
import pytest

from energy_forecast import baselines, features as F, lgbm_model as L


def utc(s):
    return pd.Timestamp(s, tz="UTC")


IDX = pd.date_range("2024-01-01", "2024-12-31 23:00", freq="h", tz="UTC")


def make_demand(seed=0):
    rng = np.random.default_rng(seed)
    h = np.asarray(IDX.hour)
    base = 50000 + 8000 * np.sin((h - 15) / 24 * 2 * np.pi) + 3000 * np.sin(np.arange(len(IDX)) / 24 / 58)
    return pd.Series(base + rng.normal(0, 500, len(IDX)), index=IDX, name="demand")


def make_wx(lead: int, seed=1):
    """Wide weather; values encode the lead (+1000*lead) and the hour index so a wrong lead or shift shows."""
    rng = np.random.default_rng(seed + lead)
    n = np.arange(len(IDX))
    cols = {}
    for j, c in enumerate(F.WX_COLS):
        cols[c] = 1000.0 * lead + 10.0 * j + (n % 24) / 100 + rng.normal(0, 1e-3, len(IDX))
    # realistic-ish temperatures so degree-day logic is exercised
    for c in F.CITY_ORDER:
        cols[f"temperature_2m_{c}"] = 15 + 12 * np.sin(n / 24 / 58) + 6 * np.sin((np.asarray(IDX.hour) - 15) / 24 * 6.28) + lead
    return pd.DataFrame(cols, index=IDX)


@pytest.fixture(scope="module")
def data():
    return make_demand(), make_wx(1), make_wx(2)


def local_hours(d):
    return baselines.day_hours(d).tz_convert("America/Chicago").hour.to_numpy()


# ---- weather lead rule -------------------------------------------------------------------------------------
@pytest.mark.parametrize("day", [date(2024, 6, 15), date(2024, 1, 20), date(2024, 12, 25)])
def test_weather_rule_ordinary_days(day):
    hours = baselines.day_hours(day)
    lead = F.weather_lead(hours)
    lh = local_hours(day)
    assert (lead[lh < 10] == 1).all() and (lead[lh >= 10] == 2).all()
    assert (lh < 10).sum() == 10 and len(hours) == 24


def test_weather_rule_forecasts_were_issued_before_origin_on_every_day():
    hours = pd.date_range("2024-01-20", "2026-12-02", freq="h", tz="UTC")
    lead = F.weather_lead(hours)
    loc = hours.tz_convert("America/Chicago")
    origin = pd.DatetimeIndex([baselines.decision_origin(d) for d in loc.date])
    issued = hours - pd.to_timedelta(24 * lead, unit="h")
    assert (issued < origin).all()
    # literal spec everywhere except hours where previous_day1 would be issued exactly at the origin
    day1_spec = loc.hour < 10
    mismatch = day1_spec != (lead == 1)
    assert mismatch.sum() == 3  # one hour on each fall-back day: 2024-11-03, 2025-11-02, 2026-11-01
    assert (hours[mismatch] - pd.Timedelta(hours=24) == origin[mismatch]).all()


def test_weather_rule_spring_forward_day():
    day = date(2024, 3, 10)  # 23 local hours, 02:00 does not exist
    hours = baselines.day_hours(day)
    lh = local_hours(day)
    assert len(hours) == 23 and 2 not in lh
    lead = F.weather_lead(hours)
    assert (lead[lh < 10] == 1).all() and (lead[lh >= 10] == 2).all()
    assert (lead == 1).sum() == 9  # local 0,1,3,...,9


def test_weather_rule_fall_back_day():
    day = date(2024, 11, 3)  # 25 local hours; 01:00 occurs twice
    hours = baselines.day_hours(day)
    lh = local_hours(day)
    assert len(hours) == 25 and (lh == 1).sum() == 2
    lead = F.weather_lead(hours)
    origin = baselines.decision_origin(day)  # 2024-11-02 15:00Z
    # 09:00 CST (15:00Z): previous_day1 would be issued exactly at the origin, so previous_day2 is used
    assert lead[list(hours).index(utc("2024-11-03 15:00"))] == 2
    assert (lead[lh >= 10] == 2).all()
    early = hours < utc("2024-11-03 15:00")
    assert (lead[early] == 1).all() and early.sum() == 10  # local 0,1,1,2..8
    assert ((hours - pd.to_timedelta(24 * lead, unit="h")) < origin).all()


def test_select_weather_reads_only_the_chosen_lead(data):
    _, wx1, wx2 = data
    for day in (date(2024, 6, 15), date(2024, 3, 10), date(2024, 11, 3)):
        hours = baselines.day_hours(day)
        s = F.select_weather(hours, wx1, wx2)
        lead = s["weather_lead"].to_numpy()
        assert set(lead) == {1, 2}
        for c in F.WX_COLS:
            exp = np.where(lead == 1, wx1.loc[hours, c], wx2.loc[hours, c])
            np.testing.assert_array_equal(s[c].to_numpy(), exp)
    # NaN in the unused lead does not leak into the selection
    w1, w2 = wx1.copy(), wx2.copy()
    hours = baselines.day_hours(date(2024, 6, 15))
    lead = F.weather_lead(hours)
    w1.loc[hours[lead == 2], :] = np.nan
    w2.loc[hours[lead == 1], :] = np.nan
    assert not F.select_weather(hours, w1, w2).isna().any().any()


def test_lead_rule_table_columns(data):
    _, wx1, wx2 = data
    t = F.lead_rule_table(wx1, wx2, "2024-06-15 05:00", "2024-06-16 04:00")
    assert set(t.columns) == {"ts_utc", "city", *F.VARS, "lead", "issued_before_valid_h"}
    assert len(t) == 24 * 4 and set(t["lead"]) == {1, 2}
    assert (t["issued_before_valid_h"] == 24 * t["lead"]).all()


# ---- DF exclusion ------------------------------------------------------------------------------------------
def test_no_feature_column_comes_from_df():
    bad = ("df", "day_ahead", "eia")
    for col in F.FEATURES:
        assert not any(b == col.lower() or col.lower().startswith(b + "_") for b in bad), col
    for fn in (F.origin_features, F.build_feature_table, F.demand_lags, L.run_backtest):
        assert not any("df" == p.lower() or "day_ahead" in p.lower() for p in inspect.signature(fn).parameters)
    src = inspect.getsource(F) + inspect.getsource(L)
    for token in ('["df"]', "'df'", "day_ahead_forecast", ".df "):
        assert token not in src, token


def test_perturbing_df_changes_nothing(data):
    demand, wx1, wx2 = data
    hourly = pd.DataFrame({"demand": demand, "df": 1.0}, index=IDX)
    base = F.build_feature_table(hourly["demand"], wx1, wx2, [date(2024, 6, 15)])
    hourly["df"] = -1e9
    got = F.build_feature_table(hourly["demand"], wx1, wx2, [date(2024, 6, 15)])
    pd.testing.assert_frame_equal(base, got)


def test_feature_inventory():
    assert len(F.FEATURES) == 28 == len(set(F.FEATURES))
    assert len(F.CALENDAR_FEATURES) == 5 and len(F.LAG_FEATURES) == 3
    assert len(F.WEATHER_FEATURES) == 18 and len(F.DEGREE_DAY_FEATURES) == 2
    assert "actual" not in F.FEATURES and abs(sum(F.CITY_WEIGHT.values()) - 1) < 1e-12


# ---- leakage -----------------------------------------------------------------------------------------------
@pytest.mark.parametrize("day", [date(2024, 6, 15), date(2024, 3, 10), date(2024, 3, 11), date(2024, 11, 3)])
def test_features_ignore_everything_at_or_after_the_origin(data, day):
    demand, wx1, wx2 = data
    base = F.origin_features(demand, wx1, wx2, day)
    lu = baselines.last_usable_hour(day)
    origin = baselines.decision_origin(day)
    d = demand.copy()
    d.loc[d.index > lu] = 1e9                       # origin-1h, the origin and everything after: not usable
    d.loc[lu + pd.Timedelta(hours=1)] = np.nan
    pd.testing.assert_frame_equal(F.origin_features(d, wx1, wx2, day), base)
    assert (d.index[d.index >= origin - pd.Timedelta(hours=1)].size) > 0
    # weather: cells the rule never reads (the other lead; any valid time after day D) are ignored
    hours = baselines.day_hours(day)
    lead_all = F.weather_lead(IDX)
    w1, w2 = wx1.copy(), wx2.copy()
    w1.loc[IDX[lead_all == 2], :] = 1e9
    w2.loc[IDX[lead_all == 1], :] = -1e9
    w1.loc[w1.index > hours[-1], :] = np.nan
    w2.loc[w2.index > hours[-1], :] = np.nan
    pd.testing.assert_frame_equal(F.origin_features(demand, w1, w2, day), base)
    # teeth: the last usable hour, and a used weather cell, do change the features
    d2 = demand.copy()
    d2.loc[lu] += 1000
    assert not F.origin_features(d2, wx1, wx2, day).equals(base)
    w3 = wx1.copy()
    h0 = hours[F.weather_lead(hours) == 1][0]
    w3.loc[h0, "temperature_2m_houston"] += 5
    assert not F.origin_features(demand, w3, wx2, day).equals(base)


def test_forecasts_ignore_everything_at_or_after_the_origin(data):
    """End to end: features -> monthly refit -> quantile forecast for one origin does not move when demand, DF
    and unused weather cells at or after that origin are perturbed."""
    demand, wx1, wx2 = data
    days = [date(2024, 6, 14), date(2024, 6, 15), date(2024, 6, 16)]
    hist_days = list(pd.date_range("2024-02-01", "2024-06-13").date)
    target = date(2024, 6, 15)  # a non-first day of the chunk
    lu = baselines.last_usable_hour(target)

    def run(dem, w1, w2):
        tab = F.build_feature_table(dem, w1, w2, hist_days + days)
        fc, sched = L.run_backtest(tab, days)
        return fc[fc["origin_day"] == target], sched

    base, sched = run(demand, wx1, wx2)
    assert len(sched) == 1 and sched[0]["train_end"] <= baselines.last_usable_hour(days[0])
    d = demand.copy()
    d.loc[d.index > lu] = 1e9
    lead_all = F.weather_lead(IDX)
    w1, w2 = wx1.copy(), wx2.copy()
    last = baselines.day_hours(target)[-1]
    w1.loc[w1.index > last, :] = np.nan
    w2.loc[w2.index > last, :] = np.nan
    w1.loc[IDX[lead_all == 2], :] = 1e9
    w2.loc[IDX[lead_all == 1], :] = -1e9
    got, _ = run(d, w1, w2)
    # 'actual' is the (perturbed) target kept only for scoring; every forecast column must be unchanged
    assert not got["actual"].equals(base["actual"])
    pd.testing.assert_frame_equal(base.drop(columns="actual"), got.drop(columns="actual"))


def test_refit_training_rows_end_before_the_first_origin(data):
    demand, wx1, wx2 = data
    days = list(pd.date_range("2024-03-01", "2024-03-05").date)
    tab = F.build_feature_table(demand, wx1, wx2, list(pd.date_range("2024-02-01", "2024-03-05").date))
    tr = L.training_rows(tab, days[0])
    assert tr.index.max() == baselines.last_usable_hour(days[0])
    assert tr.index.max() < baselines.decision_origin(days[0])


# ---- feature definitions -----------------------------------------------------------------------------------
def test_lags_and_means(data):
    demand, wx1, wx2 = data
    day = date(2024, 6, 15)
    f = F.origin_features(demand, wx1, wx2, day)
    hours, lu = f.index, baselines.last_usable_hour(day)
    lh = f["hour_local"].to_numpy()
    for t, h, row in zip(hours, lh, f.itertuples()):
        k = 1 if h <= 7 else 2  # hours 00-07 local on D-1 are usable, 08-23 are not
        assert row.lag_same_hour == demand[t - pd.Timedelta(days=k)]
        exp7 = np.mean([demand[t - pd.Timedelta(days=k + i)] for i in range(7)])
        assert row.same_hour_mean7d == pytest.approx(exp7)
    assert (f["mean_last24"] == demand.loc[lu - pd.Timedelta(hours=23): lu].mean()).all()


def test_lag_skips_nonexistent_hour_after_spring_forward(data):
    demand, wx1, wx2 = data
    f = F.origin_features(demand, wx1, wx2, date(2024, 3, 11))
    t = utc("2024-03-11 07:00")  # 02:00 CDT; 02:00 on 2024-03-10 does not exist
    assert f.loc[t, "lag_same_hour"] == demand[utc("2024-03-09 08:00")]  # 02:00 CST on 03-09
    assert not f.isna().any().any()


def test_missing_demand_is_not_filled(data):
    demand, wx1, wx2 = data
    d = demand.copy()
    day = date(2024, 6, 15)
    lu = baselines.last_usable_hour(day)
    d.loc[lu - pd.Timedelta(hours=5)] = np.nan
    f = F.origin_features(d, wx1, wx2, day)
    assert f["mean_last24"].isna().all()
    assert (F.missing_reason(F.build_feature_table(d, wx1, wx2, [day])) == "demand lag input missing").all()


def test_calendar_and_degree_days(data):
    demand, wx1, wx2 = data
    f = F.origin_features(demand, wx1, wx2, date(2024, 7, 4))
    assert (f["is_holiday"] == 1).all() and (f["dow"] == 3).all() and (f["is_weekend"] == 0).all()
    assert (F.origin_features(demand, wx1, wx2, date(2024, 6, 15))["is_weekend"] == 1).all()
    assert (F.origin_features(demand, wx1, wx2, date(2024, 6, 14))["is_holiday"] == 0).all()
    assert (F.origin_features(demand, wx1, wx2, date(2024, 6, 19))["is_holiday"] == 1).all()  # Juneteenth
    # constant 30 C everywhere -> cdd 12, hdd 0; constant 5 C -> hdd 13, cdd 0 (base 18 C)
    for temp, hdd, cdd in ((30.0, 0.0, 12.0), (5.0, 13.0, 0.0)):
        w1, w2 = wx1.copy(), wx2.copy()
        for c in F.CITY_ORDER:
            w1[f"temperature_2m_{c}"] = temp
            w2[f"temperature_2m_{c}"] = temp
        g = F.origin_features(demand, w1, w2, date(2024, 6, 15))
        assert g["temp_weighted"].to_numpy() == pytest.approx(temp) and g["hdd"].to_numpy() == pytest.approx(hdd) and g["cdd"].to_numpy() == pytest.approx(cdd)
    assert F.HDD_CDD_BASE_C == 18.0


# ---- quantile sorting --------------------------------------------------------------------------------------
def test_sort_quantiles_and_crossing_count():
    raw = np.array([[1, 2, 3, 4, 5],        # fine
                    [1, 3, 2, 4, 5],        # q0.1 > q0.5: crossed
                    [5, 4, 3, 2, 1],        # fully reversed
                    [1, 1, 1, 1, 1],        # ties are not crossings
                    [1, 2, 3, 5, 4.5]], float)
    s, crossed = L.sort_quantiles(raw)
    assert crossed.tolist() == [False, True, True, False, True] and crossed.sum() == 3
    assert (np.diff(s, axis=1) >= 0).all()
    np.testing.assert_array_equal(s[0], raw[0])
    np.testing.assert_array_equal(s[2], [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(np.sort(s, axis=1), s)  # sorting is idempotent


def test_predict_sorted_uses_models_and_never_crosses():
    class Stub:
        def __init__(self, v):
            self.v = v

        def predict(self, X):
            return np.full(len(X), self.v)
    # deliberately crossed: q0.05 predicts the highest value
    models = dict(zip(L.QUANTILES, [Stub(9), Stub(7), Stub(5), Stub(3), Stub(1)]))
    X = pd.DataFrame(np.zeros((4, len(F.FEATURES))), columns=F.FEATURES)
    s, crossed = L.predict_sorted(models, X)
    assert crossed.all() and (np.diff(s, axis=1) >= 0).all() and s[0].tolist() == [1, 3, 5, 7, 9]


def test_lightgbm_params_are_defaults_plus_objective():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(300, len(F.FEATURES))), columns=F.FEATURES)
    m = L.fit_one(X, rng.normal(size=300), 0.9)
    p = L.all_params(m)
    assert p["objective"] == "quantile" and float(p["alpha"]) == 0.9
    for k, v in {"learning_rate": 0.1, "num_leaves": 31, "max_depth": -1, "min_data_in_leaf": 20,
                 "bagging_fraction": 1.0, "feature_fraction": 1.0, "lambda_l1": 0.0, "lambda_l2": 0.0,
                 "num_iterations": 100}.items():
        assert float(p[k]) == v, k
    assert m.num_trees() == 100 or m.num_trees() <= 100


def test_usable_hour_boundary_in_features(data):
    """Stamp origin-3h (07:00 Chicago on D-1) is usable; origin-2h (08:00) is not."""
    demand, wx1, wx2 = data
    day = date(2024, 6, 15)
    origin = baselines.decision_origin(day)
    lu = baselines.last_usable_hour(day)
    assert lu == origin - pd.Timedelta(hours=3)
    f = F.origin_features(demand, wx1, wx2, day)
    assert f.loc[utc("2024-06-15 12:00"), "lag_same_hour"] == demand[origin - pd.Timedelta(hours=3)]   # 07:00 -> D-1
    assert f.loc[utc("2024-06-15 13:00"), "lag_same_hour"] == demand[utc("2024-06-13 13:00")]          # 08:00 -> D-2
    assert (f["mean_last24"] == demand.loc[lu - pd.Timedelta(hours=23): lu].mean()).all()
    # origin-2h changes nothing; origin-3h changes the 24 h mean and the 07:00 same-hour mean
    d = demand.copy()
    d.loc[origin - pd.Timedelta(hours=2)] += 5000
    pd.testing.assert_frame_equal(F.origin_features(d, wx1, wx2, day), f)
    d = demand.copy()
    d.loc[origin - pd.Timedelta(hours=3)] += 5000
    g = F.origin_features(d, wx1, wx2, day)
    assert (g["mean_last24"] != f["mean_last24"]).all()
    assert g.loc[utc("2024-06-15 12:00"), "same_hour_mean7d"] != f.loc[utc("2024-06-15 12:00"), "same_hour_mean7d"]
    assert g.loc[utc("2024-06-15 13:00"), "same_hour_mean7d"] == f.loc[utc("2024-06-15 13:00"), "same_hour_mean7d"]
