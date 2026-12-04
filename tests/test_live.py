"""Phase 3b tests (offline, no real API calls): origin, idempotence, late flag, leakage, DF exclusion, scoring."""
import inspect
import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from energy_forecast import baselines, eia, features as F, lgbm_model as L, live, metrics

ROOT = Path(__file__).resolve().parents[1]
IDX = pd.date_range("2024-01-01", "2025-12-31 23:00", freq="h", tz="UTC")
NOW = pd.Timestamp("2024-06-14 14:30", tz="UTC")  # 09:30 CDT, inside the window; target 2024-06-15; origin 15:00Z
TRAIN_START = date(2024, 5, 1)


def utc(s):
    return pd.Timestamp(s, tz="UTC")


def make_demand(seed=0):
    rng = np.random.default_rng(seed)
    h = np.asarray(IDX.hour)
    base = 50000 + 8000 * np.sin((h - 15) / 24 * 2 * np.pi) + 3000 * np.sin(np.arange(len(IDX)) / 24 / 58)
    return pd.Series(base + rng.normal(0, 500, len(IDX)), index=IDX, name="demand")


def make_wx(lead, seed=1):
    rng = np.random.default_rng(seed + lead)
    n = np.arange(len(IDX))
    cols = {c: 100.0 + 10 * j + (n % 24) / 10 + rng.normal(0, 0.01, len(IDX)) for j, c in enumerate(F.WX_COLS)}
    for c in F.CITY_ORDER:
        cols[f"temperature_2m_{c}"] = 15 + 12 * np.sin(n / 24 / 58) + 6 * np.sin((np.asarray(IDX.hour) - 15) / 3.8) + lead
    return pd.DataFrame(cols, index=IDX)


@pytest.fixture(scope="module")
def hist():
    return live.History(make_demand(), make_wx(1), make_wx(2), {"fake_input.parquet": "00"})


def fake_weather(hours):
    wx = make_wx(1).reindex(hours) + 0.5
    return wx, {c: json.dumps({"fake": c}) for c in F.CITY_ORDER}


def run(history, now=NOW, records=None, dry=True):
    return live.run_snapshot(now, records, lambda: history, fake_weather, dry_run=dry, train_start=TRAIN_START)


@pytest.fixture(scope="module")
def base(hist):
    return run(hist, records=Path("does-not-exist"))


# ---- origin ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("now,target,origin,chi,ist", [
    ("2026-03-07 14:00", date(2026, 3, 8), "2026-03-07 16:00", "2026-03-07T10:00:00-06:00", "2026-03-07T21:30:00+05:30"),
    ("2026-03-08 14:00", date(2026, 3, 9), "2026-03-08 15:00", "2026-03-08T10:00:00-05:00", "2026-03-08T20:30:00+05:30"),
    ("2026-10-31 14:00", date(2026, 11, 1), "2026-10-31 15:00", "2026-10-31T10:00:00-05:00", "2026-10-31T20:30:00+05:30"),
    ("2026-11-01 14:00", date(2026, 11, 2), "2026-11-01 16:00", "2026-11-01T10:00:00-06:00", "2026-11-01T21:30:00+05:30"),
])
def test_origin_across_dst_in_chicago_and_ist(now, target, origin, chi, ist):
    t, o = live.origin_for(utc(now))
    assert t == target and o == utc(origin)
    lab = live.origin_labels(o)
    assert lab["origin_chicago"] == chi and lab["origin_ist"] == ist and lab["origin_utc"].startswith(origin.replace(" ", "T"))


def test_origin_target_is_chicago_today_plus_one_even_when_utc_date_differs():
    # 2026-03-08 03:00Z is still 2026-03-07 21:00 CST
    assert live.origin_for(utc("2026-03-08 03:00"))[0] == date(2026, 3, 8)
    assert live.origin_for(utc("2026-03-08 06:30"))[0] == date(2026, 3, 9)  # 00:30 CST on Mar 8 (clocks change at 08:00Z)


CRONS = tuple(f"{h}:{m:02d}" for h in (14, 15) for m in range(0, 60, 10))   # 14:00 ... 15:50 UTC, 12 slots


def test_at_least_one_cron_slot_is_inside_the_window_every_day_2024_to_2026():
    n_inside = {}
    for d in pd.date_range("2024-01-01", "2026-12-31"):
        hits = []
        for hm in CRONS:
            now = pd.Timestamp(f"{d.date()} {hm}", tz="UTC")
            if live.in_window(now):
                hits.append(hm)
                target, origin = live.origin_for(now)
                assert target == (d + pd.Timedelta(days=1)).date()
                assert pd.Timedelta(minutes=0) < origin - now <= pd.Timedelta(minutes=45)
        assert len(hits) >= 1, (d.date(), hits)
        n_inside[d.date()] = len(hits)
    assert len(n_inside) == 1096
    # winter (CST): 15:20-15:50 UTC; summer (CDT): 14:20-14:50 UTC; the days the clocks change included
    assert set(n_inside.values()) == {4}
    for d, first in ((date(2024, 3, 10), "14:20"), (date(2024, 11, 3), "15:20"), (date(2025, 3, 9), "14:20"),
                     (date(2025, 11, 2), "15:20"), (date(2026, 3, 8), "14:20"), (date(2026, 11, 1), "15:20")):
        slots = [hm for hm in CRONS if live.in_window(pd.Timestamp(f"{d} {hm}", tz="UTC"))]
        assert slots[0] == first and len(slots) == 4, (d, slots)


@pytest.mark.parametrize("day", [date(2024, 6, 14), date(2024, 12, 10), date(2024, 3, 9), date(2024, 11, 2)])
def test_every_slot_in_the_window_leads_to_a_single_record(tmp_path, monkeypatch, day):
    """Run all 12 cron slots of one day (summer, winter, and the days before the clock changes): the first slot
    inside the window saves, every later slot inside the window finds the record and does nothing, the slots
    outside write nothing. One record directory, unchanged by the later slots."""
    calls = {"n": 0}

    def stub(history, wx_live, target, now, train_start):
        calls["n"] += 1
        hours = baselines.day_hours(target)
        q = np.tile(np.array([1.0, 2.0, 3.0, 4.0, 5.0]), (len(hours), 1))
        return {"features": pd.DataFrame({"x": np.arange(len(hours))}, index=hours), "quantiles": q,
                "raw_crossed_hours": 0, "train": {}, "lag_cells_missing": 0,
                "nominal_last_usable": baselines.last_usable_hour(target),
                "effective_last_usable": baselines.last_usable_hour(target)}
    monkeypatch.setattr(live, "make_forecast", stub)
    hist = live.History(pd.Series(dtype=float), pd.DataFrame(), pd.DataFrame(), {"f": "0"})
    statuses, rec_bytes = [], None
    for hm in CRONS:
        now = pd.Timestamp(f"{day} {hm}", tz="UTC")
        r = live.run_snapshot(now, tmp_path, lambda: hist, fake_weather, dry_run=False)
        statuses.append((hm, r["status"], live.in_window(now)))
        if r["status"] == "saved":
            rec_bytes = live.record_path(tmp_path, live.origin_for(now)[0]).read_bytes()
    saved = [s for s in statuses if s[1] == "saved"]
    assert len(saved) == 1 and saved[0][2] is True and calls["n"] == 1
    assert [s[1] for s in statuses if s[2]] == ["saved", "exists", "exists", "exists"]
    assert all(s[1] == "outside window" for s in statuses if not s[2])
    dirs = [x.name for x in tmp_path.iterdir()]
    assert dirs == [live.origin_for(pd.Timestamp(f"{day} 14:00", tz="UTC"))[0].isoformat()]
    assert live.record_path(tmp_path, date.fromisoformat(dirs[0])).read_bytes() == rec_bytes


@pytest.mark.parametrize("now,expect", [
    ("2024-06-14 14:14:59", False),   # 09:14:59 CDT
    ("2024-06-14 14:15:00", True),    # 09:15 CDT: window opens (inclusive)
    ("2024-06-14 14:59:59", True),
    ("2024-06-14 15:00:00", False),   # 10:00 CDT = the origin: closed
    ("2024-12-10 15:14:59", False),   # 09:14:59 CST
    ("2024-12-10 15:15:00", True),
    ("2024-12-10 15:59:59", True),
    ("2024-12-10 16:00:00", False),
])
def test_window_boundaries(now, expect):
    assert live.in_window(utc(now)) is expect


def test_workflow_file():
    y = (ROOT / ".github" / "workflows" / "live.yml").read_text(encoding="utf-8")
    expected = [f'- cron: "{m} {h} * * *"' for h in (14, 15) for m in range(0, 60, 10)]
    assert re.findall(r'- cron: "[^"]+"', y) == expected and len(expected) == 12
    assert "workflow_dispatch:" in y
    assert "workflow_dispatch:" in y and "contents: write" in y
    assert "secrets.EIA_API_KEY" in y and "ref: live-record" in y and "git push origin live-record" in y
    assert "set -x" not in y and not re.search(r"echo[^\n]*secrets\.", y)
    assert "git push origin main" not in y and "HEAD:main" not in y


# ---- secret -------------------------------------------------------------------------------------------------
def test_missing_secret_fails_clearly_and_key_is_scrubbed(monkeypatch):
    monkeypatch.delenv("EIA_API_KEY", raising=False)
    with pytest.raises(SystemExit) as e:
        live.require_eia_key()
    assert "EIA_API_KEY" in str(e.value) and "secret" in str(e.value)
    monkeypatch.setenv("EIA_API_KEY", "   ")
    with pytest.raises(SystemExit):
        live.require_eia_key()
    monkeypatch.setenv("EIA_API_KEY", "abc123SECRET")
    live.require_eia_key()
    assert "abc123SECRET" not in live.scrub("403 for url: https://api.eia.gov/v2/x?api_key=abc123SECRET&a=1")


# ---- record -------------------------------------------------------------------------------------------------
def test_record_fields(base):
    r = base["record"]
    assert base["status"] == "dry-run" and r["target_day"] == "2024-06-15" and "late" not in r
    for k in ("origin_utc", "origin_chicago", "origin_ist", "fetch_time_utc", "code_commit", "input_hashes",
              "demand", "model", "forecasts"):
        assert k in r
    assert r["origin_utc"].startswith("2024-06-14T15:00:00") and r["fetch_time_utc"].startswith("2024-06-14T14:30:00")
    assert len(r["forecasts"]) == 24 and r["minutes_before_origin"] == 30.0
    f0 = r["forecasts"][0]
    assert f0["target_hour_chicago"] == "2024-06-15T00:00:00-05:00" and f0["target_hour_utc"].startswith("2024-06-15T05:00")
    qs = np.array([[f[f"q{t}"] for t in L.QUANTILES] for f in r["forecasts"]])
    assert (np.diff(qs, axis=1) >= 0).all()
    assert "fake_input.parquet" in r["input_hashes"] and "openmeteo_houston.json" in r["input_hashes"]
    assert r["model"]["num_boost_round"] == 100 and r["model"]["params"]["seed"] == 0 and r["model"]["quantiles"] == list(L.QUANTILES)
    assert r["demand"]["shortfall_hours"] == 0
    assert r["code_dirty"] in (True, False, None)


def test_live_features_match_phase3_features_when_nothing_is_missing(hist):
    day = date(2024, 6, 15)
    wx = make_wx(1)
    lu = baselines.last_usable_hour(day)
    a = live.live_features(hist.demand, wx, day, lu)
    b = F.origin_features(hist.demand, wx, wx, day)
    pd.testing.assert_frame_equal(a, b)
    with pytest.raises(ValueError):
        live.live_features(hist.demand, wx, day, lu + pd.Timedelta(hours=1))


# ---- idempotence and late flag -------------------------------------------------------------------------------
def test_second_run_saves_nothing_new(hist, tmp_path, monkeypatch):
    calls = {"n": 0}
    real = L.fit_models

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)
    monkeypatch.setattr(L, "fit_models", counting)
    r1 = run(hist, records=tmp_path, dry=False)
    assert r1["status"] == "saved" and calls["n"] == 1
    p = live.record_path(tmp_path, date(2024, 6, 15))
    before = p.read_bytes()
    r2 = run(hist, now=NOW + pd.Timedelta(minutes=20), records=tmp_path, dry=False)  # 09:50 CDT, still in window
    assert r2["status"] == "exists" and calls["n"] == 1          # no retrain either
    assert p.read_bytes() == before
    assert sorted(x.name for x in tmp_path.iterdir()) == ["2024-06-15"]
    assert (p.parent / "features.csv").exists() and (p.parent / "openmeteo_dallas.json").exists()
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize("now", ["2024-06-14 14:00", "2024-06-14 14:14:59", "2024-06-14 15:00", "2024-06-14 16:30",
                                 "2024-06-15 03:00"])
def test_outside_window_writes_nothing_and_does_not_train(hist, tmp_path, monkeypatch, now):
    monkeypatch.setattr(L, "fit_models", lambda *a, **k: pytest.fail("trained outside the window"))
    r = run(hist, now=utc(now), records=tmp_path, dry=False)
    assert r["status"] == "outside window" and list(tmp_path.iterdir()) == []


def test_missed_day_has_no_record_and_is_listed_in_the_scorecard():
    demand = make_demand()
    recs = [make_rec(date(2025, 6, d), demand) for d in (10, 11, 13)]
    card = live.build_scorecard(recs, demand, now=utc("2025-06-13 14:00"))
    assert "Records: 3; scored: 3" in card and "Missed days (no record, origin deadline passed): 1" in card
    assert card.rstrip().endswith("2025-06-12")
    assert "late" not in card.lower()


def _missed(days, now):
    return live.missed_days({date.fromisoformat(d) for d in days}, utc(now))


def test_missed_day_between_records_12_02_and_12_04():
    assert _missed(["2025-12-02", "2025-12-04"], "2025-12-04 15:00") == [date(2025, 12, 3)]


def test_missed_day_after_last_record_once_deadline_passed():
    # origin of target 12-04 is 10:00 CST on 12-03 = 16:00 UTC; scorecard run after it
    assert _missed(["2025-12-02", "2025-12-03"], "2025-12-03 16:30") == [date(2025, 12, 4)]


def test_nothing_missed_after_last_record_before_deadline():
    assert _missed(["2025-12-02", "2025-12-03"], "2025-12-03 15:59") == []


# ---- leakage ------------------------------------------------------------------------------------------------
def test_retraining_and_forecast_ignore_data_at_or_after_the_origin(hist, base):
    origin = baselines.decision_origin(date(2024, 6, 15))
    d, w1, w2 = hist.demand.copy(), hist.wx1.copy(), hist.wx2.copy()
    d.loc[d.index > baselines.last_usable_hour(date(2024, 6, 15))] = 1e9   # origin-2h (ends 1 h before it) onwards
    d.loc[origin + pd.Timedelta(hours=3)] = np.nan
    w1.loc[w1.index >= origin, :] = -1e9
    w2.loc[w2.index >= origin, :] = np.nan
    got = run(live.History(d, w1, w2, hist.input_hashes), records=Path("nope"))
    np.testing.assert_array_equal([[f[f"q{t}"] for t in L.QUANTILES] for f in got["record"]["forecasts"]],
                                  [[f[f"q{t}"] for t in L.QUANTILES] for f in base["record"]["forecasts"]])
    pd.testing.assert_frame_equal(got["features"], base["features"])
    # teeth: the newest usable demand hour does change the forecast features
    d2 = hist.demand.copy()
    d2.loc[baselines.last_usable_hour(date(2024, 6, 15))] += 5000
    chg = run(live.History(d2, hist.wx1, hist.wx2, hist.input_hashes), records=Path("nope"))
    assert not chg["features"].equals(base["features"])


def test_demand_not_yet_published_is_ignored_and_the_shortfall_recorded(hist):
    """Outside the window (08:30 CDT) the newest usable hour is not yet published: later hours are ignored and the
    shortfall is recorded. `make_forecast` is called directly because the snapshot itself would not run here."""
    day, early = date(2024, 6, 15), pd.Timestamp("2024-06-14 13:30", tz="UTC")   # 08:30 CDT
    wx = make_wx(1).reindex(baselines.day_hours(day)) + 0.5
    a = live.make_forecast(hist, wx, day, early, TRAIN_START)
    assert baselines.last_usable_hour(day) == utc("2024-06-14 12:00")             # 07:00 CDT
    assert a["effective_last_usable"] == utc("2024-06-14 11:00")                  # 08:30: hour ends 07:00, +1 h lag
    assert a["nominal_last_usable"] - a["effective_last_usable"] == pd.Timedelta(hours=1)
    d = hist.demand.copy()
    d.loc[d.index > utc("2024-06-14 11:00")] = 1e9
    b = live.make_forecast(live.History(d, hist.wx1, hist.wx2, hist.input_hashes), wx, day, early, TRAIN_START)
    pd.testing.assert_frame_equal(a["features"], b["features"])
    np.testing.assert_array_equal(a["quantiles"], b["quantiles"])
    # 07:00 CDT target: D-1 07:00 CDT (12:00Z) is the nominal last hour but unpublished -> falls back to D-2
    assert a["features"].loc[utc("2024-06-15 12:00"), "lag_same_hour"] == hist.demand[utc("2024-06-13 12:00")]
    assert a["features"].loc[utc("2024-06-15 10:00"), "lag_same_hour"] == hist.demand[utc("2024-06-14 10:00")]
    stale = hist.demand.copy()
    stale.loc[stale.index > utc("2024-06-10")] = np.nan
    with pytest.raises(live.LiveInputError):
        live.make_forecast(live.History(stale, hist.wx1, hist.wx2, hist.input_hashes), wx, day, early, TRAIN_START)


def published(demand, now, pub_lag_h=1):
    """Mocked publication: an hour stamped T (ends T+1h) appears pub_lag_h after it ends."""
    out = demand.copy()
    out.loc[out.index + pd.Timedelta(hours=1 + pub_lag_h) > now] = np.nan
    return out


@pytest.mark.parametrize("target", [date(2024, 6, 15), date(2024, 12, 11), date(2024, 3, 11), date(2024, 11, 4)])
def test_with_a_one_hour_publication_lag_the_shortfall_is_zero_everywhere_in_the_window(target):
    """Every minute of the window, both seasons and the days around both DST changes: stamps that follow the new
    rule (T <= O - 3h) are already published under a 1 h lag, so nothing is missing."""
    demand = make_demand()
    origin = baselines.decision_origin(target)
    nominal = baselines.last_usable_hour(target)
    for m in range(0, 45):
        now = origin - pd.Timedelta(minutes=45 - m)
        assert live.in_window(now)
        nom, eff = live.demand_cutoffs(published(demand, now, 1), target, now)
        assert nom == nominal and eff == nominal, (target, now)
    # a slower feed (2 h lag) would give a shortfall of 1 h: the field really measures it
    now = origin - pd.Timedelta(minutes=45)
    nom, eff = live.demand_cutoffs(published(demand, now, 2), target, now)
    assert nom - eff == pd.Timedelta(hours=1)


@pytest.mark.parametrize("now,train_start", [("2024-06-14 14:15", TRAIN_START), ("2024-12-10 15:15", date(2024, 11, 1))])
def test_snapshot_record_has_zero_shortfall_under_a_one_hour_publication_lag(hist, now, train_start):
    now = utc(now)
    h2 = live.History(published(hist.demand, now, 1), hist.wx1, hist.wx2, hist.input_hashes)
    r = live.run_snapshot(now, Path("nope"), lambda: h2, fake_weather, dry_run=True, train_start=train_start)
    d = r["record"]["demand"]
    assert d["shortfall_hours"] == 0 and d["last_used_utc"] == d["nominal_last_usable_utc"]
    assert r["record"]["minutes_before_origin"] == 45.0


def test_missing_live_weather_fails_loudly(hist):
    def bad(hours):
        wx, raw = fake_weather(hours)
        wx.iloc[3, 0] = np.nan
        return wx, raw
    with pytest.raises(live.LiveInputError):
        live.run_snapshot(NOW, Path("nope"), lambda: hist, bad, dry_run=True, train_start=TRAIN_START)


# ---- DF exclusion ----------------------------------------------------------------------------------------------
def test_df_is_not_used_in_live_code(monkeypatch, tmp_path):
    src = inspect.getsource(live)
    for tok in ("day_ahead_forecast", "EIA_TYPE_DAY_AHEAD", '"DF"', "'DF'", '["df"]', "eia_df"):
        assert tok not in src, tok
    for s in ("live_snapshot.py", "live_score.py"):
        t = (ROOT / "scripts" / s).read_text(encoding="utf-8")
        assert "day_ahead_forecast" not in t and '"DF"' not in t
    assert not any(c.lower() in ("df", "eia_df") or c.lower().startswith("df_") for c in F.FEATURES)
    seen = []

    def fake_fetch(type_code, **k):
        seen.append(type_code)
        return pd.DataFrame({"ts_utc": pd.date_range("2024-01-01", periods=5, freq="h", tz="UTC"),
                             "value": 1.0})
    monkeypatch.setattr(eia, "fetch_series", fake_fetch)
    live.refresh_demand(tmp_path, NOW)
    assert seen == ["D"]
    assert pd.read_parquet(tmp_path / "eia_demand.parquet").columns.tolist() == ["ts_utc", "demand"]


# ---- scoring ------------------------------------------------------------------------------------------------------
def make_rec(day, demand, offset=100.0, shift=0):
    hours = baselines.day_hours(day)
    y = demand.reindex(hours).to_numpy()
    lu = baselines.last_usable_hour(day)
    rows = []
    for i, h in enumerate(hours):
        base = y[(i - shift) % len(y)] if shift else y[i]
        rows.append({"target_hour_chicago": h.tz_convert("America/Chicago").isoformat(), "target_hour_utc": h.isoformat(),
                     "q0.05": base + offset - 300, "q0.1": base + offset - 200, "q0.5": base + offset,
                     "q0.9": base + offset + 200, "q0.95": base + offset + 300})
    return {"target_day": day.isoformat(), "forecasts": rows,
            "origin_chicago": baselines.decision_origin(day).tz_convert("America/Chicago").isoformat(),
            "demand": {"last_used_utc": lu.isoformat(), "shortfall_hours": 0}}


@pytest.mark.parametrize("day,n", [(date(2025, 3, 9), 23), (date(2025, 11, 2), 25), (date(2025, 6, 10), 24)])
def test_scoring_alignment_on_dst_days(day, n):
    demand = make_demand()
    rec = make_rec(day, demand, offset=100.0)
    s = live.score_record(rec, demand)
    assert s["status"] == "scored" and s["n_hours"] == n
    lu = baselines.last_usable_hour(day)
    win = demand.loc[(demand.index <= lu) & (demand.index > lu - pd.Timedelta(days=365))]
    scale = metrics.mase_scale(win.to_numpy(), 24)
    assert s["mase"] == pytest.approx(100.0 / scale)
    # constant +100 offset: pinball(0.5)=50, pinball(0.1)=0.9*100... compute independently
    y = demand.reindex(baselines.day_hours(day)).to_numpy()
    exp = np.mean([np.mean(np.maximum(t * (y - (y + 100 + d)), (t - 1) * (y - (y + 100 + d))))
                   for t, d in ((0.1, -200), (0.5, 0), (0.9, 200))])
    assert s["avg_pinball"] == pytest.approx(exp)
    assert s["coverage80"] == 1.0 and s["coverage90"] == 1.0
    # misaligned by one hour -> different (the join really is on the UTC stamp)
    bad = live.score_record(make_rec(day, demand, offset=100.0, shift=1), demand)
    assert bad["mase"] != pytest.approx(s["mase"])
    # an hour without an actual yet -> pending, not scored
    d2 = demand.copy()
    d2.loc[baselines.day_hours(day)[-1]] = np.nan
    assert live.score_record(rec, d2) == {"status": "pending", "n_missing": 1}


def test_naive24_is_not_available_the_day_after_spring_forward_but_model_is_scored():
    demand = make_demand()
    s = live.score_record(make_rec(date(2025, 3, 10), demand), demand)
    assert s["status"] == "scored" and np.isnan(s["naive24_mase"]) and not np.isnan(s["mase"])
    s2 = live.score_record(make_rec(date(2025, 6, 10), demand), demand)
    assert not np.isnan(s2["naive24_mase"])


def test_scorecard_summary_counts():
    demand = make_demand()
    recs = [make_rec(date(2025, 6, d), demand) for d in (10, 11)] + [make_rec(date(2025, 12, 31), demand)]  # last: no actuals yet
    card = live.build_scorecard(recs, demand, now=utc("2025-12-30 15:00"))
    missed = (date(2025, 12, 31) - date(2025, 6, 10)).days + 1 - 3
    assert "Records: 3; scored: 2; waiting for actuals: 1" in card
    assert f"Missed days (no record, origin deadline passed): {missed}" in card
    assert "| all | 2 | 48 |" in card and "waiting for actuals" in card


# ---- code_dirty ---------------------------------------------------------------------------------------------------
def _temp_repo(tmp_path, monkeypatch):
    import subprocess

    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t", *a],
                       check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / ".gitignore").write_text("data/\n.venv/\n")
    (tmp_path / "tracked.py").write_text("x = 1\n")
    git("add", "-A")
    git("commit", "-q", "-m", "init")
    monkeypatch.setattr(live.config, "ROOT", tmp_path)
    monkeypatch.delenv("GITHUB_SHA", raising=False)
    return tmp_path


def test_code_dirty_is_false_with_an_untracked_live_record_checkout(tmp_path, monkeypatch):
    repo = _temp_repo(tmp_path, monkeypatch)
    (repo / "live-record" / "records").mkdir(parents=True)          # the nested checkout of the live-record branch
    (repo / "live-record" / "records" / "a.json").write_text("{}")
    (repo / "data" / "live_cache").mkdir(parents=True)               # gitignored folders
    (repo / "data" / "live_cache" / "x.parquet").write_text("p")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "y").write_text("v")
    info = live.code_info()
    assert info["code_dirty"] is False and len(info["code_commit"]) == 40


def test_code_dirty_is_true_when_a_tracked_file_is_modified(tmp_path, monkeypatch):
    repo = _temp_repo(tmp_path, monkeypatch)
    (repo / "tracked.py").write_text("x = 2\n")
    assert live.code_info()["code_dirty"] is True


def test_workflow_concurrency_serialises_runs_and_never_cancels_a_running_one():
    y = (ROOT / ".github" / "workflows" / "live.yml").read_text(encoding="utf-8")
    m = re.search(r"^concurrency:\n  group: (\S+)\n  cancel-in-progress: (\S+)\n", y, re.M)
    assert m, "top-level concurrency block missing"
    group, cancel = m.groups()
    assert group == "live-record" and "${{" not in group     # one constant group: every run shares it
    assert cancel == "false" and "cancel-in-progress: true" not in y
    assert "queue:" not in y                                  # default queue: one running, one pending
