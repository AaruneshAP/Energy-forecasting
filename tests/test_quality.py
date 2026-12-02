import json
from datetime import date
from pathlib import Path

import pandas as pd

from energy_forecast import eia, quality

FIX = Path(__file__).parent / "fixtures"


def utc_range(start, end):
    return pd.date_range(start, end, freq="h", tz="UTC")


# ---- DST normalisation -------------------------------------------------------
def test_normalize_naive_assumed_utc_and_local_column():
    df = pd.DataFrame({"ts_utc": pd.to_datetime(["2024-01-15 12:00", "2024-07-15 12:00"]), "v": [1, 2]})
    out = quality.normalize_timestamps(df)
    assert str(out.ts_utc.dt.tz) == "UTC"
    assert out.ts_local.iloc[0].hour == 6 and out.ts_local.iloc[1].hour == 7  # CST -6, CDT -5
    assert out.ts_local.iloc[0].utcoffset().total_seconds() == -6 * 3600
    assert out.ts_local.iloc[1].utcoffset().total_seconds() == -5 * 3600


def test_dst_transition_dates():
    assert quality.dst_transition_dates(2024) == (date(2024, 3, 10), date(2024, 11, 3))
    assert quality.dst_transition_dates(2023) == (date(2023, 3, 12), date(2023, 11, 5))


def test_dst_day_hour_counts_23_and_25():
    ts = pd.Series(utc_range("2024-01-01", "2024-12-31 23:00"))
    c = quality.dst_day_hour_counts(ts).set_index("kind")
    assert c.loc["spring_forward", "hours_present"] == 23
    assert c.loc["fall_back", "hours_present"] == 25
    assert (c.hours_present == c.hours_expected).all()


def test_dst_counts_skip_years_with_partial_transition_day():
    ts = pd.Series(utc_range("2024-03-10 12:00", "2024-12-31 23:00"))  # starts mid-spring-forward day
    assert "spring_forward" not in set(quality.dst_day_hour_counts(ts).kind)


def test_local_hourly_fixture_maps_to_utc_without_dup():
    df = eia.parse_response(json.loads((FIX / "eia_local_sample.json").read_text()), "local-hourly")
    assert not df.ts_utc.duplicated().any()


# ---- gaps / duplicates / negatives ----------------------------------------------
def test_find_missing_hours_detects_gap():
    full = utc_range("2024-01-01 00:00", "2024-01-01 06:00")
    ts = pd.Series(full.delete([2, 3]))
    miss = quality.find_missing_hours(ts)
    assert list(miss) == [full[2], full[3]]


def test_find_missing_hours_respects_explicit_bounds():
    ts = pd.Series(utc_range("2024-01-01 02:00", "2024-01-01 04:00"))
    assert len(quality.find_missing_hours(ts, start="2024-01-01 00:00", end="2024-01-01 05:00")) == 3


def test_no_gap_for_complete_series():
    assert len(quality.find_missing_hours(pd.Series(utc_range("2024-03-09", "2024-03-12")))) == 0


def test_fixture_gap_and_duplicate_detection():
    df = eia.parse_response(json.loads((FIX / "eia_sample.json").read_text()))
    assert [t.hour for t in quality.find_missing_hours(df.ts_utc)] == [2]
    assert len(quality.find_duplicates(df)) == 2  # hour 03 appears twice
    cov = quality.series_coverage(df.ts_utc, "demand")
    assert cov["rows"] == 5 and cov["missing_hours"] == 1 and cov["duplicates"] == 1


def test_negative_values():
    df = pd.DataFrame({"ts_utc": utc_range("2024-01-01", "2024-01-01 02:00"), "value": [5.0, -1.0, 3.0]})
    assert len(quality.negative_values(df)) == 1


def test_overlap_window():
    a = pd.Series(utc_range("2024-01-01", "2024-01-10"))
    b = pd.Series(utc_range("2024-01-05", "2024-01-20"))
    lo, hi = quality.overlap_window(a, b)
    assert lo == pd.Timestamp("2024-01-05", tz="UTC") and hi == pd.Timestamp("2024-01-10", tz="UTC")
    assert quality.overlap_window(a, pd.Series(utc_range("2025-01-01", "2025-01-02"))) is None


# ---- outliers ------------------------------------------------------------------------
def test_flag_outliers_flags_but_keeps_rows():
    idx = pd.date_range("2024-01-01", periods=24 * 7 * 6, freq="h", tz="UTC")  # 6 weeks
    vals = pd.Series(100.0 + (pd.Series(range(len(idx)), index=idx) // 168) % 3, index=idx)  # week-to-week spread, MAD > 0
    df = pd.DataFrame({"ts_utc": idx, "value": vals.values})
    df.loc[300, "value"] = 10_000.0
    out = quality.flag_outliers(df)
    assert len(out) == len(df)  # nothing dropped
    assert out.is_outlier.iloc[300]
    assert out.is_outlier.sum() == 1
