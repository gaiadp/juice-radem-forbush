"""Tests of the B0 detector (tutors' method on daily sums). Synthetic data only. Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import baseline_b0 as b0  # noqa: E402

T = pd.Timestamp


def hourly_table(days=40, per_hour=400.0, start="2025-01-01"):
    idx = pd.date_range(start, periods=24 * days, freq="1h", tz="UTC")
    return pd.DataFrame({"ch8_counts": per_hour, "n_valid_ch": 60.0}, index=idx)


def daily(values, start="2025-01-01"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="1D", tz="UTC"),
                     dtype="float64")


def test_peakless_mean_keeps_values_below_the_mean():
    assert b0.peakless_mean([1, 2, 3, 10]) == 2.0
    assert b0.peakless_mean([5, 5, 5]) == 5.0
    assert b0.peakless_mean([1, np.nan, 3]) == 1.0
    assert np.isnan(b0.peakless_mean([np.nan]))


def test_daily_values_literal_counts_missing_minutes_as_zero_and_gaps_uses_the_rate():
    h = hourly_table(days=6)
    h.loc["2025-01-03 00:00":"2025-01-03 11:00", ["ch8_counts"]] = np.nan   # half a day missing
    h.loc["2025-01-03 00:00":"2025-01-03 11:00", ["n_valid_ch"]] = 0.0
    h.loc["2025-01-04 00:00":"2025-01-04 01:00", ["ch8_counts"]] = np.nan   # 2 hours missing
    h.loc["2025-01-04 00:00":"2025-01-04 01:00", ["n_valid_ch"]] = 0.0
    h.loc["2025-01-05", ["ch8_counts"]] = np.nan                            # whole day missing
    h.loc["2025-01-05", ["n_valid_ch"]] = 0.0
    lit = b0.daily_values(h, "ch8", "literal")
    gap = b0.daily_values(h, "ch8", "gaps", min_coverage=0.8)
    assert lit.loc[T("2025-01-01", tz="UTC"), "value"] == 9600
    assert lit.loc[T("2025-01-03", tz="UTC"), "value"] == 4800
    assert lit.loc[T("2025-01-04", tz="UTC"), "value"] == 8800
    assert lit.loc[T("2025-01-05", tz="UTC"), "value"] == 0                # as Adel: gap day = 0
    assert np.isnan(gap.loc[T("2025-01-05", tz="UTC"), "value"])
    assert np.isnan(b0.daily_values(h.loc[:"2025-01-04"], "ch8", "literal")["value"]).sum() == 0
    assert np.isnan(gap.loc[T("2025-01-03", tz="UTC"), "value"])           # coverage 0.5 < 0.8
    assert gap.loc[T("2025-01-04", tz="UTC"), "value"] == pytest.approx(9600)
    assert gap.loc[T("2025-01-04", tz="UTC"), "coverage"] == pytest.approx(22 / 24)


def hourly_from_daily(values, start="2025-01-01"):
    """Hourly table whose days sum to `values` (NaN = no data that day)."""
    v = np.repeat(np.asarray(values, dtype="float64") / 24, 24)
    h = hourly_table(days=len(values), start=start)
    h["ch8_counts"] = v
    h["n_valid_ch"] = np.where(np.isnan(v), 0.0, 60.0)
    return h


def test_event_view_literal_follows_adel_positional_rule():
    v = np.full(40, 9600.0)
    v[5] = 12000.0                      # peak -> above the mean, removed
    v[16:20] = 8640.0                   # -10% after the predicted day
    h = hourly_from_daily(v)
    t_pred = T("2025-01-15 20:00", tz="UTC")   # window 2025-01-01 20:00 -> 2025-01-29 20:00
    ev = b0.event_view(h, t_pred, "ch8", "literal")
    assert ev.window.iloc[0] == 4 * 400.0                       # partial first day (4 h)
    assert ev.window.iloc[-1] == 20 * 400.0                     # partial last day (20 h)
    assert ev.baseline_days.index[0] == T("2025-01-02", tz="UTC")
    assert ev.baseline_days.index[-1] == T("2025-01-14", tz="UTC")
    assert len(ev.baseline_days) == 13
    assert ev.baseline == 9600.0
    assert ev.deviation.index[0] == T("2025-01-16", tz="UTC")
    assert ev.deviation.index[-1] == T("2025-01-29", tz="UTC")
    assert ev.deviation.loc[T("2025-01-17", tz="UTC")] == pytest.approx(-0.10)
    assert ev.deviation.iloc[-1] == pytest.approx(20 / 24 - 1)  # literal: partial day = fake dip
    gaps = b0.event_view(h, t_pred, "ch8", "gaps")
    assert gaps.baseline_days.index[0] == T("2025-01-02", tz="UTC") and gaps.baseline == 9600.0
    assert gaps.deviation.iloc[-1] == pytest.approx(0.0)       # gaps: rate on the valid minutes


def test_event_view_after_a_gap_literal_is_positional_and_gaps_is_by_date():
    v = np.full(40, 9600.0)
    v[0:8] = np.nan                     # no data until 2025-01-08 (gap)
    v[15:18] = 7200.0                   # low days AFTER the predicted day
    h = hourly_from_daily(v)
    h.loc["2025-01-09 00:00":"2025-01-09 11:00", ["ch8_counts"]] = np.nan   # partial day after the gap
    h.loc["2025-01-09 00:00":"2025-01-09 11:00", ["n_valid_ch"]] = 0.0
    t_pred = T("2025-01-14 06:00", tz="UTC")
    lit = b0.event_view(h, t_pred, "ch8", "literal")
    assert lit.window.index[0] == T("2025-01-09", tz="UTC")              # position 0: first day with data
    assert lit.baseline_days.index[0] == T("2025-01-10", tz="UTC")
    assert lit.baseline_days.index[-1] == T("2025-01-22", tz="UTC")      # reaches after t_pred
    assert lit.baseline == 7200.0
    gap = b0.event_view(h, t_pred, "ch8", "gaps", min_baseline_days=3)
    assert gap.baseline_days.index[0] == T("2025-01-10", tz="UTC")       # 01-09: coverage 0.5 -> NaN
    assert gap.baseline_days.index[-1] == T("2025-01-13", tz="UTC")
    assert gap.baseline == 9600.0
    assert np.isnan(b0.event_view(h, t_pred, "ch8", "gaps", min_baseline_days=7).baseline)


def test_b0_deviation_is_causal():
    v = np.full(30, 9000.0)
    v[20] = 7000.0
    dev = b0.b0_deviation(daily(v), baseline_days=13, min_baseline_days=7)
    assert np.isnan(dev["baseline"].iloc[6]) and dev["baseline"].iloc[7] == 9000.0
    assert dev["baseline"].iloc[20] == 9000.0                  # day 20 is not in its own baseline
    assert dev["x_rel"].iloc[20] == pytest.approx(7000 / 9000 - 1)
    assert dev["baseline"].iloc[21] == 7000.0                  # the only value below the mean


def fd_series(n=60, onset=30, depth=0.10, tau=4.0):
    t = np.arange(n) - onset
    return daily(9000.0 * (1 - depth * np.where(t >= 0, np.exp(-np.clip(t, 0, None) / tau), 0)))


def test_detect_b0_finds_the_onset_with_a_frozen_baseline():
    dev = b0.b0_deviation(fd_series())
    cand = b0.detect_b0(dev, threshold=-0.05, min_days=2)
    assert len(cand) == 1
    assert cand.onset[0] == T("2025-01-31", tz="UTC")
    assert cand.t_min[0] == cand.onset[0]
    assert cand.depth[0] == pytest.approx(-0.10)
    assert cand.baseline[0] == pytest.approx(9000.0)


def test_detect_b0_needs_persistence_and_a_missing_day_breaks_it():
    v = np.full(40, 9000.0)
    v[20] = 8000.0                                            # one low day only
    assert b0.detect_b0(b0.b0_deviation(daily(v)), -0.05, min_days=2).empty
    v = np.full(40, 9000.0)
    v[25], v[26], v[27] = 8000.0, np.nan, 8000.0              # low, missing, low
    assert b0.detect_b0(b0.b0_deviation(daily(v)), -0.05, min_days=2).empty
    assert len(b0.detect_b0(b0.b0_deviation(daily(v)), -0.05, min_days=1)) == 1


def test_run_b0_on_the_hourly_table_and_scope():
    h = hourly_table(days=60)
    fd = fd_series(60).to_numpy() / 9000.0
    h["ch8_counts"] = 400.0 * np.repeat(fd, 24)
    h["in_scope"] = h.index >= T("2025-01-15", tz="UTC")
    for mode in b0.MODES:
        d, cand = b0.run_b0(h, "ch8", mode, threshold=-0.05, min_days=2)
        assert {"value", "baseline", "x_rel"} <= set(d.columns)
        assert cand.onset.tolist() == [T("2025-01-31", tz="UTC")]
        assert cand.method[0] == f"B0-{mode}" and cand.channel[0] == "ch8"
    h["in_scope"] = h.index < T("2025-01-20", tz="UTC")
    assert b0.run_b0(h, "ch8", "gaps")[1].empty


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        b0.daily_values(hourly_table(days=2), "ch8", "adel")


def test_run_b0_gaps_gives_the_onsets_of_the_calibrated_detector():
    # scripts/02b_b0_catalogue.py writes run_b0(mode="gaps"); its threshold comes from the calibration of the
    # detector "B0 ch8" (calibration.detector_score / detector_onsets): both must give the same onsets
    from radem_fd import calibration as cal
    cfg = {"b0": {"channel": "ch8", "window_days": 14, "baseline_days": 13, "min_baseline_days": 7,
                  "min_coverage": 0.8, "threshold": -0.02, "min_days": 2, "merge_gap_d": 2}}
    h = hourly_table(days=60)
    h["ch8_counts"] = 400.0 * np.repeat(fd_series(60).to_numpy() / 9000.0, 24)
    h.loc["2025-02-10 00:00":"2025-02-10 15:00", ["ch8_counts", "n_valid_ch"]] = [np.nan, 0.0]   # a gap
    det = next(d for d in cal.DETECTORS if d.kind == "B0")
    for thr in (-0.02, -0.05):
        b = {**cfg["b0"], "threshold": thr}
        _, cand = b0.run_b0(h, "ch8", "gaps", threshold=thr, min_days=b["min_days"], window_days=b["window_days"],
                            merge_gap_d=b["merge_gap_d"], baseline_days=b["baseline_days"],
                            min_baseline_days=b["min_baseline_days"], min_coverage=b["min_coverage"])
        score = cal.detector_score(det, h, cal.normal_mask(det, h), cfg)
        on = cal.detector_onsets(det, score, thr, cfg)
        assert pd.to_datetime(cand["onset"], utc=True).tolist() == on.tolist() and len(on) >= 1
