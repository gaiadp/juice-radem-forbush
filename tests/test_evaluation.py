"""Tests of the NASA loader and of the many-to-one comparison (no real data needed). Run: pytest -q"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd.evaluation import (candidates_near, confirmed_fraction, group_predictions,  # noqa: E402
                                 group_table, nasa_comparison, shift_circular,
                                 window_bad_fraction)
from radem_fd.io import load_nasa_predictions  # noqa: E402

T = pd.Timestamp


def test_loader_fixes_the_year_typo_and_skips_other_files(tmp_path):
    pd.DataFrame({
        "activity_id": ["2025-08-14T19:15:00-CME-001", "2025-01-01T02:24:00-CME-001"],
        "link": ["x", "y"],
        "predicted_impact_time": ["0205-08-17T10:00Z", "2025-01-03T03:50Z"],
        "impact_type": ["Glancing Blow", "Impact"],
    }).to_csv(tmp_path / "Juice_impacts_2025.csv", index=False)
    (tmp_path / "Juice_impacts_2025.csv:Zone.Identifier").write_text("[ZoneTransfer]\nZoneId=3\n")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        n = load_nasa_predictions(tmp_path)
    assert len(n) == 2 and n.source_file.unique().tolist() == ["Juice_impacts_2025.csv"]
    assert T("2025-08-17 10:00", tz="UTC") in set(n.predicted_impact_time)
    assert any("0205-08-17" in str(x.message) for x in w)


def test_group_predictions_span_and_chain():
    t = pd.to_datetime(["2025-01-01 00:00", "2025-01-02 12:00", "2025-01-03 06:00", "2025-01-10 00:00"], utc=True)
    assert group_predictions(t, 48, "span").tolist() == [0, 0, 1, 2]    # 3rd is 54 h after the 1st
    assert group_predictions(t, 48, "chain").tolist() == [0, 0, 0, 1]   # 18 h after the 2nd


def test_window_bad_fraction_counts_bins_outside_the_grid_as_bad():
    idx = pd.date_range("2025-01-01", periods=100, freq="1h", tz="UTC")
    bad = pd.Series(False, index=idx)
    bad.iloc[50:60] = True
    f = window_bad_fraction(bad, [idx[55], idx[20], idx[0]], 10)
    assert np.isclose(f[0], 10 / 21) and f[1] == 0 and np.isclose(f[2], 10 / 21)


def test_nasa_comparison_is_many_to_one_with_undeterminable():
    idx = pd.date_range("2025-01-01", periods=24 * 30, freq="1h", tz="UTC")
    bad = pd.Series(False, index=idx)
    bad.iloc[24 * 20:24 * 23] = True                                          # 21-23/01: SEP or gap
    cand = pd.DataFrame({"onset": pd.to_datetime(["2025-01-05 12:00", "2025-01-12 00:00",
                                                  "2025-01-12 20:00"], utc=True)})
    nasa = pd.DataFrame({
        "predicted_impact_time": pd.to_datetime(["2025-01-05 02:00", "2025-01-05 20:00",   # same FD
                                                 "2025-01-12 10:00",                       # two FDs
                                                 "2025-01-22 00:00",                       # bad window
                                                 "2025-01-27 00:00"], utc=True),           # nothing
        "impact_type": ["Impact", "Glancing Blow", "Impact", "Impact", "Minor Impact"]})
    out = nasa_comparison(cand, nasa, 24, bad)
    assert out.status.tolist() == ["confirmed", "confirmed", "confirmed", "undeterminable", "not_observed"]
    assert out.lag_h.iloc[0] == 10 and out.lag_h.iloc[1] == -8                # onset - prediction
    assert out.ambiguous.tolist() == [False, False, True, False, False]
    assert out.group.tolist() == [0, 0, 1, 2, 3]
    assert confirmed_fraction(out.status) == 0.75                             # undeterminable left out
    g = group_table(out)
    assert g.status.tolist() == ["confirmed", "confirmed", "undeterminable", "not_observed"]
    assert g.impact_type.iloc[0] == "Impact"                                  # strongest of the group


def test_candidates_near_and_circular_shift():
    on = pd.to_datetime(["2025-01-02", "2025-01-05"], utc=True)
    n, near, lag = candidates_near(on, pd.to_datetime(["2025-01-04 12:00"], utc=True), 24)
    assert n[0] == 1 and near[0] == on[1] and lag[0] == 12
    s = shift_circular(pd.to_datetime(["2025-12-30"], utc=True), 72, T("2025-01-01", tz="UTC"),
                       T("2026-01-01", tz="UTC"))
    assert s[0] == T("2025-01-02", tz="UTC")


def test_merge_onsets_one_event_per_group():
    from radem_fd.evaluation import merge_onsets
    t0 = pd.Timestamp("2025-03-01", tz="UTC")
    on = [t0, t0 + pd.Timedelta("20h"), t0 + pd.Timedelta("10D"), t0 - pd.Timedelta("3h")]
    m = merge_onsets(on, tol_h=48)
    assert list(m) == [t0 - pd.Timedelta("3h"), t0 + pd.Timedelta("10D")]


def test_depth_matched_sample_follows_the_real_distribution():
    from radem_fd.evaluation import depth_matched_sample
    rng = np.random.default_rng(0)
    real = np.r_[np.full(10, -0.05), np.full(10, -0.15), np.nan]
    syn = np.r_[rng.uniform(-0.30, 0.0, 5000), np.nan]
    idx = depth_matched_sample(real, syn, n_per_real=5, n_bins=2, rng=1)
    v = syn[idx]
    assert len(idx) == 20 * 5 and np.isfinite(v).all()
    assert v.min() >= -0.15 and v.max() <= -0.05            # never outside the real range
    assert abs(np.mean(v < -0.10) - 0.5) < 0.15              # about half in each half of the real range
    few = depth_matched_sample(real, np.array([-0.10, -0.12]), n_per_real=5, n_bins=2, rng=1)
    assert len(few) > 0 and set(few) <= {0, 1}             # drawn with replacement when the pool is small


def test_epoch_curves_relative_to_the_pre_level_and_gaps():
    from radem_fd.evaluation import epoch_curves, epoch_median, window_means
    idx = pd.date_range("2025-01-01", periods=24 * 40, freq="1h", tz="UTC")
    rate = pd.Series(50.0, index=idx)
    t0 = idx[24 * 20]
    rate.loc[t0:t0 + pd.Timedelta("71h")] = 47.5              # -5 % for 3 days after t0
    rate.loc[t0 + pd.Timedelta("100h"):t0 + pd.Timedelta("110h")] = np.nan   # a gap
    c = epoch_curves(rate, [t0, t0 + pd.Timedelta("30min"), idx[10]], before_h=72, after_h=168)
    assert c.shape == (3, 240)
    assert np.allclose(c[0, :72], 0) and np.allclose(c[0, 72:144], -0.05)
    assert np.isnan(c[0, 72 + 100]) and np.allclose(c[1], c[0], equal_nan=True)   # times floored to the hour
    assert np.isnan(c[2]).all()                                            # no pre-level at the series start
    hours = np.arange(-72, 168)
    assert np.allclose(window_means(c[:2], hours, 12, 48), -0.05)
    m = epoch_median(np.vstack([c[:2], c[:2]]), min_events=3)
    assert np.isclose(m[72 + 24], -0.05) and np.isnan(m[72 + 100])


def test_prediction_groups_strongest_type_and_its_time():
    from radem_fd.evaluation import prediction_groups
    nasa = pd.DataFrame({"predicted_impact_time": [T("2025-03-01 00:00", tz="UTC"), T("2025-03-01 10:00", tz="UTC"),
                                                   T("2025-03-10 00:00", tz="UTC")],
                         "impact_type": ["Glancing Blow", "Impact", "Minor Impact"]})
    g = prediction_groups(nasa, span_h=48)
    assert list(g["impact_type"]) == ["Impact", "Minor Impact"]
    assert g["time"].iloc[0] == T("2025-03-01 10:00", tz="UTC") and list(g["n_predictions"]) == [2, 1]
