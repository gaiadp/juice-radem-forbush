"""Tests of the NASA loader and of the many-to-one comparison (no real data needed). Run: pytest -q"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd.evaluation import (candidates_near, confirmed_fraction, group_lags,  # noqa: E402
                                 group_predictions, group_table, median_ci, nasa_comparison,
                                 paired_counts, shift_circular, sign_test_p,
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


def test_loader_shifts_the_2024_list_only_without_time_zone(tmp_path):
    # the same file name in two versions: NASA ISO times in UTC ("Z"), or spreadsheet times 1 h late (no zone)
    base = {"activity_id": ["2024-11-25T03:12:00-CME-001"], "link": ["x"], "impact_type": ["Impact"]}
    (tmp_path / "utc").mkdir()
    (tmp_path / "local").mkdir()
    pd.DataFrame({**base, "predicted_impact_time": ["2024-11-27T11:34Z"]}).to_csv(
        tmp_path / "utc" / "Juice_impacts_20240101_20241231.csv", index=False)
    pd.DataFrame({**base, "predicted_impact_time": ["27/11/2024 12:34"]}).to_csv(
        tmp_path / "local" / "Juice_impacts_20240101_20241231.csv", index=False, sep=";")
    for d in ("utc", "local"):
        n = load_nasa_predictions(tmp_path / d)
        assert n.predicted_impact_time.tolist() == [T("2024-11-27 11:34", tz="UTC")], d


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


def test_group_lags_one_lag_per_group_strongest_type_and_nearest_miss():
    T = lambda x: pd.Timestamp(x, tz="UTC")  # noqa: E731
    times = [T("2025-01-01 00:00"), T("2025-01-01 00:00"), T("2025-01-02 00:00"), T("2025-02-01 00:00")]
    types = ["Glancing Blow", "Glancing Blow", "Impact", "Impact"]
    groups = [0, 0, 0, 1]
    onsets = [T("2025-01-02 05:00"), T("2025-02-05 00:00")]
    g = group_lags(times, types, groups, onsets, tol_h=24)
    assert list(g["group"]) == [0, 1]
    assert list(g["impact_type"]) == ["Impact", "Impact"]
    # group 0: matched, duplicates count once, lag to the closest prediction (the Impact one, +5 h)
    assert bool(g.loc[0, "matched"]) and g.loc[0, "lag_h"] == 5 and g.loc[0, "ref_type"] == "Impact"
    # group 1: no onset within 24 h -> nearest onset at any distance (+96 h)
    assert not bool(g.loc[1, "matched"]) and g.loc[1, "lag_h"] == 96


def test_median_ci_is_robust_and_sign_test_exact():
    med, lo, hi = median_ci([1, 2, 3, 4, 100], seed=0)
    assert med == 3 and lo <= med <= hi
    assert np.isnan(median_ci([])[0])
    assert sign_test_p([1] * 10) == 2 / 2**10            # all positive: two-sided 2 * 0.5^10
    assert sign_test_p([1, 2, 3, -1]) == 0.625            # 3 of 4 positive
    assert np.isnan(sign_test_p([0, 0]))


def test_paired_counts_and_mcnemar():
    r = paired_counts([1, 1, 0, 0, 1], [1, 0, 1, 0, 0])
    assert (r["both"], r["only_a"], r["only_b"], r["neither"]) == (1, 2, 1, 1)
    assert r["p_mcnemar"] == sign_test_p([1, 1, -1])       # only the events found by one detector count
    assert paired_counts([1] * 10, [0] * 10)["p_mcnemar"] == 2 / 2**10
    assert np.isnan(paired_counts([1, 0], [1, 0])["p_mcnemar"])   # no discordant event: no test
