"""Tests of the paired comparison of onset errors (scripts/32_onset_paired.py; no real data needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import gold_set as gs  # noqa: E402
from radem_fd.evaluation import error_summary, paired_onset_comparison, synthetic_onset_errors  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_gold_set import _gold  # noqa: E402


def test_error_summary_splits_bias_and_spread():
    s = error_summary([8.0, 12.0, np.nan, 10.0])
    assert s["n"] == 3 and s["mean"] == 10 and s["median"] == 10 and s["sd"] == 2 and s["mae"] == 10
    # mean square error = bias^2 + spread^2 (population variance)
    assert abs(s["rmse"] ** 2 - (10 ** 2 + np.var([8, 12, 10]))) < 1e-9
    assert error_summary([np.nan])["n"] == 0


def test_paired_comparison_uses_only_the_common_events():
    a = [10.0, 10.0, np.nan, 5.0, -4.0]     # detector a: late on the first two events, misses the third
    b = [2.0, -3.0, 4.0, np.nan, 4.0]       # detector b: closer on the first two, misses the fourth, tie on the last
    r = paired_onset_comparison(a, b, n_boot=500, seed=1)
    assert r["n_common"] == 3 and r["b_closer"] == 2 and r["a_closer"] == 0 and r["ties"] == 1
    assert r["mae_a"] == 8 and r["mae_b"] == 3 and r["delta_mean"] == 5   # d = 8, 7, 0
    assert 0 <= r["delta_lo"] <= 5 <= r["delta_hi"] <= 8
    assert r["sign_p"] == 0.5                                             # 2 of 2 non-ties: 2 x (1/2)^2
    none = paired_onset_comparison([np.nan], [1.0])
    assert none["n_common"] == 0 and np.isnan(none["delta_mean"])


def test_synthetic_onset_errors_peak_threshold_and_depth():
    t0 = pd.Timestamp("2025-03-01", tz="UTC")
    times = t0 + pd.to_timedelta(np.arange(200), unit="h")
    onset = t0 + pd.Timedelta(hours=100)
    s1 = np.full(200, 0.1)
    s1[105], s1[108] = 0.9, 0.95             # peak 8 h after the onset
    s2 = np.full(200, 0.1)
    s2[100] = 0.4                             # never above the threshold
    s3 = np.full(200, 0.1)
    s3[30] = 0.99                             # above the threshold, but 70 h before the onset: outside [-48, +72]
    scores = pd.concat([pd.DataFrame({"window_id": w, "time": times, "score": s}) for w, s in ((1, s1), (2, s2), (3, s3))])
    events = pd.DataFrame({"window_id": [1, 2, 3, 3], "kind": ["fd", "fd", "fd", "fd"], "in_visible": True,
                           "onset": [onset] * 4, "depth_gcr": [0.05, 0.05, 0.05, 0.01]})
    e = synthetic_onset_errors(scores, events, thr=0.5, window_h=(-48, 72), min_depth=0.02)
    assert len(e) == 3                                       # the 1 % FD is left out
    assert list(e["detected"]) == [True, False, False]
    assert e["err_h"].iloc[0] == 8 and e["err_h"].iloc[1:].isna().all()


def test_event_lags_are_the_errors_behind_the_mae_of_compare_catalogue():
    key, _, panels, gold = _gold()
    det = pd.Series(pd.to_datetime(["2025-01-11 20:00", "2025-01-21 01:00", "2025-06-01 00:00"], utc=True))
    lag = gs.event_lags(det, gold, key, panels, tol_h=48)
    assert len(lag) == 2 and sorted(lag.round(6).tolist()) == [-2.0, 14.0]   # A (+14 h) and B (-2 h)
    r, _ = gs.compare_catalogue("X", det, gold, key, panels, tol_h=48, n_boot=50)
    assert abs(r["onset_mae_h"] - lag.abs().mean()) < 1e-9
    missed = gs.event_lags(det[:1], gold, key, panels, tol_h=48)
    assert missed.isna().sum() == 1 and missed.index.tolist() == lag.index.tolist()
