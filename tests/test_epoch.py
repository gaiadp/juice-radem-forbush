"""Tests of the superposed epoch analysis (src/radem_fd/epoch.py). Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import epoch as ep  # noqa: E402

IDX = pd.date_range("2025-01-01", periods=400 * 24, freq="1h", tz="UTC")


def test_group_epochs_strongest_type_and_its_first_time():
    p = pd.DataFrame({"predicted_impact_time": pd.to_datetime(
        ["2025-03-01 10:00", "2025-03-01 20:00", "2025-03-02 05:00", "2025-03-10 00:00"], utc=True),
        "impact_type": ["Glancing Blow", "Impact", "Impact", "Minor Impact"]})
    g = ep.group_epochs(p, span_h=48)
    assert len(g) == 2
    assert g.loc[0, "impact_type"] == "Impact" and g.loc[0, "epoch"] == pd.Timestamp("2025-03-01 20:00", tz="UTC")
    assert g.loc[0, "n_predictions"] == 3 and g.loc[1, "impact_type"] == "Minor Impact"


def test_epoch_matrix_exact_step_level_mask_and_post_mask():
    r = pd.Series(100.0, index=IDX)
    t = pd.DatetimeIndex([IDX[1000], IDX[2000]])
    for k in t:
        r[k + pd.Timedelta("12h"):k + pd.Timedelta("48h")] = 95.0      # -5 % from +12 h to +48 h
    level_mask = pd.Series(False, index=IDX)
    level_mask[t[0] - pd.Timedelta("24h"):t[0] - pd.Timedelta("1h")] = True
    r[t[0] - pd.Timedelta("24h"):t[0] - pd.Timedelta("1h")] = 300.0   # an SEP before the arrival: left out
    post_mask = pd.Series(False, index=IDX)
    post_mask[t[1] + pd.Timedelta("20h")] = True
    X, lags = ep.epoch_matrix(r, t, 72, 168, level_mask=level_mask, post_mask=post_mask)
    assert X.shape == (2, 240) and lags[0] == -72 and lags[-1] == 167
    w = (lags >= 12) & (lags < 48)
    assert np.allclose(X[0, w], -0.05) and np.allclose(X[0, lags >= 49], 0)
    assert np.isnan(X[1, lags == 20]).all() and np.allclose(np.delete(X[1, w], 8), -0.05)
    assert abs(ep.window_statistic(X, lags, (12, 48)) + 0.05) < 1e-12


def test_rows_without_level_are_nan_and_times_outside_the_grid():
    r = pd.Series(100.0, index=IDX)
    r[IDX[500 - 72]:IDX[499]] = np.nan                                     # no data before the arrival
    X, _ = ep.epoch_matrix(r, pd.DatetimeIndex([IDX[500], IDX[10], IDX[-5]]), 72, 168, min_level_h=36)
    assert np.isnan(X[0]).all() and np.isnan(X[1]).all()                    # no level, too close to the start
    assert np.isfinite(X[2, :72]).all() and np.isnan(X[2, 72 + 5:]).all()  # after the end of the grid: NaN


def _poisson_series(seed, depth_events=(), depth=0.0, lam=3000):
    rng = np.random.default_rng(seed)
    mu = np.full(len(IDX), float(lam))
    for t in depth_events:
        i = IDX.get_loc(t)
        mu[i + 6:i + 72] *= 1 - depth                                        # FD from +6 h to +72 h
    return pd.Series(rng.poisson(mu) / 60.0, index=IDX)


def test_recovers_an_average_decrease_and_its_significance():
    rng = np.random.default_rng(1)
    t = pd.DatetimeIndex(np.sort(rng.choice(IDX[200:-300], 60, replace=False)))
    with_fd = t[::2]                                                         # f = 0.5, depth 2 %
    r = _poisson_series(2, with_fd, 0.02)
    X, lags = ep.epoch_matrix(r, t, 72, 168)
    W_mean = ep.window_statistic(X, lags, (12, 48), "mean")
    assert abs(W_mean - (-0.01)) < 0.002                                      # f * depth = 1 %
    _, W_null = ep.null_distribution(r, t, offsets_h=rng.uniform(7 * 24, 60 * 24, 200) * rng.choice([-1, 1], 200),
                                     start=IDX[0], end=IDX[-1], stats=("mean",))["mean"]
    assert ep.p_lower(W_mean, W_null) < 0.01
    boot = ep.bootstrap_window(X, lags, (12, 48), "mean", 500, rng=3)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    assert lo < -0.01 < hi and hi < 0


def test_no_decrease_gives_no_signal():
    rng = np.random.default_rng(4)
    t = pd.DatetimeIndex(np.sort(rng.choice(IDX[200:-300], 60, replace=False)))
    r = _poisson_series(5)
    X, lags = ep.epoch_matrix(r, t, 72, 168)
    W = ep.window_statistic(X, lags, (12, 48), "median")
    _, W_null = ep.null_distribution(r, t, n_uniform=200, start=IDX[0], end=IDX[-1], rng=6)["median"]
    assert abs(W) < 0.002 and ep.p_lower(W, W_null) > 0.05


def test_median_equals_f_times_depth_for_small_decreases():
    # mixture: a fraction f of the values shifted by d (|d| << sigma) -> median ~ f d (first-order expansion)
    rng = np.random.default_rng(7)
    f, d, n = 0.3, -0.2, 400_000
    x = rng.normal(0, 1, n) + d * (rng.random(n) < f)
    assert abs(np.median(x) - f * d) < 0.01 and abs(np.mean(x) - f * d) < 0.01


def test_with_onset_near():
    t = pd.DatetimeIndex(["2025-03-01", "2025-04-01"], tz="UTC")
    on = pd.DatetimeIndex(["2025-03-02 12:00"], tz="UTC")
    assert ep.with_onset_near(t, on, 48).tolist() == [True, False]
    assert ep.with_onset_near(t, on, 24).tolist() == [False, False]
