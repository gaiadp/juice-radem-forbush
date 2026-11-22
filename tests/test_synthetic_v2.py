"""Tests of the v2 injector (synthetic.py), on simulated hourly data. Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import synthetic as syn  # noqa: E402

BASE = {"depth": 0.10, "fall_h": 10.0, "tau_d": 3.0, "two_step": False, "step_frac": 0.5, "step_delay_h": 8.0,
        "plateau_h": 0.0, "pre_depth": 0.0, "pre_h": 6.0,
        "ratio": {"ch8": 1.0, "electrons": 1.0, "hi2": 0.6, "ch1": 0.5, "ch2": 0.3}}


def _window(days=35, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=days * 24, freq="1h", tz="UTC")
    w = pd.DataFrame(index=idx)
    for c, lam in [("ch1", 31), ("ch2", 8), ("ch8", 384), ("hi2", 44)]:
        w[f"{c}_counts"] = rng.poisson(lam, len(idx)).astype(float)
    w["gcr_counts"] = w["ch8_counts"] + rng.poisson(2684, len(idx))
    for c in ("n_valid_ch", "n_valid_hi", "n_valid_gcr"):
        w[c] = 60.0
    for c, nv in [("ch1", "n_valid_ch"), ("ch2", "n_valid_ch"), ("ch8", "n_valid_ch"), ("hi2", "n_valid_hi"),
                  ("gcr", "n_valid_gcr")]:
        w[f"{c}_rate"] = w[f"{c}_counts"] / w[nv]
    w["ch8_baseline"], w["hi2_baseline"], w["gcr_baseline"] = 384 / 60, 44 / 60, 3068 / 60
    w["in_scope"] = True
    return w


def test_profile_depth_steps_plateau_recovery():
    t = np.arange(-24, 24 * 20, dtype=float)
    d, bottom = syn.fd_depth_v2(t, BASE)
    assert np.all(d[t < 0] == 0) and abs(d.max() - 0.10) < 1e-12 and bottom == 10.0
    p = dict(BASE, two_step=True, step_frac=0.3, step_delay_h=20.0, plateau_h=24.0)
    d2, b2 = syn.fd_depth_v2(t, p)
    assert b2 == 25.0  # second ramp: starts at 20 h, lasts fall_h / 2
    assert abs(d2[t == 12][0] - 0.03) < 1e-12  # first step done, second not started
    assert np.all(np.abs(d2[(t >= 25) & (t <= 49)] - 0.10) < 1e-12)  # plateau
    assert d2[-1] < 0.01  # recovered


def test_pre_decrease_before_onset():
    t = np.arange(-24, 48, dtype=float)
    d, _ = syn.fd_depth_v2(t, dict(BASE, pre_depth=0.01, pre_h=6.0))
    assert d[t == -7][0] == 0 and 0 < d[t == -1][0] <= 0.01


def test_thinning_keeps_poisson_statistics():
    w = _window(days=60, seed=1)
    onset = w.index[24 * 20]
    fd = dict(BASE, depth=0.2, fall_h=1.0, plateau_h=24 * 30.0)  # flat -20 % for a month
    out = syn.inject_v2(w, onset, fd, None, np.random.default_rng(2))
    after = slice(onset + pd.Timedelta("2h"), onset + pd.Timedelta("29D"))
    g = out.loc[after, "gcr_counts"]
    assert abs(g.mean() / 3068 - 0.8) < 0.005
    assert 0.85 < g.var() / g.mean() < 1.15  # still Poisson after thinning
    assert (out.loc[:onset - pd.Timedelta("1h"), "gcr_counts"] == w.loc[:onset - pd.Timedelta("1h"), "gcr_counts"]).all()
    assert abs(out.loc[after, "hi2_counts"].mean() / 44 - (1 - 0.6 * 0.2)) < 0.02


def test_sep_adds_counts_and_rederive_flags_it():
    w = _window(days=35, seed=3)
    onset = w.index[24 * 25]
    sep = {"lead_h": 24.0, "rise_h": 6.0, "amp": {"ch1": 50.0, "ch2": 50.0, "hi2": 5.0, "ch8": 0.5, "gcr": 0.4},
           "efold_h": {"ch1": 12.0, "ch2": 12.0, "hi2": 8.0, "ch8": 4.0, "gcr": 4.0}}
    out = syn.inject_v2(w, onset, None, sep, np.random.default_rng(4))
    peak = onset - pd.Timedelta("18h")
    assert out.loc[peak, "ch1_counts"] > 20 * 31
    assert out.loc[peak, "gcr_counts"] > 1.25 * 3068
    from radem_fd.config import load_config
    wr = syn.rederive(out, load_config(), sigma_gcr=1.7)
    assert wr.loc[peak, "sep_flag"] and wr.loc[peak, "sep_gcr"]
    assert not wr.loc[: onset - pd.Timedelta("3D"), "sep_flag"].iloc[24 * 14:].any()


def test_sep_pool_leaves_out_gold_episodes():
    ep = pd.DataFrame({"start": pd.to_datetime(["2025-01-04", "2025-03-20", "2025-06-02"], utc=True)})
    out = syn.sep_pool(ep, [pd.Timestamp("2025-01-05", tz="UTC")])
    assert list(out["start"].dt.month) == [3, 6]
