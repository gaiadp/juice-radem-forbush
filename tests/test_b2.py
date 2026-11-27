"""Tests of B2 phase 1 (matched filter with a local background, detection.py) on simulated Poisson
counts. Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd.detection import (b2_candidates, fd_shape, fd_template, matched_filter_bank,  # noqa: E402
                                matched_filter_scan, template_bank)
from radem_fd.synthetic import fd_profile  # noqa: E402

RATE = 50.0  # counts per minute, ~ gcr


def simulate(days=60, depth=0.0, onset_h=None, fall_h=12.0, tau_h=72.0, slope_per_day=0.002,
             seed=0, n_valid=None):
    """Hourly Poisson counts with a linear background (relative slope per day) and an optional FD."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-03-01", periods=days * 24, freq="1h", tz="UTC")
    t = np.arange(len(idx), dtype=float)
    n = np.full(len(idx), 60.0) if n_valid is None else n_valid
    rate = RATE * (1 + slope_per_day * (t - t[len(t) // 2]) / 24)
    if depth:  # depth < 0: FD-shaped rise
        rate = rate * (1 - depth * fd_shape(t + 0.5 - onset_h, fall_h, tau_h))
    counts = rng.poisson(rate * n).astype(float)
    return pd.Series(counts, index=idx), pd.Series(n, index=idx)


def test_fd_shape_matches_injector_profile():
    u = np.linspace(-50, 400, 901)
    for fall, tau in [(3, 24), (12, 72), (100, 200)]:
        assert np.allclose(1 - fd_profile(u, 0.0, 0.1, fall, tau / 24), 0.1 * fd_shape(u, fall, tau))
    s = fd_template(12, 72, 168)
    assert len(s) == 168 and s[0] == pytest.approx(0.5 / 12) and s.max() <= 1.0


def test_null_score_is_standard_normal():
    """Pure Poisson + linear background: T ~ N(0, 1) whatever the background (phi = 1)."""
    T = []
    for seed in range(40):  # hours 150 h apart: nearly independent scores
        counts, n = simulate(days=90, seed=seed)
        T.append(matched_filter_scan(counts, n, phi=1.0)["T"].dropna().to_numpy()[::150])
    T = np.concatenate(T)
    assert abs(T.mean()) < 0.15
    assert 0.85 < T.std() < 1.15


def test_injected_fd_is_found_with_depth_and_onset():
    onset = 30 * 24 + 5
    counts, n = simulate(depth=0.04, onset_h=onset, seed=1)
    r = matched_filter_scan(counts, n, fall_h=12, tau_h=72, phi=1.0)
    j = int(np.nanargmax(r["T"].to_numpy()))
    assert abs(j - onset) <= 3
    assert r["T"].iloc[j] > 8
    assert abs(r["depth"].iloc[j] - 0.04) < 3 * r["depth_err"].iloc[j]
    assert r["depth_err"].iloc[j] < 0.006


def test_masked_hours_are_ignored_and_validity_rules():
    counts, n = simulate(days=40, seed=2)
    mask = pd.Series(False, index=counts.index)
    mask.iloc[500:540] = True
    r1 = matched_filter_scan(counts, n, mask=mask)
    spoiled = counts.copy()
    spoiled.iloc[500:540] *= 5  # e.g. an SEP: must have no effect once masked
    r2 = matched_filter_scan(spoiled, n, mask=mask)
    assert np.allclose(r1["T"], r2["T"], equal_nan=True)
    # no data before the window -> no score; template mostly beyond the end -> no score
    assert r1["T"].iloc[:24].isna().all()
    assert r1["T"].iloc[-24:].isna().all()
    assert r1["T"].iloc[100:400].notna().all()


def test_overdispersion_scales_the_score():
    counts, n = simulate(depth=0.03, onset_h=500, seed=3)
    a = matched_filter_scan(counts, n, phi=1.0)["T"]
    b = matched_filter_scan(counts, n, phi=1.25)["T"]
    assert np.allclose(b, a / np.sqrt(1.25), equal_nan=True)


def test_bank_and_candidates():
    onset = 25 * 24
    counts, n = simulate(days=60, depth=0.05, onset_h=onset, fall_h=40, tau_h=150, seed=4)
    bank = template_bank()
    scan = matched_filter_bank(counts, n, bank=bank, phi=1.0)
    single = matched_filter_scan(counts, n, fall_h=bank[0][0], tau_h=bank[0][1], phi=1.0)
    common = single["T"].dropna().index
    assert (scan.loc[common, "T"] >= single.loc[common, "T"] - 1e-9).all()
    cand = b2_candidates(scan, threshold=5.0)
    assert len(cand) == 1
    assert abs((cand.onset.iloc[0] - counts.index[onset]) / pd.Timedelta("1h")) <= 12
    assert cand.fall_h.iloc[0] >= 10
    # an FD-shaped rise is found by the mirror search (T_rise), not by T
    up, n2 = simulate(days=60, depth=-0.05, onset_h=onset, fall_h=12, tau_h=72, seed=5)
    scan_up = matched_filter_bank(up, n2, bank=bank, phi=1.0)
    rise = b2_candidates(scan_up, 5.0, col="T_rise")
    assert len(rise) == 1
    assert abs((rise.onset.iloc[0] - up.index[onset]) / pd.Timedelta("1h")) <= 6
    # side lobes: a strong event tilts the linear background of the windows that contain it, so weaker
    # opposite-sign scores appear a few days before and after it
    assert scan_up["T"].max() < scan_up["T_rise"].max()


def test_candidates_merge_close_peaks():
    idx = pd.date_range("2025-01-01", periods=200, freq="1h", tz="UTC")
    x = np.zeros(200)
    x[[20, 21, 22, 50, 51, 150]] = [6, 7, 6, 9, 6, 8]
    cand = b2_candidates(pd.DataFrame({"T": x}, index=idx), threshold=5.0, merge_gap_h=48)
    assert list(cand.onset) == [idx[50], idx[150]]
    assert list(cand.run_h) == [5, 1]
