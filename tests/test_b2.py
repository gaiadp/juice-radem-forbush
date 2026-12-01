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


def _phase2(counts, n, onset_guess, mask=None):
    from radem_fd.detection import poisson_fd_fit
    return poisson_fd_fit(counts, n, onset_guess, mask=mask, search_before_h=48, search_after_h=24,
                          start={"depth": 0.05, "fall_h": 30.0, "tau_h": 96.0})


def test_poisson_fit_recovers_a_slow_onset():
    """Phase 1 is late for slow main phases; the Poisson fit of phase 2 finds the true onset."""
    onset = 30 * 24
    counts, n = simulate(days=60, depth=0.06, onset_h=onset, fall_h=60, tau_h=96, seed=11)
    truth = counts.index[onset]
    r = _phase2(counts, n, truth + pd.Timedelta("30h"))  # phase-1-like late guess
    assert r["ok"]
    assert abs((r["onset"] - truth) / pd.Timedelta("1h")) <= 15  # slow ramp: the onset is less sharp
    # (coverage of the intervals is measured on injections, not asserted on one realisation)
    assert abs(r["depth"] - 0.06) < 0.01 and r["lr"] > 100 and 0.8 < r["phi"] < 1.3
    assert 30 < r["fall_h"] < 100


def test_poisson_fit_masked_onset_widens_the_interval():
    onset = 30 * 24
    counts, n = simulate(days=60, depth=0.05, onset_h=onset, fall_h=6, tau_h=72, seed=12)
    truth = counts.index[onset]
    free = _phase2(counts, n, truth)
    mask = pd.Series(False, index=counts.index)
    mask.iloc[onset - 18:onset + 6] = True  # e.g. SEP hours around the onset
    masked = _phase2(counts, n, truth, mask=mask)
    w = lambda r: (r["onset_hi68"] - r["onset_lo68"]) / pd.Timedelta("1h")  # noqa: E731
    assert w(masked) > w(free)
    assert masked["masked_frac_ci68"] > 0
    assert masked["onset_lo95"] <= truth <= masked["onset_hi95"]


def test_poisson_fit_needs_data():
    counts, n = simulate(days=30, seed=13)
    counts.iloc[:] = np.nan
    assert not _phase2(counts, n, counts.index[15 * 24])["ok"]


def test_fd_model_rate_redraws_the_fit():
    """The model rebuilt from the stored fit (bg_rate, bg_slope_d, shape) follows the true rate."""
    from radem_fd.detection import fd_model_rate
    onset = 30 * 24
    counts, n = simulate(days=60, depth=0.06, onset_h=onset, fall_h=20, tau_h=96, seed=14)
    r = _phase2(counts, n, counts.index[onset] + pd.Timedelta("6h"))
    assert r["ok"] and r["fit_start"] < r["onset"] < r["fit_end"]
    idx = pd.date_range(r["fit_start"], r["fit_end"], freq="1h", inclusive="left")
    m = fd_model_rate(idx, r["onset"], r["depth"], r["fall_h"], r["tau_d"], r["bg_rate"], r["bg_slope_d"])
    assert list(m.columns) == ["model", "background"] and m.index.equals(idx)
    assert (m["model"] <= m["background"] + 1e-12).all()
    assert m["model"].min() / m["background"].loc[m["model"].idxmin()] == pytest.approx(1 - r["depth"], abs=0.01)
    # same expected counts as inside the fit (parameters relative to onset_guess)
    from radem_fd.detection import _poisson_terms
    guess = counts.index[onset] + pd.Timedelta("6h")
    t_h = np.asarray((idx - guess) / pd.Timedelta("1h"), dtype=float)
    t0b = (r["onset"] - guess) / pd.Timedelta("1h")
    b0 = np.log(r["bg_rate"]) - r["bg_slope_d"] * t0b / 24
    p = [b0, r["bg_slope_d"], r["depth"], np.log(r["fall_h"]), np.log(24 * r["tau_d"])]
    nn = n.reindex(idx).to_numpy()
    mu = _poisson_terms(p, t0b, t_h, t_h / 24, counts.reindex(idx).to_numpy(), nn, np.ones(len(idx)))[2]
    assert np.allclose(m["model"].to_numpy() * nn, mu, rtol=1e-10)
    # and close to the true rate (noise: within 2 %)
    t = np.arange(len(counts), dtype=float)
    true = RATE * (1 + 0.002 * (t - t[len(t) // 2]) / 24) * (1 - 0.06 * fd_shape(t + 0.5 - onset, 20, 96))
    true = pd.Series(true, index=counts.index).reindex(idx)
    assert (m["model"] / true - 1).abs().max() < 0.02


def test_quadratic_background_follows_curvature():
    """A slow parabolic variation biases T with the linear background, not with the quadratic one,
    which is still N(0, 1) under the null."""
    rng = np.random.default_rng(21)
    idx = pd.date_range("2025-03-01", periods=120 * 24, freq="1h", tz="UTC")
    t = np.arange(len(idx), dtype=float)
    rate = RATE * (1 + 0.04 * np.sin(2 * np.pi * t / (20 * 24)))   # 4 % wave, 20-day period
    n = pd.Series(60.0, index=idx)
    counts = pd.Series(rng.poisson(rate * 60).astype(float), index=idx)
    lin = matched_filter_scan(counts, n, phi=1.0, fall_h=30, tau_h=144)["T"].dropna().to_numpy()[::100]
    quad = matched_filter_scan(counts, n, phi=1.0, fall_h=30, tau_h=144, quadratic=True)["T"].dropna().to_numpy()[::100]
    assert np.std(lin) > 2.0
    assert 0.7 < np.std(quad) < 1.5 and abs(np.mean(quad)) < 0.5
    # without curvature the quadratic version still finds an FD, with a lower score than the linear one
    c2, n2 = simulate(depth=0.04, onset_h=30 * 24 + 5, seed=22)
    a = matched_filter_scan(c2, n2, phi=1.0)["T"]
    b = matched_filter_scan(c2, n2, phi=1.0, quadratic=True)["T"]
    assert abs(int(np.nanargmax(b.to_numpy())) - (30 * 24 + 5)) <= 8   # the parabola absorbs part of the ramp
    assert 0.5 * np.nanmax(a) < np.nanmax(b) < np.nanmax(a)


def _two_heads(depth8=0.0, depth_e=0.0, onset_h=30 * 24, days=60, seed=30):
    """ch8 (~6.4 counts/min) and electron part (~45 counts/min) with independent Poisson noise and an
    optional drop of FD shape in each."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-03-01", periods=days * 24, freq="1h", tz="UTC")
    t = np.arange(len(idx), dtype=float)
    s = fd_shape(t + 0.5 - onset_h, 12.0, 72.0)
    n = pd.Series(60.0, index=idx)
    c8 = pd.Series(rng.poisson(6.4 * 60 * (1 - depth8 * s)).astype(float), index=idx)
    ce = pd.Series(rng.poisson(45.0 * 60 * (1 - depth_e * s)).astype(float), index=idx)
    return c8, ce, n


def test_parts_coherence_of_a_real_fd_and_of_a_one_head_drop():
    from radem_fd.detection import coherence_z, matched_filter_parts
    onset = 30 * 24
    for d8, de, coherent in ((0.08, 0.074, True), (0.0, 0.08, False)):
        c8, ce, n = _two_heads(d8, de, onset)
        scan = matched_filter_bank(c8 + ce, n, phi=1.0)
        parts = matched_filter_parts({"ch8": (c8, n), "electrons": (ce, n)}, scan)
        j = int(np.nanargmax(scan["T"].to_numpy()))
        assert abs(j - onset) <= 6
        z = coherence_z(parts["depth_ch8"].iloc[j], parts["depth_err_ch8"].iloc[j],
                        parts["depth_electrons"].iloc[j], parts["depth_err_electrons"].iloc[j])
        assert (abs(z) < 3) if coherent else (z > 3)        # electron-only drop: z >> 0
    # no event: z ~ N(0, 1) (hours 150 h apart)
    c8, ce, n = _two_heads(days=120, seed=31)
    scan = matched_filter_bank(c8 + ce, n, phi=1.0)
    parts = matched_filter_parts({"ch8": (c8, n), "electrons": (ce, n)}, scan)
    z = coherence_z(parts["depth_ch8"], parts["depth_err_ch8"], parts["depth_electrons"],
                    parts["depth_err_electrons"])
    z = z[np.isfinite(z)][::150]
    assert 0.7 < np.std(z) < 1.3 and abs(np.mean(z)) < 0.4
