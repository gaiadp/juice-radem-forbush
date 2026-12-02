"""Tests of the M1 window features (src/radem_fd/features.py) on simulated hourly series.
Run: pytest -q tests/test_features.py"""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import features as ft  # noqa: E402
from radem_fd.config import load_config  # noqa: E402
from radem_fd.synthetic import fd_profile  # noqa: E402

H = pd.Timedelta("1h")
REFS = {"ch1_ref": 31 / 60, "hi2_ref": 44 / 60}
LAM = {"ch8": 384.0, "elec": 2684.0, "ch1": 31.0, "hi2": 44.0}
ONSET_H = 240  # onset 10 days into the series


B2_CFG = dict(b2_columns={"b2_depth": "b2_depth", "b2_amp_ch8": "b2_amp_ch8", "b2_amp_elec": "b2_amp_elec"},
              b2_score_col="b2_score")


def _cfg(**over):
    """Default config without B2 features (the B2 tests ask for them with **B2_CFG)."""
    cfg = copy.deepcopy(load_config())
    cfg["features"].update(b2_columns={}, b2_score_col=None)
    cfg["features"].update(over)
    return cfg


def _series(n_h=24 * 25, depth=0.06, fall_h=12.0, tau_d=5.0, noise=False, seed=0, elec_only=False):
    """Hourly series at the Config 2 levels, with an FD (expected counts x profile) at ONSET_H."""
    t_h = np.arange(n_h, dtype=float)
    f = fd_profile(t_h, ONSET_H, depth, fall_h, tau_d)
    lam8 = LAM["ch8"] * (np.ones(n_h) if elec_only else f)
    lame = LAM["elec"] * f
    rng = np.random.default_rng(seed)
    c8 = rng.poisson(lam8).astype(float) if noise else lam8
    ce = rng.poisson(lame).astype(float) if noise else lame
    idx = pd.date_range("2025-03-01", periods=n_h, freq="1h", tz="UTC")
    h = pd.DataFrame({"ch8_counts": c8, "elec_counts": ce, "gcr_counts": c8 + ce,
                      "n_valid_ch": 60.0, "n_valid_gcr": 60.0,
                      "ch1_rate": LAM["ch1"] / 60, "hi2_rate": LAM["hi2"] / 60, "gcr_xrel": 0.0,
                      "sep_flag": False, "sep_gcr": False, "sep_tail": False}, index=idx)
    return h, f


def _at(h, hour, cfg=None):
    return ft.series_features(h, REFS, cfg or _cfg(), times=[h.index[hour]]).iloc[0]


def test_drop_matches_the_injected_profile():
    h, f = _series()
    r = _at(h, ONSET_H)
    lam = LAM["ch8"] + LAM["elec"]
    for k in (6, 24, 96):
        assert r[f"gcr_drop{k}"] == pytest.approx(f[ONSET_H:ONSET_H + k].mean() - 1, abs=1e-6)
    assert r["gcr_drop24_sig"] < -8             # 6 % FD on ~3,000 counts/h: far beyond the Poisson sigma
    cs = lam * f[ONSET_H:ONSET_H + 24].sum()     # post-window counts; level = lam / 60 per minute over 72 h
    sig = np.sqrt(cs / (60 * 24) ** 2 + np.pi / 2 * lam / 60 / (60 * 72)) / (lam / 60)
    assert r["gcr_drop24_sig"] == pytest.approx(r["gcr_drop24"] / sig, rel=1e-4)
    assert r["gcr_late_minus_early"] < 0         # the decrease continues after the first day


def test_quiet_anchor_has_no_drop():
    h, _ = _series()
    r = _at(h, ONSET_H - 7 * 24)                 # whole window before the onset
    assert abs(r["gcr_drop24"]) < 1e-9 and abs(r["gcr_drop144"]) < 1e-9
    assert np.isnan(r["gcr_fall_h"])             # no decrease -> no shape features


def test_shape_fast_fall_slow_recovery():
    h, _ = _series(depth=0.08, fall_h=6, tau_d=4)
    r = _at(h, ONSET_H)
    assert r["gcr_min_rel"] == pytest.approx(-0.08, abs=0.01)
    assert 0 <= r["gcr_t_min_h"] <= 18
    assert r["gcr_rec_not_reached"] == 0
    assert r["gcr_rec_half_h"] == pytest.approx(4 * 24 * np.log(2), abs=10)   # exponential recovery
    assert r["gcr_fall_rec_ratio"] < 0.2
    assert r["gcr_rec_slope"] > 0


def test_recovery_not_reached_with_a_long_tau():
    h, _ = _series(depth=0.08, fall_h=6, tau_d=12)
    r = _at(h, ONSET_H)
    assert r["gcr_rec_not_reached"] == 1 and np.isnan(r["gcr_rec_half_h"]) and np.isnan(r["gcr_fall_rec_ratio"])


def test_gaps_are_left_out_not_counted_as_zero():
    h, f = _series()
    gap = h.index[ONSET_H + 2:ONSET_H + 10]
    h.loc[gap, ["ch8_counts", "elec_counts", "gcr_counts", "n_valid_ch", "n_valid_gcr"]] = np.nan
    r = _at(h, ONSET_H)
    keep = np.r_[0:2, 10:24]
    assert r["gcr_drop24"] == pytest.approx(f[ONSET_H + keep].mean() - 1, abs=1e-6)
    assert r["valid_frac_post"] == pytest.approx(1 - 8 / 144)
    h.loc[h.index[ONSET_H:ONSET_H + 24], ["gcr_counts", "n_valid_gcr"]] = np.nan
    assert np.isnan(_at(h, ONSET_H)["gcr_drop12"])


def test_sep_gcr_hours_do_not_move_the_level():
    h, _ = _series()
    ref = _at(h, ONSET_H)
    hot = h.index[ONSET_H - 20:ONSET_H - 10]
    h.loc[hot, "gcr_counts"] *= 3                # SEP contamination of the GCR channel ...
    h.loc[hot, "sep_gcr"] = True                 # ... flagged -> masked
    r = _at(h, ONSET_H)
    assert r["gcr_drop24"] == pytest.approx(ref["gcr_drop24"], abs=1e-9)
    assert r["sep_gcr_frac_pre"] == pytest.approx(10 / 72)


def test_sep_context():
    h, _ = _series()
    h.loc[h.index[ONSET_H - 30:ONSET_H - 20], "ch1_rate"] *= 100
    h.loc[h.index[ONSET_H - 30:ONSET_H - 5], "sep_flag"] = True
    r = _at(h, ONSET_H)
    assert r["sep_ch1_max"] == pytest.approx(2.0, abs=1e-6)
    assert r["sep_hi2_max"] == pytest.approx(0.0, abs=1e-6)
    assert r["sep_hours_since"] == 30


def test_coherence_sees_a_drop_in_one_head_only():
    h, _ = _series(elec_only=True)
    r = _at(h, ONSET_H)
    assert abs(r["ch8_drop24"]) < 1e-9 and r["elec_drop24"] < -0.02
    assert r["coh_sig24"] < -2.5 and r["coh_sig48"] < r["coh_sig24"]   # ch8 sigma ~1 % per day


def test_drop_sigma_is_about_one_on_pure_noise():
    h, _ = _series(depth=0.0, n_h=24 * 200, noise=True, seed=3)
    f = ft.series_features(h, REFS, _cfg(), times=h.index[100:-200:5])
    z = f["gcr_drop24_sig"].dropna()
    assert 0.8 < z.std() < 1.3 and abs(z.mean()) < 0.3


def test_families_cover_every_feature():
    cfg = _cfg(b2_columns={"b2_score": "b2_score"}, b2_score_col="b2_score")
    h, _ = _series()
    h["b2_score"] = 0.0
    names = ft.series_features(h, REFS, cfg, times=h.index[[ONSET_H]]).columns[1:]
    assert list(names) == ft.feature_names(cfg["features"], h.columns)
    fam = ft.families(names)
    assert sorted(sum(fam.values(), [])) == sorted(names)
    assert fam["b2"] == ["b2_score", "b2_score_max"]


# ----------------------------------------------------------------------------------------------------
# Synthetic windows laid end to end
# ----------------------------------------------------------------------------------------------------
def _windows(n=3, span_d=14, seed=0):
    """Saved-dataset-like tables: n windows of span_d visible days, labels positive ±6 h around the onset."""
    rows, hours, events = [], [], []
    for wid in range(n):
        h, _ = _series(n_h=24 * span_d, noise=True, seed=seed + wid)
        h.index = h.index + pd.Timedelta(days=40 * wid)
        onset = h.index[0] + (96 + 10 * wid) * H
        lab = np.where(np.abs((h.index - onset) / H) <= 6, 1, np.where(np.abs((h.index - onset) / H) <= 24, -1, 0))
        hh = h.reset_index(names="time")
        hh.insert(0, "window_id", wid)
        hh["label"] = lab.astype(np.int8)
        hours.append(hh)
        rows.append({"window_id": wid, "fold": wid % 2, "type": "fd", "vis_start": h.index[0],
                     "vis_end": h.index[-1] + H})
        events.append({"window_id": wid, "kind": "fd", "onset": onset, "depth_gcr": 0.06})
    return pd.concat(hours, ignore_index=True), pd.DataFrame(rows), pd.DataFrame(events)


def test_dataset_anchors_zone_stride_and_labels():
    hours, windows, events = _windows()
    cfg = _cfg()
    fc = cfg["features"]
    a = ft.dataset_features(hours, windows, events, REFS, cfg)
    rel = (a["time"] - a["window_id"].map(windows.set_index("window_id")["vis_start"])) / H
    assert rel.min() >= fc["pre_h"] and rel.max() <= 14 * 24 - fc["post_h"]
    assert set(a["label"]) == {0, 1}                                        # ignore anchors dropped
    assert ((rel[a["label"] == 0] - fc["pre_h"]) % fc["neg_stride_h"] == 0).all()
    assert (a["label"] == 1).sum() == 3 * 13                                 # all positives kept
    pos = a[a["label"] == 1]
    assert (pos["ev_dt_h"].abs() <= 6).all() and (pos["ev_row"] == pos["window_id"]).all()


def test_windows_do_not_see_each_other():
    hours, windows, events = _windows()
    cfg = _cfg()
    alone = ft.dataset_features(hours[hours["window_id"] == 1], windows, events, REFS, cfg)
    both = ft.dataset_features(hours, windows, events, REFS, cfg)
    both = both[both["window_id"] == 1].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, both)


def test_dataset_features_equal_series_features():
    hours, windows, events = _windows(n=1)
    cfg = _cfg()
    a = ft.dataset_features(hours, windows, events, REFS, cfg)
    s = ft.series_features(hours.drop(columns=["window_id", "label"]), REFS, cfg, times=a["time"])
    cols = ft.feature_names(cfg["features"])
    pd.testing.assert_frame_equal(a[cols].reset_index(drop=True), s[cols].reset_index(drop=True))


def test_features_do_not_depend_on_the_events():
    hours, windows, events = _windows()
    cfg = _cfg()
    moved = events.assign(onset=events["onset"] + 50 * H)
    a = ft.dataset_features(hours, windows, events, REFS, cfg)
    b = ft.dataset_features(hours, windows, moved, REFS, cfg)
    cols = ft.feature_names(cfg["features"])
    pd.testing.assert_frame_equal(a[cols], b[cols])


def test_all_hours_contains_the_training_anchors_with_the_same_features():
    hours, windows, events = _windows()
    cfg = _cfg()
    tr = ft.dataset_features(hours, windows, events, REFS, cfg)
    al = ft.dataset_features(hours, windows, events, REFS, cfg, all_hours=True)
    assert len(al) == 3 * (14 * 24 - cfg["features"]["pre_h"] - cfg["features"]["post_h"] + 1)
    assert set(al["label"]) == {-1, 0, 1} and tr["train"].all()
    pd.testing.assert_frame_equal(al[al["train"]].reset_index(drop=True), tr)


# ----------------------------------------------------------------------------------------------------
# B2 features
# ----------------------------------------------------------------------------------------------------
def test_b2_hourly_peaks_at_the_onset_with_the_injected_depth():
    h, _ = _series(depth=0.08, fall_h=12.0, tau_d=3.0, noise=True, seed=1)
    b = ft.b2_hourly(h)
    assert list(b.columns) == list(ft.B2_HOURLY)
    pk = b["b2_score"].idxmax()
    assert abs((pk - h.index[ONSET_H]) / H) <= 24
    assert b.loc[pk, "b2_score"] > 6
    assert 0.04 < b.loc[pk, "b2_depth"] < 0.12
    assert b.loc[pk, "b2_amp_ch8"] > 0 and b.loc[pk, "b2_amp_elec"] > 0   # both heads see it


def test_b2_features_read_the_peak_within_the_window():
    h, _ = _series(depth=0.08, noise=True, seed=1)
    a = _at(h, ONSET_H - 6, _cfg(**B2_CFG))
    b = ft.b2_hourly(h)
    win = b["b2_score"].iloc[ONSET_H - 6 - 12:ONSET_H - 6 + 13]
    assert a["b2_score_max"] == pytest.approx(win.max(), rel=1e-4)
    assert a["b2_depth"] == pytest.approx(b["b2_depth"].loc[win.idxmax()], rel=1e-4)
    assert a["b2_amp_ch8"] == pytest.approx(b["b2_amp_ch8"].loc[win.idxmax()], rel=1e-4)


def test_b2_quiet_anchor_has_a_low_score():
    h, _ = _series(depth=0.0, noise=True, seed=2)
    a = _at(h, 24 * 5, _cfg(**B2_CFG))
    assert a["b2_score_max"] < 6


def test_b2_in_windows_laid_end_to_end_matches_the_series():
    hours, windows, events = _windows(n=2)
    cfg = _cfg(**B2_CFG)
    a = ft.dataset_features(hours, windows, events, REFS, cfg)
    cols = ft.feature_names(cfg["features"], a.columns)
    assert {"b2_score_max", "b2_depth", "b2_amp_ch8", "b2_amp_elec"} <= set(cols)
    for wid in (0, 1):
        sub = hours[hours["window_id"] == wid].drop(columns=["window_id", "label"])
        am = a[a["window_id"] == wid]
        s = ft.series_features(sub, REFS, cfg, times=am["time"])
        np.testing.assert_allclose(am[cols].to_numpy(), s[cols].to_numpy(), rtol=1e-4, atol=1e-5, equal_nan=True)
