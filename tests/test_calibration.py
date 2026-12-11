"""Tests of the threshold calibration (calibration.py) on simulated hourly tables. Run: pytest -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import calibration as cal  # noqa: E402
from radem_fd.detection import fd_shape  # noqa: E402

CFG = {"preprocessing": {"baseline_days": 14, "baseline_min_frac": 0.5}}


def table(days=120, fd_depth=0.0, fd_onset_h=None, seed=0):
    """Hourly table with gcr (Poisson, ~50 counts/min, slow sinusoid of 2% over 40 days) and flags."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=days * 24, freq="1h", tz="UTC")
    t = np.arange(len(idx), dtype=float)
    rate = 50.0 * (1 + 0.02 * np.sin(2 * np.pi * t / (40 * 24)))
    if fd_depth:
        rate = rate * (1 - fd_depth * fd_shape(t + 0.5 - fd_onset_h, 12.0, 72.0))
    n = np.full(len(idx), 60.0)
    h = pd.DataFrame({"gcr_counts": rng.poisson(rate * n).astype(float), "n_valid_gcr": n}, index=idx)
    h["gcr_rate"] = h["gcr_counts"] / h["n_valid_gcr"]
    for c in ("sep_flag", "sep_gcr", "sep_tail"):
        h[c] = False
    h["in_scope"] = True
    return h


def test_mirror_turns_a_decrease_into_an_increase():
    onset = 60 * 24
    h = table(fd_depth=0.08, fd_onset_h=onset)
    m = cal.mirror_counts(h["gcr_counts"], h["n_valid_gcr"])
    before = slice(onset - 72, onset)
    after = slice(onset + 12, onset + 36)  # bottom of the FD
    r, rm = h["gcr_counts"].to_numpy(), m.to_numpy()
    assert r[after].mean() / r[before].mean() < 0.95
    assert rm[after].mean() / rm[before].mean() > 1.05
    # same level and same noise away from the event
    quiet = slice(10 * 24, 40 * 24)
    assert abs(rm[quiet].mean() / r[quiet].mean() - 1) < 0.01
    assert abs(np.std(np.diff(rm[quiet])) / np.std(np.diff(r[quiet])) - 1) < 0.1


def test_mirror_keeps_gaps_and_ignores_masked_hours_in_the_reference():
    h = table(days=60)
    h.iloc[100:130, 0] = np.nan
    mask = pd.Series(False, index=h.index)
    mask.iloc[500:520] = True
    spoiled = h["gcr_counts"].copy()
    spoiled.iloc[500:520] *= 20  # SEP-like spike, excluded from the reference
    a = cal.mirror_counts(h["gcr_counts"], h["n_valid_gcr"], mask)
    b = cal.mirror_counts(spoiled, h["n_valid_gcr"], mask)
    assert a.iloc[100:130].isna().all()
    keep = ~mask.to_numpy()
    assert np.allclose(a[keep], b[keep], equal_nan=True)
    assert (b.dropna() >= 0).all()


def test_far_table_and_threshold_choice():
    h = table(days=150, fd_depth=0.10, fd_onset_h=75 * 24, seed=3)
    det = cal.Detector("B1 gcr", "B1", "gcr", (-0.01, -0.02, -0.04, -0.06))
    far = cal.far_table(h, [det], CFG, mask=pd.Series(False, index=h.index))
    assert list(far["threshold"]) == [-0.01, -0.02, -0.04, -0.06]
    # the 10% FD is found at every threshold, its mirror image (a rise) never at -6%
    assert (far["n_real"] >= 1).all()
    assert far["n_mirror"].iloc[-1] == 0
    assert cal.threshold_at_far([-0.01, -0.02, -0.04, -0.06], [3.0, 0.8, 0.2, 0.0], 0.5) == -0.04
    assert cal.threshold_at_far([-0.01, -0.02, -0.04], [0.1, 0.8, 0.2], 0.5) == -0.04  # first violation stops
    assert np.isnan(cal.threshold_at_far([1, 2], [2.0, 1.0], 0.5))


def test_hit_and_corrected_recall():
    t = pd.Timestamp("2025-03-01 12:00", tz="UTC")
    on = pd.Series(pd.to_datetime(["2025-02-25 00:00", "2025-03-03 06:00"], utc=True))
    ok, err = cal.hit(on, t)
    assert ok and err == 42.0
    assert not cal.hit(on, t, after_h=24)[0]
    assert abs(cal.corrected_recall(0.6, 0.2) - 0.5) < 1e-12


def test_detector_options_mask_bank_shape():
    h = table(days=80, fd_depth=0.08, fd_onset_h=40 * 24, seed=5)
    h.iloc[100:110, h.columns.get_loc("sep_flag")] = True
    h.iloc[300:305, h.columns.get_loc("sep_gcr")] = True
    assert cal.normal_mask(cal.DETECTORS[0], h) is None                       # B0: no mask
    both = cal.Detector("x", "B2", "gcr", (5.0,), mask=("sep_gcr", "sep_flag"))
    assert int(cal.normal_mask(both, h).sum()) == 15
    small = cal.Detector("B2 small bank", "B2", "gcr", (5.0,), bank_fall_h=(3.0, 10.0))
    s = cal.detector_score(small, h, None, CFG)
    assert set(s["fall_h"].dropna().unique()) <= {3.0, 10.0}
    plain = cal.Detector("B2", "B2", "gcr", (5.0,))
    shape = cal.Detector("B2 shape", "B2", "gcr", (5.0,), shape_filter=True)
    sc = cal.detector_score(plain, h, None, CFG)
    on_plain = cal.detector_onsets(plain, sc, 5.0, CFG)
    on_shape = cal.detector_onsets(shape, sc, 5.0, CFG)
    assert set(on_shape) <= set(on_plain)
    assert cal.hit(on_shape, h.index[40 * 24])[0]                             # the 12 h / 3 d FD stays


def test_coherence_veto_drops_a_one_head_drop_only():
    rng = np.random.default_rng(8)
    idx = pd.date_range("2025-01-01", periods=80 * 24, freq="1h", tz="UTC")
    t = np.arange(len(idx), dtype=float)
    real, art = 25 * 24, 55 * 24  # FD in both heads; drop of the electron head only
    s_real, s_art = fd_shape(t + 0.5 - real, 12.0, 72.0), fd_shape(t + 0.5 - art, 12.0, 72.0)
    c8 = rng.poisson(6.4 * 60 * (1 - 0.08 * s_real)).astype(float)
    ce = rng.poisson(45.0 * 60 * (1 - 0.074 * s_real - 0.08 * s_art)).astype(float)
    h = pd.DataFrame({"ch8_counts": c8, "gcr_counts": c8 + ce, "n_valid_ch": 60.0, "n_valid_gcr": 60.0},
                     index=idx)
    plain = cal.Detector("B2", "B2", "gcr", (8.0,))
    veto = cal.Detector("B2 coherence", "B2", "gcr", (8.0,), coherence_max=3.0)
    on_plain = cal.detector_onsets(plain, cal.detector_score(plain, h, None, CFG), 8.0, CFG)
    on_veto = cal.detector_onsets(veto, cal.detector_score(veto, h, None, CFG), 8.0, CFG)
    assert cal.hit(on_plain, idx[real])[0] and cal.hit(on_plain, idx[art])[0]
    assert cal.hit(on_veto, idx[real])[0] and not cal.hit(on_veto, idx[art])[0]


def test_null_far_table_never_uses_the_own_catalogue():
    """A real FD found by B2: a false alarm for the raw estimate; for `others` only if the event is in a B2
    catalogue (the own one is never used), not if it is in a B1 catalogue or among the reference FDs."""
    onset = 60 * 24
    h = table(fd_depth=0.08, fd_onset_h=onset)
    t = h.index[onset]
    det = cal.Detector("B2 gcr", "B2", "gcr", (8.0,), mask=("sep_gcr",))

    def run(source):
        real = pd.DataFrame({"onset": [t], "end": [t], "source": [source]})
        return cal.null_far_table(h, [det], CFG, real).iloc[0]

    own, other, ref = run("candidates_B2_gcr"), run("candidates_B1_gcr"), run("reference_X")
    assert own["n_raw"] >= 1 and own["n_others"] == own["n_raw"] and own["n_reference"] == own["n_raw"]
    assert other["n_others"] == other["n_raw"] - 1 and other["n_reference"] == other["n_raw"]
    assert ref["n_others"] == ref["n_reference"] == ref["n_raw"] - 1
    # exposure: the 3 days around the event are left out (±3 d = 6 days of the 120)
    assert np.isclose(other["months_raw"] - other["months_others"], 6 / 30.44, rtol=0.02)


def test_whitened_b2_detector_finds_the_fd_with_a_calibrated_score():
    onset = 60 * 24
    h = table(fd_depth=0.08, fd_onset_h=onset)
    cfg = {**CFG, "detection": {"b2_noise": {"amp": 4e-4, "ell_h": 54.0, "n_modes": 20}}}
    det = cal.Detector("B2 gcr whitened", "B2", "gcr", (4.0,), mask=("sep_gcr",), whiten=True)
    scan = cal.detector_score(det, h, cal.normal_mask(det, h), cfg)
    on = cal.detector_onsets(det, scan, 4.0, cfg)
    assert len(on) >= 1 and (abs((on - h.index[onset]) / pd.Timedelta("1h")) <= 24).any()
    quiet = scan["T"].iloc[5 * 24:40 * 24]                     # far from the FD: no large scores
    assert quiet.abs().max() < 4.0


def test_window_onsets_on_a_dataset_window():
    # a 14-day window as in the synthetic dataset: B1 from the window's x_rel, B2 from its counts, B0 needs the
    # real days before the window (scripts/33_heldout_rules.py)
    h = table(days=40, fd_depth=0.08, fd_onset_h=30 * 24, seed=3)
    h["gcr_xrel"] = h["gcr_rate"] / h["gcr_rate"].iloc[:28 * 24].median() - 1
    h["ch8_counts"], h["n_valid_ch"] = h["gcr_counts"], h["n_valid_gcr"]
    cfg = {**CFG, "b0": {"min_coverage": 0.8, "baseline_days": 13, "min_baseline_days": 7, "min_days": 2,
                         "window_days": 14, "merge_gap_d": 2}}
    wh, hist = h.iloc[26 * 24:], h.iloc[:26 * 24]                    # window: 14 days, FD 4 days after its start
    det = {d.kind: d for d in cal.DETECTORS if d.name in ("B0 ch8", "B1 gcr", "B2 gcr")}
    t = h.index[30 * 24]
    b1 = cal.window_onsets(det["B1"], wh, -0.035, cfg)
    assert cal.hit(b1, t)[0]
    x = wh["gcr_xrel"].rolling(24, center=True, min_periods=18).mean()   # same as scripts/02 on the window
    assert b1.tolist() == cal.detector_onsets(det["B1"], x, -0.035, cfg).tolist()
    masked = wh.copy()
    masked.loc[t:t + pd.Timedelta(days=6), "sep_gcr"] = True
    assert not cal.hit(cal.window_onsets(det["B1"], masked, -0.035, cfg), t)[0]   # hours of the mask removed
    assert cal.hit(cal.window_onsets(det["B2"], wh, 9.5, cfg), t)[0]
    assert cal.hit(cal.window_onsets(det["B0"], wh, -0.02, cfg, history=hist), t)[0]
    assert not cal.hit(cal.window_onsets(det["B0"], wh, -0.02, cfg), t)[0]     # no history: no baseline yet
