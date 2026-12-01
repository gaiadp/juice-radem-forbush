"""Tests of the PSA loading helpers and of the PSA preprocessing (no real data needed).
Run: pytest -q"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import preprocessing as pp  # noqa: E402
from radem_fd.io import PSA_HEADS, psa_count_columns, psa_files  # noqa: E402


def test_psa_files_latest_version_phase_and_period(tmp_path):
    names = {
        "PSA_1/juice_radem/data_raw/cruise/sc/202501/radem_raw_sc_20250101__1_0.cdf": None,
        "PSA_2/juice_radem/data_raw/cruise/sc/202501/radem_raw_sc_20250101__1_1.cdf": None,
        "PSA_1/juice_radem/data_raw/planetary_flybys/venus_flyby/sc/202508/radem_raw_sc_20250831__1_0.cdf": None,
        "PSA_1/juice_radem/data_raw/cruise/sc/202412/radem_raw_sc_20241130__1_0.cdf": None,
    }
    if os.name != "nt":  # on Windows ":" opens an NTFS alternate data stream of the .cdf itself
        names["PSA_1/juice_radem/data_raw/cruise/sc/202501/radem_raw_sc_20250102__1_0.cdf:Zone.Identifier"] = None
    for n in names:
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    f = psa_files(tmp_path, "sc", start="2024-12-01", end="2025-12-31")
    assert list(f["day"]) == [pd.Timestamp("2025-01-01"), pd.Timestamp("2025-08-31")]
    assert f.loc[0, "version"] == (1, 1) and "PSA_2" in str(f.loc[0, "path"])
    assert list(f["phase"]) == ["cruise", "venus_flyby"]


def test_psa_count_columns_and_groups():
    cols = ["ch1", "ch8", "e2", "hi2", "dd10", "cu4", "config_id", "radem_mode", "pidh_on", "phase"]
    counts = psa_count_columns(cols)
    assert counts == ["ch1", "ch8", "e2", "hi2", "dd10", "cu4"]
    assert pp.channel_groups(counts) == {"ch": ["ch1", "ch8"], "e": ["e2"], "hi": ["hi2"],
                                         "dd": ["dd10"], "cu": ["cu4"]}


def test_quality_mask_and_resample_by_group():
    idx = pd.date_range("2025-01-01", periods=120, freq="1min", tz="UTC")
    df = pd.DataFrame({"ch8": 6.0, "e2": 10.0, "radem_mode": 15.0, "integration_s": 60.0,
                       "pidh_on": 1.0, "edh_on": 1.0, "ddh_on": 1.0}, index=idx)
    df.iloc[30:60, df.columns.get_loc("edh_on")] = 0.0   # electron head OFF for 30 min in hour 1
    df.iloc[100, df.columns.get_loc("radem_mode")] = 5.0  # 1 min of safe mode in hour 2
    groups = pp.channel_groups(["ch8", "e2"])
    bad = pp.psa_bad_minutes(df, groups, PSA_HEADS)
    assert bad["ch"].sum() == 1 and bad["e"].sum() == 31
    counts = df[["ch8", "e2"]].copy()
    for g, gc in groups.items():
        counts.loc[bad[g], gc] = np.nan
    h = pp.resample_counts_by_group(counts, groups, "1h", 0.8)
    # hour 1: electrons only 30/60 valid minutes -> NaN, protons untouched
    assert np.isnan(h["e2_counts"].iloc[0]) and h["ch8_counts"].iloc[0] == 360
    # hour 2: 59 valid minutes for both groups; rate = counts per valid minute
    assert h["n_valid_ch"].iloc[1] == 59 and h["ch8_rate"].iloc[1] == 6.0


def test_causal_baseline_fixed_min_periods_does_not_depend_on_length():
    """The baseline is causal: cutting the END of the loaded series must not change it."""
    idx = pd.date_range("2025-01-01", periods=24 * 200, freq="1h", tz="UTC")
    rate = pd.Series(np.random.default_rng(0).poisson(380, len(idx)).astype(float), index=idx)
    short = rate.iloc[: 24 * 30]
    fixed_full = pp.causal_baseline(rate, 14, min_periods=168)
    fixed_short = pp.causal_baseline(short, 14, min_periods=168)
    pd.testing.assert_series_equal(fixed_full[short.index], fixed_short)
    # the old rule (min_periods from the series length) gives a different result
    old_full, old_short = pp.causal_baseline(rate, 14), pp.causal_baseline(short, 14)
    assert old_full[short.index].isna().sum() != old_short.isna().sum()


def _minutes(n_hours=2, **cols):
    idx = pd.date_range("2025-01-01", periods=60 * n_hours, freq="1min", tz="UTC")
    return pd.DataFrame({c: float(v) for c, v in cols.items()}, index=idx)


def test_channel_mask_keeps_the_other_channels_of_the_group():
    df = _minutes(e2=10, e8=10)
    df.iloc[90:, df.columns.get_loc("e8")] = 1e7          # e8 stuck from minute 90 (hour 2)
    masks = [{"channels": ["e8"], "start": "2025-01-01 01:30", "end": None}]
    masked = pp.channel_mask_minutes(df.index, ["e2", "e8"], masks)
    assert masked["e8"].sum() == 30 and not masked["e2"].any()
    h = pp.resample_counts_by_group(df, {"e": ["e2", "e8"]}, "1h", 0.8)
    h = pp.mask_channels(h, masked.resample("1h").max())
    assert h["e8_counts"].iloc[0] == 600 and np.isnan(h["e8_counts"].iloc[1])
    assert h["e2_counts"].iloc[1] == 600 and h["n_valid_e"].iloc[1] == 60


def test_combined_channel_needs_all_channels_present_and_unmasked():
    df = _minutes(n_hours=1, ch8=6, e2=8, e3=9)
    df.iloc[5, df.columns.get_loc("e3")] = np.nan
    masked = pd.DataFrame(False, index=df.index, columns=["e2"])
    masked.iloc[10, 0] = True
    g = pp.combined_channel(df, ["ch8", "e2", "e3"], masked=masked)
    assert g.iloc[0] == 23 and np.isnan(g.iloc[5]) and np.isnan(g.iloc[10]) and g.notna().sum() == 58


def test_aggregate_is_exact_and_reproduces_the_hourly_values():
    idx = pd.date_range("2025-01-01", periods=48, freq="1h", tz="UTC")
    rng = np.random.default_rng(1)
    n = np.full(48, 60)
    n[30] = 50                                           # an hour with 50 valid minutes
    counts = rng.poisson(6.0 * n).astype(float)
    counts[40:] = np.nan                                 # last 8 hours missing
    h = pd.DataFrame({"ch8_counts": counts, "n_valid_ch": n, "ch8_baseline": 6.0,
                      "sep_flag": False, "in_scope": True}, index=idx)
    h["ch8_rate"] = h["ch8_counts"] / h["n_valid_ch"]
    a1 = pp.aggregate(h, "1h", ["ch8"])
    np.testing.assert_allclose(a1["ch8_xrel"], h["ch8_rate"] / 6.0 - 1)
    a6 = pp.aggregate(h, "6h", ["ch8"])
    assert a6["ch8_counts"].iloc[0] == counts[:6].sum()
    assert a6["ch8_n_valid"].iloc[5] == 350                 # hours 30-35: 5*60 + 50
    np.testing.assert_allclose(a6["ch8_expected"].iloc[5], 6.0 * 350)
    np.testing.assert_allclose(a6["ch8_z"].iloc[0], (counts[:6].sum() - 2160) / np.sqrt(2160))
    assert np.isnan(a6["ch8_xrel"].iloc[7])                  # hours 42-47: no data
    assert np.isnan(a6["ch8_xrel"].iloc[6])                  # hours 36-41: 4 of 6 hours -> 67% < 80%


def test_sep_contamination_flag_uses_quiet_sigma_and_padding():
    idx = pd.date_range("2025-01-01", periods=200, freq="1h", tz="UTC")
    z = pd.Series(np.random.default_rng(2).normal(0, 2.0, 200), index=idx)   # noise with sigma 2
    z.iloc[100] = 30.0                                                        # SEP contamination
    z.iloc[150] = -30.0                                                       # an FD hour: never flagged
    quiet = pd.Series(True, index=idx)
    f, s = pp.sep_contamination_flag(z, quiet, n_sigma=3.0, pad_h=3)
    assert 1.5 < s < 2.5
    assert f.iloc[97:104].all() and not f.iloc[96] and not f.iloc[104]       # +-3 h around the spike
    assert not f.iloc[150]


def test_sep_contamination_flag_needs_sep_context_when_given():
    idx = pd.date_range("2025-01-01", periods=200, freq="1h", tz="UTC")
    z = pd.Series(np.random.default_rng(3).normal(0, 2.0, 200), index=idx)
    z.iloc[50] = 30.0                     # GCR channel high, no SEP nearby (baseline lag): not flagged
    z.iloc[100] = 30.0                    # 4 h before the SEP context starts: flagged
    context = pd.Series(False, index=idx)
    context.iloc[104:120] = True
    quiet = pd.Series(True, index=idx)
    f, _ = pp.sep_contamination_flag(z, quiet, n_sigma=3.0, pad_h=3, context=context, context_pad_h=6)
    assert not f.iloc[45:56].any()
    assert f.iloc[97:104].all()


def test_sep_tail_flag_on_centred_mean():
    idx = pd.date_range("2025-01-01", periods=48, freq="1h", tz="UTC")
    x = pd.Series(0.0, index=idx)
    x.iloc[20:26] = 1.0                       # 6 h at +100% -> 6 h mean +100% around hour 22-23
    x.iloc[40] = 2.0                          # 1 isolated hour at +200% -> 6 h mean +33%: no tail
    t = pp.sep_tail_flag(x, window_h=6, threshold=0.5)
    assert t.iloc[22] and t.iloc[23] and not t.iloc[10] and not t.iloc[40]


def _script00():
    import importlib.util
    p = Path(__file__).resolve().parents[1] / "scripts" / "00_psa_to_interim.py"
    spec = importlib.util.spec_from_file_location("psa_to_interim", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_psa_files_on_the_structure_of_a_psa_bundle(tmp_path):
    names = [
        "PSA_21-11-2026_161658/juice_radem/data_raw/cruise/sc/202411/radem_raw_sc_20241115__1_0.cdf",
        "PSA_21-11-2026_161658/juice_radem/data_raw/cruise/hk/202411/radem_raw_hk_20241115__1_0.cdf",
        "PSA_21-11-2026_161658/juice_radem/browse_raw/cruise/sc/202411/radem_raw_sc_20241115__1_0.png",
        "PSA_21-11-2026_161658/juice_radem/browse_raw/cruise/sc/202411/radem_raw_sc_20241115__1_0.lblx",
        "PSA_21-11-2026_161803/juice_radem/data_raw/planetary_flybys/earth_flyby_2/sc/202610/"
        "radem_raw_sc_20261003__1_1.cdf",
        "PSA_21-11-2026_161737/juice_radem/data_raw/payload_checkout/sc/202503/"
        "radem_raw_sc_20250331__1_3.cdf",
    ]
    for n in names:
        p = tmp_path / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()
    sc = psa_files(tmp_path, "sc")
    assert list(sc["day"]) == [pd.Timestamp(d) for d in ["2024-11-15", "2025-03-31", "2026-10-03"]]
    assert list(sc["phase"]) == ["cruise", "payload_checkout", "earth_flyby_2"]
    assert sc.loc[1, "version"] == (1, 3)
    assert len(psa_files(tmp_path, "hk")) == 1


def _ids(spec):
    """[(start, minutes, id), ...] -> minute table with config_id and phase."""
    parts = [pd.DataFrame({"config_id": float(i), "phase": "cruise"},
                          index=pd.date_range(t, periods=n, freq="1min", tz="UTC")) for t, n, i in spec]
    return pd.concat(parts)


def test_configuration_runs_and_last_day_with_only_one_id():
    m = _script00()
    ids = _ids([("2026-10-08 00:00", 3 * 1440, 2), ("2026-10-11 10:00", 600, 2),   # gap does not split
                ("2026-10-11 20:00", 240, 4), ("2026-10-12 00:00", 1440, 4)])
    ids.iloc[5, 0] = np.nan                                                           # fill value
    runs = m.configuration_runs(ids)
    assert runs["config_id"].tolist() == [2, 4]
    assert runs.loc[0, "n_minutes"] == 3 * 1440 + 600 - 1 and runs.loc[0, "n_days"] == 4
    assert runs.loc[1, "first_minute"] == pd.Timestamp("2026-10-11 20:00", tz="UTC")
    assert m.last_day_only(ids, 2) == pd.Timestamp("2026-10-10")       # 11/10 is mixed
    assert m.last_day_only(ids, 4) == pd.Timestamp("2026-10-12")       # until the end of the data
    clean = _ids([("2026-10-08 00:00", 2 * 1440, 2), ("2026-10-10 00:00", 1440, 4)])
    assert m.last_day_only(clean, 2) == pd.Timestamp("2026-10-09")
    assert m.last_day_only(clean, 3) is None


def test_anomalies_use_monthly_medians_and_catch_months_stuck_throughout():
    m = _script00()
    idx = pd.date_range("2025-01-01", "2025-06-30 23:59", freq="1min", tz="UTC")
    df = pd.DataFrame({"e8": np.random.default_rng(4).poisson(10, len(idx)).astype(float),
                       "ch8": 6.0}, index=idx)
    df.loc[df.index >= "2025-05-10", "e8"] = 1e7                     # stuck from 10/05: May and all June
    df.loc[df.index.month == 2, "ch8"] = 18.0                        # x3 level change: not anomalous
    masks = [{"channels": ["e8"], "start": "2025-05-10 00:00", "end": None}]
    a = m.anomaly_report(df, ["e8", "ch8"], 20, 50, masks)
    assert a["channel"].unique().tolist() == ["e8"]
    assert a["month"].tolist() == ["2025-05", "2025-06"]
    assert a["anomalous_minutes"].sum() == int((df["e8"] == 1e7).sum())
    assert (a["covered_by_masks"] == 1).all()
    assert a.loc[a["month"] == "2025-06", "reference_median"].iloc[0] < 20   # q25 instead of 1e7
    a2 = m.anomaly_report(df, ["e8"], 20, 50, None)
    assert (a2["covered_by_masks"] == 0).all()


def _flag_table(days=40, gap=None, sep_at_h=None, decay_h=12.0, gcr_tail=0.03, seed=0):
    """Hourly table for derive_hourly: Poisson gcr (~50 counts/min), ch8, hi2, ch1; optional data gap
    (slice of hours) and an SEP at sep_at_h: ch1 x100 decaying with e-folding decay_h, a +30 % gcr spike
    for 6 h, then a gcr excess gcr_tail decaying in 24 h (below the hourly threshold of sep_gcr)."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=days * 24, freq="1h", tz="UTC")
    t = np.arange(len(idx), dtype=float)
    ch1 = np.full(len(idx), 0.5)
    gcr = np.full(len(idx), 50.0)
    hi2 = np.full(len(idx), 1.0)
    if sep_at_h is not None:
        u = t - sep_at_h
        after = u >= 0
        ch1 = ch1 * (1 + np.where(after, 99 * np.exp(-u / decay_h), 0))
        hi2 = hi2 * (1 + np.where(after, 9 * np.exp(-u / decay_h), 0))
        gcr = gcr * (1 + np.where((u >= 0) & (u < 6), 0.3, 0) + np.where(u >= 6, gcr_tail * np.exp(-(u - 6) / 24), 0))
    h = pd.DataFrame(index=idx)
    for c, r, g in (("ch1", ch1, "ch"), ("ch8", np.full(len(idx), 6.0), "ch"), ("hi2", hi2, "hi"), ("gcr", gcr, "gcr")):
        h[f"{c}_counts"] = rng.poisson(r * 60).astype(float)
        h[f"n_valid_{g}"] = 60.0
    if gap is not None:
        h.iloc[gap, :] = np.nan
    for c, g in (("ch1", "ch"), ("ch8", "ch"), ("hi2", "hi"), ("gcr", "gcr")):
        h[f"{c}_rate"] = h[f"{c}_counts"] / h[f"n_valid_{g}"]
    return h


FLAG_CFG = {"preprocessing": {"baseline_days": 14, "baseline_min_frac": 0.5, "sep_sigma": 5.0, "resample": "1h"},
            "psa": {"sep_channels": ["ch1"], "sep": {"gcr_channel": "gcr", "gcr_sigma": 3.0, "gcr_pad_h": 3,
                                                     "gcr_context_pad_h": 6, "tail_channel": "hi2",
                                                     "tail_window_h": 6, "tail_xrel": 0.5}}}
GROUPS = {"ch8": "ch", "hi2": "hi", "gcr": "gcr"}


def _derive(h, **opts):
    import copy
    cfg = copy.deepcopy(FLAG_CFG)
    cfg["psa"]["sep"].update(opts)
    return pp.derive_hourly(h, cfg, ["ch8", "hi2", "gcr"], GROUPS)[0]


def test_sep_flags_use_a_fallback_reference_after_a_long_gap():
    # 20-day gap, SEP 2 days after it: no causal baseline there (needs 7 days of data)
    h = _flag_table(days=45, gap=slice(5 * 24, 25 * 24), sep_at_h=27 * 24)
    spike = slice(27 * 24, 27 * 24 + 6)
    d0 = _derive(h)
    assert d0["gcr_baseline"].iloc[spike].isna().all()
    assert d0["sep_flag"].iloc[spike].any()                      # the SEP is seen in ch1 ...
    assert not d0["sep_gcr"].iloc[spike].any()                   # ... but not flagged in gcr
    d1 = _derive(h, fallback_reference=True)
    assert d1["sep_gcr"].iloc[spike].all() and d1["sep_tail"].iloc[spike].any()
    # x_rel / z unchanged, and nothing changes where the causal baseline exists
    assert d1["gcr_xrel"].equals(d0["gcr_xrel"])
    has_base = d0["gcr_baseline"].notna() & d0["hi2_baseline"].notna()
    for c in ("sep_gcr", "sep_tail"):
        assert (d1[c][has_base] == d0[c][has_base]).all()


def test_sep_gcr_extended_while_the_sep_channel_decays():
    sep_at = 25 * 24
    h = _flag_table(days=40, sep_at_h=sep_at, decay_h=12.0)
    d0 = _derive(h)
    d2 = _derive(h, decay_x=2.0, decay_channel="ch1", decay_window_h=6)
    end0 = d0.index[d0["sep_gcr"]].max()
    end2 = d2.index[d2["sep_gcr"]].max()
    # ch1 = 0.5 (1 + 99 exp(-u / 12 h)) stays above x2 until u = 12 ln(99) = 55 h
    hours = (end2 - d0.index[sep_at]) / pd.Timedelta("1h")
    assert end2 > end0 + pd.Timedelta("24h")
    assert 45 <= hours <= 62
    assert (d2["sep_gcr"] >= d0["sep_gcr"]).all()                # only extended, never removed
    assert not d2["sep_gcr"].iloc[: sep_at - 12].any()           # nothing before the SEP


def test_extend_while_continues_runs_only_forward():
    idx = pd.date_range("2025-01-01", periods=10, freq="1h", tz="UTC")
    f = pd.Series([0, 1, 0, 0, 0, 0, 1, 0, 0, 0], index=idx).astype(bool)
    hot = pd.Series([1, 1, 1, 1, 0, 1, 1, 1, 1, 0], index=idx).astype(bool)
    assert list(pp.extend_while(f, hot).astype(int)) == [0, 1, 1, 1, 0, 0, 1, 1, 1, 0]
