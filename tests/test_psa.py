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
