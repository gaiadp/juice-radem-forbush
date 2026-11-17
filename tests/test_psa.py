"""Tests of the PSA loading helpers and of the PSA preprocessing (no real data needed).
Run: pytest -q"""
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
        "PSA_1/juice_radem/data_raw/cruise/sc/202501/radem_raw_sc_20250102__1_0.cdf:Zone.Identifier": None,
    }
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
