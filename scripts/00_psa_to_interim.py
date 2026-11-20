"""Step 0: ESA PSA raw RADEM files (CDF) -> one minute table (Parquet), plus data checks.

Usage (from the repo root):  python scripts/00_psa_to_interim.py [--no-compare]
Input : data/raw/psa/**/radem_raw_{sc,hk}_YYYYMMDD__*.cdf (any number of PSA_* download folders)
Period: config `period`, from `warmup_start` to `end` (NOTES §1.4)
Output: data/interim/radem_psa_minutes.parquet  minute table (see io.load_radem_psa)
        results/tables/psa_channel_levels.csv   counts per channel, to choose the GCR channels
        results/tables/psa_anomalies.csv        channels with absurd minute counts (stuck counters),
                                                and whether config `psa.channel_masks` covers them
        results/tables/psa_vs_csv_shifts.csv    PSA PROTONS vs ch1..ch8 of RADEM_data.csv
                                                (NOTES §5 sanity checks)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import preprocessing as pp  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.io import load_radem, load_radem_psa, psa_count_columns  # noqa: E402

FULL_DAY_MIN = 1435  # minutes with a record for a day to count as complete


def _ranges(days: list[pd.Timestamp]) -> list[str]:
    """Consecutive days -> 'dd/mm/yyyy -> dd/mm/yyyy' strings."""
    out, cur = [], None
    for d in days:
        if cur and (d - cur[1]).days == 1:
            cur[1] = d
        else:
            if cur:
                out.append(cur)
            cur = [d, d]
    if cur:
        out.append(cur)
    return [f"{a:%d/%m/%Y}" if a == b else f"{a:%d/%m/%Y} -> {b:%d/%m/%Y}" for a, b in out]


def summarise(df: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Print coverage, configuration, phases and housekeeping; return minutes per day."""
    per_day = df.groupby(df.index.floor("D")).size()
    days = pd.date_range(start, end, freq="D", tz="UTC")
    missing = [d for d in days if d not in per_day.index]
    partial = per_day[per_day < FULL_DAY_MIN]
    print(f"  {len(df):,} minutes, {df.index.min()} -> {df.index.max()}")
    print(f"  days with data: {len(per_day)} of {len(days)}; missing: {_ranges(missing) or 'none'}")
    print("  partial days (< %d min): %s" % (FULL_DAY_MIN, ", ".join(
        f"{d:%d/%m/%Y} ({n})" for d, n in partial.items()) or "none"))
    print(f"  CONFIGURATION_ID: {df['config_id'].value_counts(dropna=False).to_dict()}")
    print(f"  INTEGRATION_TIME (s): {df['integration_s'].value_counts(dropna=False).to_dict()}")
    ph = df.groupby("phase", observed=True).apply(lambda x: x.index.floor("D").nunique())
    print(f"  days per mission phase: {ph.to_dict()}")
    if "radem_mode" in df:
        no_hk = df["radem_mode"].isna()
        print(f"  minutes without housekeeping: {int(no_hk.sum())}")
        not_normal = df[df["radem_mode"].notna() & (df["radem_mode"] != 15)]
        by_day = not_normal.groupby(not_normal.index.floor("D")).size()
        print("  minutes not in normal mode (RADEM_MODE != 15): %s" % (", ".join(
            f"{d:%d/%m/%Y} ({n})" for d, n in by_day.items()) or "none"))
        for h in ["pidh", "edh", "ddh"]:
            off = df[df[f"{h}_on"] == 0]
            if len(off):
                days_off = off.groupby(off.index.floor("D")).size()
                print(f"  {h.upper()} OFF: " + ", ".join(f"{d:%d/%m/%Y} ({n} min)" for d, n in days_off.items()))
    return per_day


def channel_levels(df: pd.DataFrame, per_day: pd.Series) -> pd.DataFrame:
    """Median counts per (complete) day and fraction of zero minutes for every count column."""
    cols = psa_count_columns(df.columns)
    full = per_day[per_day >= FULL_DAY_MIN].index
    daily = df[cols].groupby(df.index.floor("D")).sum(min_count=1).loc[full]
    med = daily.median()
    return pd.DataFrame({
        "median_counts_per_day": med.round(0),
        "poisson_noise_per_day_pct": (100 / np.sqrt(med.where(med > 0))).round(2),
        "frac_zero_minutes": (df[cols] == 0).mean().round(3),
    })


def anomaly_report(df: pd.DataFrame, cols: list[str], factor: float, offset: float,
                   masks: list[dict] | None) -> pd.DataFrame:
    """Channels with absurd minute counts (> factor x median + offset), e.g. stuck counters.
    Checked only on the candidate GCR channels: the low-energy SEP channels (ch1-ch7, cu1-cu3, ...)
    rise by x100-1000 during SEPs, which is physics, not an instrument problem.
    Report only: the masking is done in scripts/01_preprocess_psa.py from config `psa.channel_masks`.
    covered_by_masks = fraction of the anomalous minutes inside those masks (should be 1)."""
    masked = pp.channel_mask_minutes(df.index, cols, masks)
    rows = []
    for c in cols:
        bad = df[c] > factor * df[c].median() + offset
        if bad.any():
            t = df.index[bad.to_numpy()]
            rows.append({"channel": c, "anomalous_minutes": int(bad.sum()), "fraction": bad.mean(),
                         "first": t.min(), "last": t.max(), "max_count": df[c].max(),
                         "covered_by_masks": masked.loc[bad, c].mean()})
    return pd.DataFrame(rows, columns=["channel", "anomalous_minutes", "fraction", "first", "last",
                                       "max_count", "covered_by_masks"])


def compare_with_csv(psa: pd.DataFrame, csv: pd.DataFrame, shifts: list[int]) -> pd.DataFrame:
    """Agreement of the PSA PROTONS with ch1..ch8 of the CSV for several time shifts (minutes)
    applied to the PSA index. The right shift gives ~100% identical minutes (Poisson counts of
    neighbouring minutes almost never coincide on all 8 channels)."""
    chans = [f"ch{i}" for i in range(1, 9)]
    p = psa[chans].dropna()
    c = csv[chans]
    rows = []
    for s in shifts:
        ps = p.set_axis(p.index + pd.Timedelta(minutes=s))
        common = ps.index.intersection(c.index)
        eq = ps.loc[common].to_numpy() == c.loc[common].to_numpy()
        rows.append({"shift_min": s, "common_minutes": len(common),
                     "all_8_equal": eq.all(axis=1).mean() if len(common) else np.nan,
                     **{f"{ch}_equal": eq[:, i].mean() if len(common) else np.nan
                        for i, ch in enumerate(chans)}})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-compare", action="store_true", help="skip the comparison with RADEM_data.csv")
    args = ap.parse_args()

    cfg = load_config()
    per = cfg["period"]
    start, end = per["warmup_start"], per["end"]
    tables = path(cfg, "tables_dir")
    tables.mkdir(parents=True, exist_ok=True)

    print(f"Reading the PSA files in {path(cfg, 'psa_dir')} ({start} -> {end}) ...")
    df = load_radem_psa(path(cfg, "psa_dir"), start, end)
    per_day = summarise(df, start, end)

    out = path(cfg, "psa_minutes")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, compression="zstd")
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB, {df.shape[1]} columns)")

    lev = channel_levels(df, per_day)
    lev.to_csv(tables / "psa_channel_levels.csv")
    with pd.option_context("display.max_rows", None):
        print("\nCounts per channel (median over complete days):")
        print(lev.to_string())

    psa = cfg["psa"]
    checked = [c for c in psa["gcr_candidates"] if c in df.columns]
    anom = anomaly_report(df, checked, psa["anomaly_factor"], psa["anomaly_offset"], psa.get("channel_masks"))
    anom.to_csv(tables / "psa_anomalies.csv", index=False)
    print(f"\nAnomalous counters among the {len(checked)} candidate GCR channels "
          f"(minutes > {psa['anomaly_factor']} x median + {psa['anomaly_offset']}):")
    if anom.empty:
        print("  none")
    for r in anom.itertuples():
        flag = "covered by psa.channel_masks" if r.covered_by_masks >= 0.999 else \
            f"NOT covered by psa.channel_masks ({r.covered_by_masks:.0%}): add a mask in the config"
        print(f"  {r.channel:5s} {r.anomalous_minutes:6d} min ({r.fraction:.1%}), {r.first} -> {r.last}, "
              f"max {r.max_count:.3g} -> {flag}")

    if args.no_compare:
        return
    print("\nComparison with RADEM_data.csv (PROTONS = ch1..ch8?) ...")
    csv = load_radem(path(cfg, "radem_csv"))
    lo, hi = df.index.min(), df.index.max()
    csv = csv[(csv.index >= lo) & (csv.index <= hi)]
    tab = compare_with_csv(df, csv, cfg["psa"]["compare_shifts_min"])
    tab.to_csv(tables / "psa_vs_csv_shifts.csv", index=False)
    print(tab[["shift_min", "common_minutes", "all_8_equal"]].to_string(index=False))
    best = tab.loc[tab["all_8_equal"].idxmax()]
    s = int(best["shift_min"])
    p = df[[f"ch{i}" for i in range(1, 9)]].dropna()
    p_idx = p.index + pd.Timedelta(minutes=s)
    only_psa, only_csv = p_idx.difference(csv.index), csv.index.difference(p_idx)
    print(f"  best shift: PSA time {s:+d} min -> {best['all_8_equal']:.2%} of {int(best['common_minutes']):,} "
          f"common minutes identical on all 8 channels")
    print("  per channel: " + ", ".join(f"ch{i} {best[f'ch{i}_equal']:.2%}" for i in range(1, 9)))
    print(f"  minutes only in PSA: {len(only_psa):,}; only in CSV: {len(only_csv):,}")
    for name, idx in [("only in PSA", only_psa), ("only in CSV", only_csv)]:
        if len(idx):
            top = pd.Series(1, index=idx).groupby(idx.floor("D")).size().sort_values(ascending=False)
            print(f"    days with most minutes {name}: " + ", ".join(
                f"{d:%d/%m/%Y} ({n})" for d, n in top.head(8).items()))


if __name__ == "__main__":
    main()
