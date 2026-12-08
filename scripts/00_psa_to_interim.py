"""Step 0: ESA PSA raw RADEM files (CDF) -> one minute table (Parquet), plus data checks.

Usage (from the repo root):
    python scripts/00_psa_to_interim.py [--no-compare] [--config-ids-only]
                                        [--from YYYY-MM-DD] [--to YYYY-MM-DD] [--out PATH]
Input : data/raw/psa/**/radem_raw_{sc,hk}_YYYYMMDD__*.cdf (any number of PSA_* download folders)
Period: config `period`, from `warmup_start` to `end` (NOTES §1.4); --from / --to override them
Output: data/interim/radem_psa_minutes.parquet  minute table (see io.load_radem_psa); --out changes it
        results/tables/psa_configuration_ids.csv  CONFIGURATION_ID over ALL the downloaded sc files:
                                                one row per run of the same id (first / last minute)
        results/tables/psa_channel_levels.csv   counts per channel, to choose the GCR channels
        results/tables/psa_anomalies.csv        channels with absurd minute counts (stuck counters),
                                                one row per channel and month, and whether config
                                                `psa.channel_masks` covers them
        results/tables/psa_vs_csv_shifts.csv    PSA PROTONS vs ch1..ch8 of RADEM_data.csv
                                                (NOTES §5 sanity checks)
--config-ids-only: only the CONFIGURATION_ID scan (fast), to fix `period.end` = last day of the
configuration of the period.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import preprocessing as pp  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.io import _psa_minutes, load_radem, load_radem_psa, psa_count_columns, psa_files  # noqa: E402
from radem_fd.psa_download import day_ranges  # noqa: E402

FULL_DAY_MIN = 1435  # minutes with a record for a day to count as complete


def scan_configuration_ids(psa_dir: Path) -> pd.DataFrame:
    """CONFIGURATION_ID of every minute of all the downloaded sc files (NaN = fill value), with the
    mission phase of the file. Reads only TIME_UTC and CONFIGURATION_ID."""
    import cdflib

    frames = []
    for r in psa_files(psa_dir, "sc").itertuples():
        c = cdflib.CDF(str(r.path))
        conf = np.asarray(c.varget("CONFIGURATION_ID"), dtype="float64")
        conf[conf == -128] = np.nan
        frames.append(pd.DataFrame({"config_id": conf, "phase": r.phase}, index=_psa_minutes(c)))
    if not frames:
        raise FileNotFoundError(f"no radem_raw_sc_*.cdf files under {psa_dir}")
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated(keep="first")]


def configuration_runs(ids: pd.DataFrame) -> pd.DataFrame:
    """Consecutive minutes with the same CONFIGURATION_ID (fill values skipped) -> one row per run.
    Data gaps do not split a run."""
    s = ids.dropna(subset=["config_id"])
    key = s["config_id"].astype(int)
    run = key.ne(key.shift()).cumsum().to_numpy()
    t = s.index.to_series()
    out = pd.DataFrame({
        "config_id": key.groupby(run).first(),
        "first_minute": t.groupby(run).first(),
        "last_minute": t.groupby(run).last(),
        "n_minutes": key.groupby(run).size(),
        "n_days": t.dt.floor("D").groupby(run).nunique(),
        "phases": s["phase"].astype(str).groupby(run).agg(lambda p: ", ".join(dict.fromkeys(p))),
    })
    return out.reset_index(drop=True)


def last_day_only(ids: pd.DataFrame, config_id: int) -> pd.Timestamp | None:
    """Last day (UTC, naive) with only `config_id`, from its first minute up to the first minute with
    another id (the day of that minute is excluded). None if there is no such day."""
    s = ids["config_id"].dropna().astype(int)
    first = s.index[s == config_id]
    if first.empty:
        return None
    after = s[s.index >= first[0]]
    other = after.index[after != config_id]
    day = after.index[-1].floor("D") if other.empty else other[0].floor("D") - pd.Timedelta("1D")
    return day.tz_localize(None) if day >= first[0].floor("D") else None


def report_configuration(ids: pd.DataFrame, runs: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp):
    """Print the runs, the configuration of the period [lo, hi) and the last day with only that id."""
    with pd.option_context("display.width", 200):
        print(runs.to_string(index=False))
    print(f"  minutes with fill value: {int(ids['config_id'].isna().sum())}")
    inp = ids.loc[(ids.index >= lo) & (ids.index < hi), "config_id"].dropna().astype(int)
    if inp.empty:
        print("  no minute of the period has a CONFIGURATION_ID")
        return
    ref = int(inp.mode().iloc[0])
    if inp.nunique() > 1:
        r = runs[(runs["last_minute"] >= lo) & (runs["first_minute"] < hi)]
        print(f"  WARNING: CONFIGURATION_ID changes inside the period {lo:%d/%m/%Y} -> "
              f"{hi - pd.Timedelta('1min'):%d/%m/%Y}: " + "; ".join(
                  f"id {x.config_id} {x.first_minute:%d/%m/%Y %H:%M} -> {x.last_minute:%d/%m/%Y %H:%M}"
                  for x in r.itertuples()))
    else:
        print(f"  CONFIGURATION_ID = {ref} over the whole period")
    d = last_day_only(ids, ref)
    s = ids["config_id"].dropna().astype(int)
    print(f"  last minute with id {ref}: {s.index[s == ref][-1]}; last day with only id {ref} "
          f"(first run): {'none' if d is None else f'{d:%Y-%m-%d}'} -> period.end")



def summarise(df: pd.DataFrame, start: str, end: str) -> pd.Series:
    """Print coverage, configuration, phases and housekeeping; return minutes per day."""
    per_day = df.groupby(df.index.floor("D")).size()
    days = pd.date_range(start, end, freq="D", tz="UTC")
    missing = [d for d in days if d not in per_day.index]
    partial = per_day[per_day < FULL_DAY_MIN]
    print(f"  {len(df):,} minutes, {df.index.min()} -> {df.index.max()}")
    print(f"  days with data: {len(per_day)} of {len(days)}; missing: {day_ranges(missing) or 'none'}")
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


def monthly_reference(x: pd.Series, factor: float, offset: float) -> pd.Series:
    """Median of every calendar month of x (index 'YYYY-MM'). A month whose median is itself above
    factor x q25 + offset (counter stuck for most of the month) gets q25 instead, q25 = 25th
    percentile of the monthly medians."""
    month = x.index.strftime("%Y-%m")
    med = x.groupby(month).median()
    q25 = med.quantile(0.25)
    return med.where(med <= factor * q25 + offset, q25)


def anomaly_report(df: pd.DataFrame, cols: list[str], factor: float, offset: float,
                   masks: list[dict] | None) -> pd.DataFrame:
    """Channels with absurd minute counts (> factor x monthly median + offset, `monthly_reference`),
    e.g. stuck counters; one row per channel and month with anomalous minutes.
    Checked only on the candidate GCR channels: the low-energy SEP channels (ch1-ch7, cu1-cu3, ...)
    rise by x100-1000 during SEPs, which is physics, not an instrument problem.
    Report only: the masking is done in scripts/01_preprocess_psa.py from config `psa.channel_masks`.
    covered_by_masks = fraction of the anomalous minutes inside those masks (should be 1)."""
    masked = pp.channel_mask_minutes(df.index, cols, masks)
    month = pd.Series(df.index.strftime("%Y-%m"), index=df.index)
    n_month = month.value_counts()
    rows = []
    for c in cols:
        ref = monthly_reference(df[c], factor, offset)
        bad = df[c] > factor * month.map(ref) + offset
        for m, b in bad[bad].groupby(month[bad]):
            t = b.index
            rows.append({"channel": c, "month": m, "reference_median": ref[m],
                         "anomalous_minutes": len(t), "fraction": len(t) / n_month[m],
                         "first": t.min(), "last": t.max(), "max_count": df.loc[t, c].max(),
                         "covered_by_masks": masked.loc[t, c].mean()})
    return pd.DataFrame(rows, columns=["channel", "month", "reference_median", "anomalous_minutes",
                                       "fraction", "first", "last", "max_count", "covered_by_masks"])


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


def parse_args():
    """Command-line options: CSV comparison, configuration ids only, period, output file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-compare", action="store_true", help="skip the comparison with RADEM_data.csv")
    ap.add_argument("--config-ids-only", action="store_true",
                    help="only scan CONFIGURATION_ID over all the downloaded files, then stop")
    ap.add_argument("--from", dest="date_from", default=None, help="first day (default period.warmup_start)")
    ap.add_argument("--to", dest="date_to", default=None, help="last day (default period.end)")
    ap.add_argument("--out", default=None, help="output Parquet (default paths.psa_minutes)")
    return ap.parse_args()


def print_anomalies(anom: pd.DataFrame) -> None:
    """Console summary of `anomaly_report`: anomalous minutes per channel and whether the masks cover them."""
    if anom.empty:
        print("  none")
    for c, a in anom.groupby("channel", sort=False):
        cov = (a["covered_by_masks"] * a["anomalous_minutes"]).sum() / a["anomalous_minutes"].sum()
        flag = "covered by psa.channel_masks" if cov >= 0.999 else \
            f"NOT covered by psa.channel_masks ({cov:.0%}): add a mask in the config"
        print(f"  {c:5s} {a['anomalous_minutes'].sum():7d} min in {len(a)} month(s) "
              f"{a['month'].iloc[0]} -> {a['month'].iloc[-1]}, {a['first'].min()} -> {a['last'].max()}, "
              f"max {a['max_count'].max():.3g} -> {flag}")
        bad_months = a.loc[a["covered_by_masks"] < 0.999, "month"]
        if len(bad_months):
            print(f"        months not fully covered: {', '.join(bad_months)}")


def compare_report(df: pd.DataFrame, cfg: dict, tables: Path) -> None:
    """PSA PROTONS vs ch1..ch8 of RADEM_data.csv (`compare_with_csv`) -> psa_vs_csv_shifts.csv, best shift and the
    days with minutes in only one of the two files."""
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


def main():
    """Minute table of the period from the PSA files, with the configuration, channel, anomaly and CSV checks."""
    args = parse_args()
    cfg = load_config()
    per = cfg["period"]
    start, end = args.date_from or per["warmup_start"], args.date_to or per["end"]
    tables = path(cfg, "tables_dir")
    tables.mkdir(parents=True, exist_ok=True)

    print(f"CONFIGURATION_ID over all the sc files in {path(cfg, 'psa_dir')} ...")
    ids = scan_configuration_ids(path(cfg, "psa_dir"))
    runs = configuration_runs(ids)
    runs.to_csv(tables / "psa_configuration_ids.csv", index=False)
    report_configuration(ids, runs, pd.Timestamp(start, tz="UTC"),
                         pd.Timestamp(end, tz="UTC") + pd.Timedelta("1D"))
    if args.config_ids_only:
        return

    print(f"\nReading the PSA files in {path(cfg, 'psa_dir')} ({start} -> {end}) ...")
    df = load_radem_psa(path(cfg, "psa_dir"), start, end)
    per_day = summarise(df, start, end)

    out = Path(args.out).resolve() if args.out else path(cfg, "psa_minutes")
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
          f"(minutes > {psa['anomaly_factor']} x monthly median + {psa['anomaly_offset']}):")
    print_anomalies(anom)
    if not args.no_compare:
        compare_report(df, cfg, tables)


if __name__ == "__main__":
    main()
