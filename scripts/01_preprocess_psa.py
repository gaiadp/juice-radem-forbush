"""Step 1, PSA version: minute table of the PSA files -> hourly series with quality mask, SEP flag,
baseline, x_rel and Poisson z-score for every candidate GCR channel (NOTES §5).

Usage (from the repo root):  python scripts/01_preprocess_psa.py
Input : data/interim/radem_psa_minutes.parquet (scripts/00_psa_to_interim.py)
Output: data/interim/radem_psa_hourly.parquet

Differences from scripts/01_preprocess.py (CSV version, kept for now):
- all PSA channels (config `psa.gcr_candidates`), not only ch8;
- quality mask from the housekeeping (RADEM_MODE, detector heads), applied per detector head;
- per-channel masks for anomalous counters (config `psa.channel_masks`): the hourly values of the
  channel are NaN in every hour touched by the mask, the other channels of the group are kept;
- combined GCR channel "gcr" = minute sum of `psa.gcr_combined` (valid only when all its channels are
  present and unmasked), with its own n_valid_gcr, baseline, x_rel and z. gcr_z uses the Poisson
  formula like every channel, but it is not N(0, 1): on quiet hours of 2025 its robust std is ~1.9
  (shared counts between electron bins, var/mean 1.28, plus the slow GCR variations relative to the
  causal baseline, NOTES §3) -> calibrate thresholds on quiet data;
- three SEP levels (NOTES §2.5, config `psa.sep`): `sep_flag` = SEP context (ch1/ch2, excluded from
  the baseline); `sep_gcr` = the GCR channel is above its baseline (contaminated: detectors mask these
  hours); `sep_tail` = SEP tail seen in hi2 (hours kept, FD onset uncertain);
- valid minutes counted per detector head (preprocessing.resample_counts_by_group);
- baseline with a fixed min_periods (config `preprocessing.baseline_min_frac`);
- analysis period from the config (`period`): warm-up rows are kept but flagged in_scope = False;
- Parquet output. Coarser resolutions (6 h, 1 day): preprocessing.aggregate(h, "6h").
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import preprocessing as pp  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.io import PSA_HEADS, psa_count_columns  # noqa: E402


def main():
    cfg = load_config()
    pc, per, psa = cfg["preprocessing"], cfg["period"], cfg["psa"]
    rule = pc["resample"]
    lo = pd.Timestamp(per["warmup_start"], tz="UTC")
    hi = pd.Timestamp(per["end"], tz="UTC") + pd.Timedelta("1D")
    scope_lo = pd.Timestamp(per["start"], tz="UTC")

    print("Loading the PSA minute table ...")
    df = pd.read_parquet(path(cfg, "psa_minutes"))
    df = df[(df.index >= lo) & (df.index < hi)]
    cols = psa_count_columns(df.columns)
    groups = pp.channel_groups(cols)
    print(f"  {len(df):,} minutes, {len(cols)} count channels in groups {list(groups)}")

    # quality mask (NOTES §5 step 3), per detector head
    bad = pp.psa_bad_minutes(df, groups, PSA_HEADS)
    counts = df[cols].copy()
    for g, gcols in groups.items():
        counts.loc[bad[g], gcols] = np.nan
        if bad[g].any():
            print(f"  quality mask: {int(bad[g].sum())} minutes removed for group '{g}'")

    grid = pp.to_minute_grid(counts)
    grid = pp.apply_exclusions(grid, cfg["excluded_periods"])

    # per-channel masks (stuck counters, NOTES §2.3) and combined GCR channel (NOTES §5 step 11)
    masked = pp.channel_mask_minutes(grid.index, cols, psa.get("channel_masks"))
    groups_h = dict(groups)
    if psa.get("gcr_combined"):
        grid["gcr"] = pp.combined_channel(grid, psa["gcr_combined"], masked=masked)
        groups_h["gcr"] = ["gcr"]
    h = pp.resample_counts_by_group(grid, groups_h, rule, pc["min_coverage"])
    bad_h = masked.resample(rule).max()
    bad_h = bad_h.loc[:, bad_h.any()]
    h = pp.mask_channels(h, bad_h)
    for c in bad_h.columns:
        print(f"  channel mask: {c} set to NaN in {int(bad_h[c].sum())} hours "
              f"(from {bad_h.index[bad_h[c].to_numpy()][0]})")

    extra = {}
    extra["config_id"] = df["config_id"].resample(rule).max().reindex(h.index)
    extra["phase"] = df["phase"].astype(object).resample(rule).first().reindex(h.index).astype("category")
    extra["in_scope"] = pd.Series((h.index >= scope_lo) & (h.index < hi), index=h.index)

    sep = pd.Series(False, index=h.index)
    for c in psa["sep_channels"]:
        sep |= pp.sep_flag(h[f"{c}_rate"], pc["baseline_days"], pc["sep_sigma"]).fillna(False).astype(bool)
    extra["sep_flag"] = sep

    # baseline / x_rel / z for every candidate GCR channel; never across a configuration change
    segments = extra["config_id"].ffill().bfill()
    bins_per_day = pd.Timedelta("1D") / pd.Timedelta(rule)
    min_periods = int(pc["baseline_min_frac"] * pc["baseline_days"] * bins_per_day)
    group_of = {c: g for g, gc in groups_h.items() for c in gc}
    with_baseline = list(psa["gcr_candidates"]) + (["gcr"] if "gcr" in groups_h else [])
    for c in with_baseline:
        if f"{c}_rate" not in h:
            print(f"  warning: candidate channel {c} not in the data, skipped")
            continue
        b = pp.causal_baseline(h[f"{c}_rate"], pc["baseline_days"], mask=sep, segments=segments,
                               min_periods=min_periods)
        b = b.where(b > 0)  # channels with a zero median carry no usable baseline
        extra[f"{c}_baseline"] = b
        extra[f"{c}_xrel"] = pp.relative_deviation(h[f"{c}_rate"], b)
        extra[f"{c}_z"] = pp.poisson_zscore(h[f"{c}_counts"], b, h[f"n_valid_{group_of[c]}"])
    # SEP flags (NOTES §2.5): sep_flag = context (above); sep_gcr = contamination of the GCR channel;
    # sep_tail = SEP tail (hi2 high), onset uncertain
    sc = psa["sep"]
    tx = f"{sc['tail_channel']}_xrel"
    if tx in extra:
        extra["sep_tail"] = pp.sep_tail_flag(extra[tx], sc["tail_window_h"], sc["tail_xrel"])
    quiet = extra["in_scope"] & ~sep
    gz = f"{sc['gcr_channel']}_z"
    if gz in extra:
        # sep_gcr only near an SEP seen by ch1/ch2 or hi2 (NOTES §2.5): outside, a GCR channel above
        # its baseline is baseline lag or an instrumental step, not SEP contamination
        ctx_pad = sc.get("gcr_context_pad_h")
        ctx = None if ctx_pad is None else sep | extra.get("sep_tail", False)
        extra["sep_gcr"], sigma_gcr = pp.sep_contamination_flag(
            extra[gz], quiet, sc["gcr_sigma"], sc["gcr_pad_h"], context=ctx,
            context_pad_h=ctx_pad if ctx_pad is not None else 0)
    h = pd.concat([h, pd.DataFrame(extra, index=h.index)], axis=1)

    out = path(cfg, "psa_hourly")
    out.parent.mkdir(parents=True, exist_ok=True)
    h.to_parquet(out, compression="zstd")

    s = h[h["in_scope"]]
    print(f"Saved {out} ({out.stat().st_size / 1e6:.1f} MB): {len(h):,} hourly bins "
          f"({len(s):,} in scope {per['start']} -> {per['end']}), {h.shape[1]} columns")
    print("  valid bins in scope per group: " + ", ".join(
        f"{g} {s[f'{gc[0]}_counts'].notna().mean():.1%}" for g, gc in groups_h.items()))
    if "gcr" in groups_h:
        print(f"  combined channel gcr = {' + '.join(psa['gcr_combined'])}: median "
              f"{s['gcr_counts'].median():.0f} counts/h ({1 / np.sqrt(s['gcr_counts'].median()):.1%} "
              f"Poisson noise per hour)")
    print(f"  SEP hours in scope: sep_flag (context, ch1/ch2) {s['sep_flag'].mean():.1%}"
          + (f" | sep_gcr ({sc['gcr_channel']} z > {sc['gcr_sigma']} x {sigma_gcr:.2f}, "
             f"+-{sc['gcr_pad_h']} h) {s['sep_gcr'].mean():.1%}" if "sep_gcr" in s else "")
          + (f" | sep_tail ({sc['tail_channel']}) {s['sep_tail'].mean():.1%}" if "sep_tail" in s else ""))
    print(f"  baseline min_periods: {min_periods} bins of {rule}")


if __name__ == "__main__":
    main()
