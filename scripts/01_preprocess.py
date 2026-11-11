"""Step 1: raw minute counts -> clean hourly series with baseline, x_rel, z-score and SEP flag.

Usage (from the repo root):  python scripts/01_preprocess.py
Output: data/interim/radem_hourly.pkl
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from radem_fd import preprocessing as pp  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.io import load_radem  # noqa: E402


def main():
    cfg = load_config()
    pc = cfg["preprocessing"]

    print("Loading RADEM minute data ...")
    raw = load_radem(path(cfg, "radem_csv"))
    print(f"  {len(raw):,} rows, {raw.index.min()} -> {raw.index.max()}")

    df = pp.to_minute_grid(raw)
    df = pp.apply_exclusions(df, cfg["excluded_periods"])
    print(f"  minute coverage: {df.notna().all(axis=1).mean():.1%}")

    h = pp.resample_counts(df, pc["resample"], pc["min_coverage"])
    h["config"] = pp.add_configuration(h, cfg["configurations"])

    sep = None
    for c in pc["sep_channels"]:
        f = pp.sep_flag(h[f"{c}_rate"], pc["baseline_days"], pc["sep_sigma"])
        sep = f if sep is None else (sep | f)
    h["sep_flag"] = sep.fillna(False)

    for c in pc["gcr_channels"]:
        b = pp.causal_baseline(h[f"{c}_rate"], pc["baseline_days"], mask=h["sep_flag"], segments=h["config"])
        h[f"{c}_baseline"] = b
        h[f"{c}_xrel"] = pp.relative_deviation(h[f"{c}_rate"], b)
        h[f"{c}_z"] = pp.poisson_zscore(h[f"{c}_counts"], b, h["n_valid"])

    out = path(cfg, "interim_dir") / "radem_hourly.pkl"
    out.parent.mkdir(parents=True, exist_ok=True)
    h.to_pickle(out)
    print(f"Saved {out}  ({len(h):,} hourly bins, {h['ch8_rate'].notna().mean():.1%} valid)")


if __name__ == "__main__":
    main()
