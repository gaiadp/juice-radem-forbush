"""Step 2: baseline detector B1 (threshold on x_rel).

Usage (from the repo root):
    python scripts/02_baseline_detection.py [--channel ch8] [--threshold X] [--min-duration-h 12]
                                            [--smooth-h 24] [--sep-mask gcr|context|none] [--out FILE]
--threshold: default = the calibrated one of config `detection.b1` for the channel (0.5 false alarms per
month: gcr -3.5 %, ch8 -4.75 %, NOTES §7.4); other channels need --threshold.
Input : data/interim/radem_psa_hourly.parquet (scripts/01_preprocess_psa.py). Only the main scope is
        used (column `in_scope`, NOTES §1.4).
Output: results/tables/candidates_B1_<channel>.csv (or --out): one row per candidate + the B1 parameters
        used. For the ignore labels of the dataset builder: --channel gcr --threshold -0.02
        --out results/tables/candidates_B1_gcr_low.csv (same mirror false-alarm rate as the B2 catalogue
        at T > 6, ~1.5 per month; config `dataset.exclude_catalogues`, NOTES §6.3).
Figures of the candidates: scripts/extra/04_plot_candidates.py. Comparison with the NASA predictions:
scripts/05_nasa_comparison.py (the detector never sees NASA).

--channel: any channel with an `_xrel` column (config `psa.gcr_candidates`, or `gcr` = combined
channel). e8, cu4, cu5 are masked from 02/11 and 02/12/2025 (stuck counters, NOTES §2.3).

SEP (NOTES §2.5): by default the hours with `sep_gcr` (GCR channel contaminated) are removed before
smoothing; `--sep-mask context` uses the old ch1/ch2 flag, which also covers whole FD days and misses
the January and October FDs. Candidates whose onset falls in an SEP tail (`sep_tail`) are marked
`onset_in_sep_tail` = True: their onset is uncertain.

Known limitation (NOTES §7): onset = first hour of the 24 h centred mean below the threshold (the
centring moves it earlier, the threshold later than the start of the drop).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.detection import threshold_detector  # noqa: E402


def main():
    """B1 catalogue of one channel at the threshold of the config (or --threshold)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="ch8", help="channel with an _xrel column (default ch8)")
    ap.add_argument("--threshold", type=float, default=None,
                    help="x_rel threshold (default: config detection.b1 for the channel)")
    ap.add_argument("--min-duration-h", type=int, default=12)
    ap.add_argument("--smooth-h", type=int, default=24)
    ap.add_argument("--sep-mask", choices=["gcr", "context", "none"], default="gcr",
                    help="hours removed before smoothing: sep_gcr (default, contamination of the GCR "
                         "channel), sep_flag (old ch1/ch2 context flag) or none (NOTES §2.5)")
    ap.add_argument("--out", default=None, help="output file (default results/tables/candidates_B1_<channel>.csv)")
    args = ap.parse_args()

    cfg = load_config()
    if args.threshold is None:
        calibrated = cfg.get("detection", {}).get("b1", {})
        if args.channel not in calibrated:
            raise SystemExit(f"no calibrated B1 threshold for {args.channel} in config detection.b1 "
                             f"({', '.join(calibrated)}): pass --threshold")
        args.threshold = float(calibrated[args.channel])
    per = cfg["period"]
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    col = f"{args.channel}_xrel"
    if col not in h.columns:
        available = sorted(c[:-5] for c in h.columns if c.endswith("_xrel"))
        raise SystemExit(f"no column {col} in {path(cfg, 'psa_hourly')}; available: {', '.join(available)}")
    h = h[h["in_scope"]]

    # ~5% Poisson noise per hour for ch8: smooth over 24 h before thresholding (centred window:
    # offline analysis; the onset is refined later on hourly data).
    mask_col = {"gcr": "sep_gcr", "context": "sep_flag", "none": None}[args.sep_mask]
    masked = h[mask_col].astype(bool) if mask_col else pd.Series(False, index=h.index)
    x = h[col].where(~masked).rolling(args.smooth_h, center=True,
                                      min_periods=int(0.75 * args.smooth_h)).mean()
    cand = threshold_detector(x, args.threshold, args.min_duration_h)
    cand.insert(0, "channel", args.channel)
    if "sep_tail" in h.columns:  # onset inside an SEP tail -> uncertain (NOTES §2.5)
        cand["onset_in_sep_tail"] = h["sep_tail"].reindex(cand["onset"]).fillna(False).to_numpy(dtype=bool)
    # B1 parameters, so that the figures (scripts/extra/04_plot_candidates.py) redraw the same curve
    cand["threshold"], cand["min_duration_h"] = args.threshold, args.min_duration_h
    cand["smooth_h"], cand["sep_mask"] = args.smooth_h, mask_col or "none"

    dest = Path(args.out) if args.out else path(cfg, "tables_dir") / f"candidates_B1_{args.channel}.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    cand.to_csv(dest, index=False)
    print(f"{len(cand)} candidate FDs on {args.channel} in {per['start']} -> {per['end']} "
          f"(threshold {args.threshold:.2%}, >= {args.min_duration_h} h, {args.smooth_h} h smoothing, "
          f"SEP mask: {mask_col or 'none'}, {masked.mean():.1%} of the hours)")

    print(f"Saved {dest}. NASA comparison: python scripts/05_nasa_comparison.py --candidates {dest}")


if __name__ == "__main__":
    main()
