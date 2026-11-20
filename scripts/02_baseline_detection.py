"""Step 2: baseline detector B1 (threshold on x_rel) + comparison with NASA predictions.

Usage (from the repo root):
    python scripts/02_baseline_detection.py [--channel ch8] [--threshold -0.03] [--min-duration-h 12]
                                            [--smooth-h 24] [--sep-mask gcr|context|none]
Input : data/interim/radem_psa_hourly.parquet (scripts/01_preprocess_psa.py) and the NASA lists in
        data/raw/nasa/. Only the main scope is used (column `in_scope`, NOTES §1.4).
Output: results/tables/candidates_B1_<channel>.csv  (one row per candidate + the B1 parameters used)
        results/tables/nasa_vs_B1_<channel>_tol{6,12,24}h.csv
Figures of the candidates: scripts/04_plot_candidates.py.

--channel: any channel with an `_xrel` column (config `psa.gcr_candidates`, or `gcr` = combined
channel). e8, cu4, cu5 are masked from 02/11 and 02/12/2025 (stuck counters, NOTES §2.3).

SEP (NOTES §2.5): by default the hours with `sep_gcr` (GCR channel contaminated) are removed before
smoothing; `--sep-mask context` uses the old ch1/ch2 flag, which also covers whole FD days and misses
the January and October FDs. Candidates whose onset falls in an SEP tail (`sep_tail`) are marked
`onset_in_sep_tail` = True: their onset is uncertain.

Known limitations, to fix in PLAN phase 2 (NOTES §6.4, §7): fixed threshold (not calibrated on a
false-alarm rate), one-to-one NASA matching without groups, no `undeterminable` status, no null rate
from random times, the NASA date typo `0205` is not corrected yet.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.detection import threshold_detector  # noqa: E402
from radem_fd.evaluation import nasa_comparison  # noqa: E402
from radem_fd.io import load_nasa_predictions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="ch8", help="channel with an _xrel column (default ch8)")
    ap.add_argument("--threshold", type=float, default=-0.03)
    ap.add_argument("--min-duration-h", type=int, default=12)
    ap.add_argument("--smooth-h", type=int, default=24)
    ap.add_argument("--sep-mask", choices=["gcr", "context", "none"], default="gcr",
                    help="hours removed before smoothing: sep_gcr (default, contamination of the GCR "
                         "channel), sep_flag (old ch1/ch2 context flag) or none (NOTES §2.5)")
    args = ap.parse_args()

    cfg = load_config()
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
    # B1 parameters, so that the figures (scripts/04_plot_candidates.py) redraw the same curve
    cand["threshold"], cand["min_duration_h"] = args.threshold, args.min_duration_h
    cand["smooth_h"], cand["sep_mask"] = args.smooth_h, mask_col or "none"

    tables = path(cfg, "tables_dir")
    tables.mkdir(parents=True, exist_ok=True)
    cand.to_csv(tables / f"candidates_B1_{args.channel}.csv", index=False)
    print(f"{len(cand)} candidate FDs on {args.channel} in {per['start']} -> {per['end']} "
          f"(threshold {args.threshold:.0%}, >= {args.min_duration_h} h, {args.smooth_h} h smoothing, "
          f"SEP mask: {mask_col or 'none'}, {masked.mean():.1%} of the hours)")

    lo = pd.Timestamp(per["start"], tz="UTC")
    hi = pd.Timestamp(per["end"], tz="UTC") + pd.Timedelta("1D")
    nasa = load_nasa_predictions(path(cfg, "nasa_dir"))
    nasa = nasa[(nasa.predicted_impact_time >= lo) & (nasa.predicted_impact_time < hi)]
    print(f"{len(nasa)} NASA predictions in the period")
    for tol in cfg["evaluation"]["tolerances_h"]:
        comp = nasa_comparison(cand, nasa, tol)
        comp.to_csv(tables / f"nasa_vs_B1_{args.channel}_tol{tol}h.csv", index=False)
        rate = comp.groupby("impact_type")["status"].apply(lambda s: (s == "confirmed").mean())
        print(f"  tol +-{tol:>2} h  confirmed fraction by impact type: {rate.round(2).to_dict()}")


if __name__ == "__main__":
    main()
