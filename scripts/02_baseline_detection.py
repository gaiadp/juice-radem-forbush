"""Step 2: baseline detector (B1, threshold on x_rel) + comparison with NASA predictions.

Usage:  python scripts/02_baseline_detection.py [--threshold -0.03]
Output: results/tables/candidates_B1.csv, results/tables/nasa_vs_B1_tol{6,12,24}h.csv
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
    ap.add_argument("--threshold", type=float, default=-0.03)
    ap.add_argument("--min-duration-h", type=int, default=12)
    ap.add_argument("--smooth-h", type=int, default=24)
    args = ap.parse_args()

    cfg = load_config()
    h = pd.read_pickle(path(cfg, "interim_dir") / "radem_hourly.pkl")
    # ch8 has only ~400-480 counts/h -> ~5% Poisson noise per hour: smooth over 24 h before
    # thresholding (centred window: offline analysis, onset refined later on hourly data).
    x = h["ch8_xrel"].where(~h["sep_flag"]).rolling(args.smooth_h, center=True,
                                                    min_periods=int(0.75 * args.smooth_h)).mean()

    cand = threshold_detector(x, args.threshold, args.min_duration_h)
    tables = path(cfg, "tables_dir")
    tables.mkdir(parents=True, exist_ok=True)
    cand.to_csv(tables / "candidates_B1.csv", index=False)
    print(f"{len(cand)} candidate FDs (threshold {args.threshold:.0%})")

    nasa = load_nasa_predictions(path(cfg, "nasa_dir"))
    nasa = nasa[nasa.predicted_impact_time.between(h.index.min(), h.index.max())]
    for tol in cfg["evaluation"]["tolerances_h"]:
        comp = nasa_comparison(cand, nasa, tol)
        comp.to_csv(tables / f"nasa_vs_B1_tol{tol}h.csv", index=False)
        rate = comp.groupby("impact_type")["status"].apply(lambda s: (s == "confirmed").mean())
        print(f"  tol +-{tol:>2} h  confirmed fraction by impact type: {rate.round(2).to_dict()}")


if __name__ == "__main__":
    main()
