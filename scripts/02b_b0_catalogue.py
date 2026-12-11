"""Step 2b: B0 catalogue, the tutors' method on daily sums of ch8 (src/radem_fd/baseline_b0.py, NOTES §7), for the
B0 row of the comparison table (scripts 05, 19, 21).

Usage (from the repo root):
    python scripts/02b_b0_catalogue.py                  # gaps version at config b0.threshold (-2 %)
    python scripts/02b_b0_catalogue.py --mode literal   # Adel's literal version (not calibrated: a gap = -100 %)
Input : data/interim/radem_psa_hourly.parquet (scripts/01_preprocess_psa.py). The baseline also uses the warm-up days
        before the scope; only candidates with the onset on a day in scope are kept (column `in_scope`).
Output: results/tables/candidates_B0_<mode>_<channel>.csv (or --out): onset (start of the first day below the
        threshold), t_min, depth, baseline (frozen at the onset) + the B0 parameters used.

The gaps version uses the same functions and parameters (config `b0`) as the detector "B0 ch8" of
scripts/11_threshold_calibration.py and 14_null_thresholds.py, without a SEP mask: at -2 % it is at 0.5 false alarms
per month on the mirror test, like B1 at -3.5 % and B2 at T 9.5 (NOTES §7.4). Script 21 reads its synthetic recall
from the script-11 table (catalogue name B0_gaps_ch8 -> detector "B0 ch8"); the literal version has none.
Next: python scripts/05_nasa_comparison.py --candidates results/tables/candidates_B0_gaps_ch8.csv, then 19 and 21.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from radem_fd.baseline_b0 import MODES, run_b0  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402


def parse_args(b: dict):
    """Command-line options: version, channel, threshold, output file (defaults from config `b0`)."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", default="gaps", choices=MODES)
    ap.add_argument("--channel", default=b["channel"])
    ap.add_argument("--threshold", type=float, default=float(b["threshold"]),
                    help="relative daily deviation (default config b0.threshold, calibrated for the gaps version)")
    ap.add_argument("--out", default=None, help="default results/tables/candidates_B0_<mode>_<channel>.csv")
    return ap.parse_args()


def main():
    """B0 catalogue of one channel and version -> CSV read by scripts 05, 19 and 21."""
    cfg = load_config()
    b = cfg["b0"]
    args = parse_args(b)
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    if f"{args.channel}_counts" not in h.columns:
        raise SystemExit(f"no column {args.channel}_counts in {path(cfg, 'psa_hourly')}")
    _, cand = run_b0(h, args.channel, args.mode, threshold=args.threshold, min_days=b["min_days"],
                     window_days=b["window_days"], merge_gap_d=b["merge_gap_d"], baseline_days=b["baseline_days"],
                     min_baseline_days=b["min_baseline_days"], min_coverage=b["min_coverage"])
    cand["window_days"], cand["merge_gap_d"] = b["window_days"], b["merge_gap_d"]
    dest = (Path(args.out) if args.out
            else path(cfg, "tables_dir") / f"candidates_B0_{args.mode}_{args.channel}.csv")
    dest.parent.mkdir(parents=True, exist_ok=True)
    cand.to_csv(dest, index=False)
    note = "" if args.mode == "gaps" else " (literal: not calibrated, a gap counts as a -100 % day)"
    print(f"B0-{args.mode} on {args.channel}: {len(cand)} candidates in scope (threshold {args.threshold:.1%}, "
          f">= {b['min_days']} days){note}\nSaved {dest}. NASA comparison: "
          f"python scripts/05_nasa_comparison.py --candidates {dest}")


if __name__ == "__main__":
    main()
