"""Step 4: quick-look figures of the B1 candidates (layout of the tutors' plots, NOTES §7).

Usage (from the repo root):
    python scripts/04_plot_candidates.py [--channel gcr] [--before-d 5] [--after-d 10]
Input : results/tables/candidates_B1_<channel>.csv (scripts/02_baseline_detection.py),
        data/interim/radem_psa_hourly.parquet, the NASA lists in data/raw/nasa/
Output: results/figures/candidates_B1_<channel>/NN_<YYYYMMDD_HH>.png, one per candidate, and index.csv
        (candidate, nearest NASA prediction, lag, file). Not versioned; the PNG files of a previous run
        in that folder are removed first, so the folder always matches the current candidate table.

Each figure (plotting.plot_psa_event): (1) ch1 and hi2 relative to their typical level (SEP context),
(2) rate of the channel with 6 h rate and baseline, (3) x_rel and the B1 curve with threshold, onset
and minimum; SEP flags, data gaps and NASA predictions (±24 h band) are drawn on top. The B1
parameters (threshold, smoothing, SEP mask) are read from the candidate table.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.io import load_nasa_predictions  # noqa: E402
from radem_fd.plotting import plot_psa_event  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--channel", default="gcr", help="channel of the candidate table (default gcr)")
    ap.add_argument("--before-d", type=float, default=5, help="days shown before the onset")
    ap.add_argument("--after-d", type=float, default=10, help="days shown after the onset")
    args = ap.parse_args()

    cfg = load_config()
    tables = path(cfg, "tables_dir")
    src = tables / f"candidates_B1_{args.channel}.csv"
    if not src.exists():
        raise SystemExit(f"{src} not found: run scripts/02_baseline_detection.py --channel {args.channel} first")
    cand = pd.read_csv(src, parse_dates=["onset", "t_min"])
    h = pd.read_parquet(path(cfg, "psa_hourly"))

    per = cfg["period"]
    lo = pd.Timestamp(per["warmup_start"], tz="UTC")
    hi = pd.Timestamp(per["end"], tz="UTC") + pd.Timedelta("1D")
    nasa = load_nasa_predictions(path(cfg, "nasa_dir"))
    nasa = nasa[(nasa.predicted_impact_time >= lo) & (nasa.predicted_impact_time < hi)]

    out = path(cfg, "figures_dir") / f"candidates_B1_{args.channel}"
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.png"):
        old.unlink()

    rows = []
    for i, c in enumerate(cand.itertuples(), start=1):
        onset = pd.Timestamp(c.onset)
        sep_mask = getattr(c, "sep_mask", "sep_gcr")
        sep_mask = None if sep_mask in (None, "none") or pd.isna(sep_mask) else sep_mask
        tail = bool(getattr(c, "onset_in_sep_tail", False))
        lag = (onset - nasa.predicted_impact_time) / pd.Timedelta("1h")
        near = nasa.loc[lag.abs().idxmin()] if len(nasa) else None
        near_txt = (f"nearest NASA prediction {near.predicted_impact_time:%d/%m %H:%M} ({near.impact_type}), "
                    f"onset − prediction = {lag.loc[near.name]:+.0f} h") if near is not None else ""
        title = (f"B1 candidate {i} on {args.channel}: onset {onset:%d/%m/%Y %H:%M} UTC, depth "
                 f"{100 * c.depth:+.1f}%" + ("  (onset in SEP tail: uncertain)" if tail else "")
                 + (f"\n{near_txt}" if near_txt else ""))
        fig = plot_psa_event(
            h, onset, channel=args.channel, before_d=args.before_d, after_d=args.after_d, onset=onset,
            t_min=pd.Timestamp(c.t_min), depth=c.depth, onset_in_sep_tail=tail, predictions=nasa,
            threshold=getattr(c, "threshold", -0.03), smooth_h=int(getattr(c, "smooth_h", 24)),
            sep_mask=sep_mask, title=title)
        name = f"{i:02d}_{onset:%Y%m%d_%H}.png"
        fig.savefig(out / name, dpi=130, facecolor=fig.get_facecolor())
        plt.close(fig)
        rows.append({"n": i, "onset": onset, "t_min": c.t_min, "depth": c.depth, "onset_in_sep_tail": tail,
                     "nearest_prediction": near.predicted_impact_time if near is not None else pd.NaT,
                     "impact_type": near.impact_type if near is not None else "",
                     "lag_h": float(lag.loc[near.name]) if near is not None else float("nan"),
                     "file": name})
    pd.DataFrame(rows).to_csv(out / "index.csv", index=False)
    print(f"{len(rows)} figures in {out} (index.csv lists the nearest NASA prediction of each candidate)")


if __name__ == "__main__":
    main()
