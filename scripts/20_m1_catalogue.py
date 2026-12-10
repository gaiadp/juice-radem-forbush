"""Step 20: M1 catalogue on the real series, from the cross-fitted score series of scripts/16_train_m1.py.

`null_scores.parquet` holds the M1 score at every real hour of Config 2, each month scored by the model of the fold
that did not use that month (cross-fitting, NOTES §7.1). Candidates = peaks of the score series: hours with the
highest score within +-`nms_h` / 2, then greedy non-maximum suppression (peaks closer than `nms_h` merged, the
highest kept); onset = peak hour.

Operating points (one catalogue each, all compared by scripts/19_gold_comparison.py):
  --n-match FILE ...  same number of candidates as each catalogue FILE (NOTES §7.4 "second view": compares detectors
                      at the same number of candidates, no false-alarm estimate needed); default: the B1 and B2 `gcr`
                      catalogues present in results/tables
  --far X ...         X false alarms per month on the null hours far from known events (`near_real` = 0): the
                      peaks there are counted as false alarms. Biased in favour of M1 (NOTES §7.4: real FDs missing
                      from the catalogues behind `near_real` lower the estimate; B2 T > 6 events are not in it)
Usage (from the repo root):
    python scripts/20_m1_catalogue.py
    python scripts/20_m1_catalogue.py --far 0.5 1 --n-match results/tables/candidates_B2_gcr.csv
Output: results/tables/candidates_M1_<tag>.csv (onset, score, threshold, fold, near_real, source = folder of the
        score series, used by scripts/21_summary_table.py)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402


def score_peaks(s: pd.DataFrame, nms_h: float) -> pd.DataFrame:
    """Peaks of an hourly score series (columns time, score): local maxima within +-nms_h/2, then greedy NMS."""
    s = s.sort_values("time").reset_index(drop=True)
    x = s.set_index("time")["score"].astype(float)
    win = f"{int(nms_h) + 1}h"
    local = x.rolling(win, center=True, min_periods=1).max()
    cand = s[(x.to_numpy() >= local.to_numpy()) & x.notna().to_numpy()].sort_values("score", ascending=False)
    kept, times = [], []
    for i, r in cand.iterrows():
        if all(abs((r["time"] - t) / pd.Timedelta("1h")) >= nms_h for t in times):
            kept.append(i)
            times.append(r["time"])
    return s.loc[kept].sort_values("time").reset_index(drop=True)


def main():
    """M1 (or M2) catalogues at the requested false-alarm rates or numbers of candidates."""
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--far", type=float, nargs="*", default=[0.5])
    ap.add_argument("--n-match", type=Path, nargs="*", default=None)
    ap.add_argument("--nms-h", type=float, default=48)
    ap.add_argument("--m1-version", default=None, help="M1 run to read instead of config m1.version")
    ap.add_argument("--detector", default="M1", choices=["M1", "M2"],
                    help="M2: score series of scripts/23_train_m2.py (config m2.version, --m2-version)")
    ap.add_argument("--m2-version", default=None, help="M2 run to read instead of config m2.version")
    args = ap.parse_args()
    if args.m1_version:
        cfg["m1"]["version"] = args.m1_version
    if args.m2_version:
        cfg["m2"]["version"] = args.m2_version
    ds = path(cfg, "processed_dir") / cfg["dataset"]["version"]
    if args.detector == "M2":
        f_dir, mv, step = ds / "m2" / cfg["m2"]["version"], cfg["m2"]["version"], "23_train_m2.py"
    else:
        f_dir, mv, step = ds / cfg["features"]["version"] / cfg["m1"]["version"], cfg["m1"]["version"], "16_train_m1.py"
    f = f_dir / "null_scores.parquet"
    if not f.exists():
        sys.exit(f"{f} missing: run scripts/{step} on all folds first")
    s = pd.read_parquet(f)
    s["time"] = pd.to_datetime(s["time"], utc=True)
    if s["fold"].nunique() < s["fold"].max() + 1:
        print("warning: not every fold has scores (script 16 run on some folds only)")
    peaks = score_peaks(s, args.nms_h)
    months_far = (~s["near_real"].astype(bool)).sum() / (24 * 365.25 / 12)
    print(f"{len(s)} scored hours ({len(s) / 730.5:.1f} months, {months_far:.1f} far from known events); "
          f"{len(peaks)} score peaks (NMS {args.nms_h:.0f} h)")

    tab = path(cfg, "tables_dir")
    m1v = mv
    points = []
    far_peaks = np.sort(peaks.loc[~peaks["near_real"].astype(bool), "score"].to_numpy())[::-1]
    for x in args.far:
        k = int(np.floor(x * months_far))            # allowed false alarms in the far hours
        thr = far_peaks[k] if k < len(far_peaks) else 0.0   # strictly above the (k+1)-th far peak
        points.append((f"{m1v}_far{x:g}", thr, f"{x:g} false alarms / month on the null hours far from known events"))
    match = args.n_match if args.n_match is not None else [p for p in (tab / "candidates_B1_gcr.csv",
                                                                       tab / "candidates_B2_gcr.csv") if p.exists()]
    for m in match:
        n = len(pd.read_csv(m))
        top = np.sort(peaks["score"].to_numpy())[::-1]
        thr = top[n] if n < len(top) else 0.0
        points.append((f"{m1v}_n{n}_as_{Path(m).stem.replace('candidates_', '')}", thr, f"{n} candidates as {Path(m).name}"))

    for tag, thr, what in points:
        c = peaks[peaks["score"] > thr].rename(columns={"time": "onset"})
        c = c[["onset", "score", "fold", "near_real"]].assign(threshold=thr,
                                                               source=f_dir.relative_to(REPO_ROOT).as_posix())
        out = tab / f"candidates_{args.detector}_{tag}.csv"
        c.to_csv(out, index=False)
        print(f"{tag:28s} threshold {thr:.3f}: {len(c):3d} candidates ({int(c['near_real'].sum())} near known events) "
              f"[{what}] -> {out.name}")
    print("Next: python scripts/19_gold_comparison.py")


if __name__ == "__main__":
    main()
