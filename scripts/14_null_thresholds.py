"""Step 14: thresholds of B0 / B1 / B2 on the null data (NOTES §7.4), compared with the mirror test of
scripts/11_threshold_calibration.py.

Null data = the real hourly series, unchanged, every detector in its normal configuration (as the `null`
table of the dataset builder, on which M1 / M2 will be calibrated out of fold). A candidate is a false
alarm if it is farther than --pad-d from every known real event; the rate is per month of the in-scope
hours with valid data of the detector, the hours near the known events left out
(calibration.null_far_table). Three estimates:
  raw       : nothing left out (upper bound: real FDs count as false alarms);
  others    : known events = the catalogues of the OTHER detector kinds + reference FDs (a detector never
              uses its own catalogue: it would have zero false alarms above the catalogue threshold by
              construction). Biased low where two detectors share a false alarm, high where a real FD is
              missed by the others;
  reference : reference FDs only (independent of every detector).
The catalogues are those of the operating points (B1 gcr, B2 gcr at 0.5 per month), not the low-threshold
B2 catalogue of the dataset builder: a permissive catalogue hides the false alarms of the detectors
compared with it.

Usage (from the repo root):
    python scripts/14_null_thresholds.py [--targets 0.25 0.5 1] [--catalogues FILE ...] [--pad-d 3]
                                         [--recall]
Input : data/interim/radem_psa_hourly.parquet; the catalogues (default results/tables/candidates_B1_gcr.csv
        from scripts/02, candidates_B2_gcr.csv from scripts/12) + reference FDs of the config;
        results/tables/threshold_calibration_thresholds.csv (mirror thresholds, scripts/11)
Output: results/tables/null_far.csv (rate vs threshold, three estimates), null_thresholds.csv (threshold
        per detector, target and estimate, next to the mirror one); with --recall also null_recall.csv
        (recall on the same V5 injections as scripts/11, at the thresholds of every estimate, ~6 min).
Neither the NASA predictions nor the tutors' labels are used.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import calibration as cal  # noqa: E402
from radem_fd import dataset as dsm  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.preprocessing import robust_std  # noqa: E402

CATALOGUES = ["results/tables/candidates_B1_gcr.csv", "results/tables/candidates_B2_gcr.csv"]
SHOW_BINS = ["(0.02, 0.03]", "(0.03, 0.05]", "(0.05, 0.08]", "> 5%"]


def calibration_script():
    """scripts/11_threshold_calibration.py as a module (same injections and recall table)."""
    spec = importlib.util.spec_from_file_location("s11", Path(__file__).with_name("11_threshold_calibration.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=float, nargs="+", default=[0.25, 0.5, 1.0], help="false alarms per month")
    ap.add_argument("--catalogues", nargs="+", default=CATALOGUES, help="known real events (column onset)")
    ap.add_argument("--pad-d", type=float, default=None, help="default: config dataset.negative_clear_d")
    ap.add_argument("--recall", action="store_true", help="recall on the V5 injections of scripts/11")
    ap.add_argument("--n-fd", type=int, default=600)
    ap.add_argument("--n-null", type=int, default=300)
    ap.add_argument("--n-sep", type=int, default=300)
    args = ap.parse_args()
    cfg = load_config()
    tables = path(cfg, "tables_dir")
    pad = cfg["dataset"]["negative_clear_d"] if args.pad_d is None else args.pad_d
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    real = dsm.load_catalogues([{"file": f} for f in args.catalogues], REPO_ROOT,
                               cfg["channel_selection"]["reference_fds"])
    print(f"Known real events (±{pad:g} d): " + ", ".join(f"{s} {n}" for s, n in real["source"].value_counts()
                                                          .sort_index().items()))

    far = cal.null_far_table(h, cal.DETECTORS, cfg, real, pad_d=pad)
    far.to_csv(tables / "null_far.csv", index=False)
    mf = tables / "threshold_calibration_thresholds.csv"
    mirror = pd.read_csv(mf) if mf.exists() else None
    rows = []
    for det in cal.DETECTORS:
        f = far[far["detector"] == det.name].reset_index(drop=True)
        for target in args.targets:
            row = {"detector": det.name, "target_far": target}
            if mirror is not None:
                m = mirror[(mirror["detector"] == det.name) & np.isclose(mirror["target_far"], target)]
                row["mirror"] = float(m["threshold"].iloc[0]) if len(m) else np.nan
            for k in cal.NULL_ESTIMATES:
                thr = cal.threshold_at_far(f["threshold"], f[f"far_{k}"], target)
                r = f[f["threshold"] == thr]
                row.update({k: thr, f"n_{k}": int(r[f"n_{k}"].iloc[0]) if len(r) else np.nan})
            for k in cal.NULL_ESTIMATES:
                row[f"months_{k}"] = f[f"months_{k}"].iloc[0]
            rows.append(row)
    thr = pd.DataFrame(rows)
    for k in cal.NULL_ESTIMATES:
        thr[f"n_{k}"] = thr[f"n_{k}"].astype("Int64")
    thr.to_csv(tables / "null_thresholds.csv", index=False)
    cols = ["detector", "target_far"] + (["mirror"] if mirror is not None else []) + \
        [c for k in cal.NULL_ESTIMATES for c in (k, f"n_{k}")]
    print("\nThresholds on the null data (n = false alarms at that threshold) and of the mirror test:")
    print(thr[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("Exposure (months): " + ", ".join(f"{k} {thr[f'months_{k}'].min():.1f}-{thr[f'months_{k}'].max():.1f}"
                                            for k in cal.NULL_ESTIMATES))

    if not args.recall:
        print(f"Saved {tables / 'null_far.csv'}, {tables / 'null_thresholds.csv'} (--recall: recall at these "
              "thresholds on the injections of scripts/11)")
        return
    s11 = calibration_script()
    estimates = (["mirror"] if mirror is not None else []) + list(cal.NULL_ESTIMATES)
    thresholds = {det.name: {f"{k}|{t}": float(thr.loc[(thr["detector"] == det.name)
                                                        & np.isclose(thr["target_far"], t), k].iloc[0])
                             for k in estimates for t in args.targets}
                  for det in cal.DETECTORS}
    scope = h["in_scope"].astype(bool)
    sigma = robust_std(h["gcr_z"][scope & ~h["sep_flag"].astype(bool)])
    inj = s11.run_injections(h, cfg, sigma, thresholds, args.n_fd, args.n_null, args.n_sep)
    rec = s11.recall_table(inj, thresholds, s11.candidates_per_month(h, cfg, thresholds))
    key = rec.pop("target_far").str.split("|", expand=True)
    rec.insert(1, "estimate", key[0])
    rec.insert(2, "target_far", key[1].astype(float))
    rec.to_csv(tables / "null_recall.csv", index=False)
    show = rec[rec["depth_bin"].isin(SHOW_BINS)]
    print("\nRecall (corrected for chance) by depth, at the threshold of each estimate:")
    print(show.pivot_table(index=["target_far", "estimate", "detector"], columns="depth_bin",
                           values="recall_corrected")[SHOW_BINS].to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"Saved {tables / 'null_far.csv'}, {tables / 'null_thresholds.csv'}, {tables / 'null_recall.csv'}")


if __name__ == "__main__":
    main()
