"""Step 10: synthetic training set for B2 thresholds, M1 and M2 (NOTES §6.3 "Dataset builder", §7.1, §7.4).

No train/val/test split: months are assigned to `dataset.n_folds` cross-validation folds (group k-fold);
models are tuned on the folds, retrained on all of them and tested on the real gold set (quiz) + NASA.

Usage (from the repo root):
    python scripts/10_build_dataset.py                  # full size of config `dataset.n_windows`
    python scripts/10_build_dataset.py --scale 0.05     # quick run (5 % of the windows)
    python scripts/10_build_dataset.py --check          # + B1 recall vs depth on all FD windows, per fold
    python scripts/10_build_dataset.py --gold FILE.csv  # + windows close to gold-set events (column onset)
Input : data/interim/radem_psa_hourly.parquet, the catalogues of config `dataset.exclude_catalogues`
        (now results/tables/candidates_B1_gcr.csv: scripts/02_baseline_detection.py --channel gcr; only for
        the ignore labels candidates_B1_gcr_low.csv: scripts/02 --channel gcr --threshold -0.02 --out FILE, and
        candidates_B2_gcr_low.csv: scripts/12_b2_catalogue.py --threshold 6 --out FILE),
        results/tables/injector_sep_episodes.csv (made if missing)
Output: <processed_dir>/<dataset.version>/ blocks, windows, events, null (.parquet),
        hours/fold-<k>-part-<i>.parquet, config_used.yaml; results/tables/dataset_<version>_summary.csv
Load with `radem_fd.dataset.load(dir, folds=[...])` (adds the hourly labels and the electron part).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import dataset as dsm  # noqa: E402
from radem_fd import synthetic as syn  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.detection import threshold_detector  # noqa: E402
from radem_fd.preprocessing import robust_std  # noqa: E402

H = pd.Timedelta("1h")


def b1_recall(hours: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """B1 as in the injector study scripts/09 (24 h centred mean of gcr x_rel without sep_gcr hours, -3 %,
    >= 12 h; scripts/02 now uses the calibrated -3.5 %) on each FD window, for the comparison with that
    study: detected if a B1 onset is within ±24 h of the true onset."""
    rows = []
    ev = events[events["kind"] == "fd"].set_index("window_id")
    for wid, g in hours.groupby("window_id"):
        if wid not in ev.index:
            continue
        x = g.set_index("time")["gcr_xrel"].where(~g.set_index("time")["sep_gcr"])
        c = threshold_detector(x.rolling(24, center=True, min_periods=18).mean(), -0.03, 12)
        t = ev.loc[wid, "onset"]
        hit = len(c) > 0 and bool(((c["onset"] - t).abs() <= 24 * H).any())
        rows.append({"window_id": wid, "depth_gcr": ev.loc[wid, "depth_gcr"],
                     "depth_ch8": ev.loc[wid, "depth_ch8"], "detected": hit})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="fraction of config dataset.n_windows")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--gold", type=Path, default=None, help="CSV of gold-set events (column onset)")
    args = ap.parse_args()
    cfg = load_config()
    dc = cfg["dataset"]
    if args.scale != 1.0:
        dc["n_windows"] = max(8, int(round(dc["n_windows"] * args.scale)))
    out = args.out or path(cfg, "processed_dir") / dc["version"]
    t0 = time.time()
    h = pd.read_parquet(path(cfg, "psa_hourly"))
    quiet = h["in_scope"].astype(bool) & ~h["sep_flag"].astype(bool)
    sigma = robust_std(h["gcr_z"][quiet])
    ep_file = path(cfg, "tables_dir") / "injector_sep_episodes.csv"
    if ep_file.exists():
        episodes = pd.read_csv(ep_file, parse_dates=["start"])
    else:
        episodes = syn.sep_episodes(h)
        episodes.to_csv(ep_file, index=False)
    ref = cfg["channel_selection"]["reference_fds"]
    if cfg["synthetic"]["sep"].get("exclude_gold", True):
        episodes = syn.sep_pool(episodes, [pd.Timestamp(e["start"], tz="UTC") for e in ref], days=14)
    real = dsm.load_catalogues(dc["exclude_catalogues"], REPO_ROOT, ref)
    per = {src: f"{len(g)} ({'ignore labels only' if g['labels_only'].all() else 'hosts'})"
           for src, g in real.groupby("source") if not src.startswith("reference_")}
    print(f"sigma of gcr_z {sigma:.2f}; {len(episodes)} SEP episodes in the pool; {len(real)} real events: "
          f"{per}, {int(real['source'].str.startswith('reference_').sum())} reference FDs")
    blocks, starts, _ = dsm.prepare(h, cfg, real)
    print(blocks[["block", "fold", "usable_fd_h", "usable_neg_h", "sep_frac", "valid_frac"]].to_string(index=False))
    print("usable host hours per fold:", blocks.groupby("fold")["usable_h"].sum().round(0).to_dict())
    ds = dsm.build(h, cfg, episodes, real, sigma, verbose=True)
    files = dsm.save(ds, out, cfg)
    print(f"saved {len(files)} files in {out} ({time.time() - t0:.0f} s)")

    w, e, hs = ds["windows"], ds["events"], ds["hours"]
    lk = dc["labels"]
    lab = dsm.add_labels(hs, e, w, real_ignore_h=dc["real_ignore_h"], **lk)
    fold_h = hs["window_id"].map(w.set_index("window_id")["fold"])
    rows = []
    for fo, ws in w.groupby("fold"):
        es = e[e["window_id"].isin(ws["window_id"])]
        fd = es[es["kind"] == "fd"]
        m = fold_h == fo
        rows.append({"fold": fo, "windows": len(ws), **{f"n_{t}": int((ws["type"] == t).sum()) for t in dsm.TYPES},
                     "months": int(blocks["fold"].eq(fo).sum()), "months_used": int(ws["block"].nunique()),
                     "start_days": int(ws["vis_start"].dt.normalize().nunique()),
                     "visible_days": int(hs.loc[m, "time"].dt.normalize().nunique()),
                     "max_month_share": float(ws["block"].value_counts(normalize=True).max()),
                     "fd_events": len(es), "second_fd": int((es["kind"] == "fd2").sum()),
                     "fd_with_sep": float(ws.loc[ws["type"] == "fd", "has_sep"].mean()),
                     "depth_gcr_median": float(fd["depth_gcr"].median()),
                     "frac_below_2pc": float((fd["depth_gcr"] < lk["min_depth"]).mean()),
                     "slow_frac": float(fd["slow"].mean()), "hours": int(m.sum()),
                     "nan_gcr_frac": float(hs.loc[m, "gcr_counts"].isna().mean()),
                     "label_pos": int((lab[m] == 1).sum()), "label_ignore": int((lab[m] == -1).sum()),
                     "label_neg": int((lab[m] == 0).sum())})
    summ = pd.DataFrame(rows)
    print(summ.to_string(index=False))
    if args.check:
        r = b1_recall(hs, e)
        r["fold"] = r["window_id"].map(w.set_index("window_id")["fold"])
        for col in ("depth_ch8", "depth_gcr"):
            bins = pd.cut(r[col], [0, 0.02, 0.05, 0.14, 1])
            print(f"B1 recall on the FD windows by {col}:",
                  r.groupby(bins, observed=True)["detected"].agg(["mean", "size"]).round(2).to_dict("index"))
        above = r[r["depth_ch8"] > 0.05].groupby("fold")["detected"].mean()
        print("B1 recall above 5 % ch8 depth per fold:", above.round(2).to_dict())
        summ["b1_recall_above5pc_ch8"] = summ["fold"].map(above)
    if args.gold:
        g = pd.read_csv(args.gold, parse_dates=["onset"])
        ov = dsm.gold_overlap(w, g["onset"], days=14)
        print(f"windows within 14 d of a gold-set event: {ov['window_id'].nunique()} "
              f"(add the gold events to dataset.exclude_catalogues and regenerate if > 0)")
    f = path(cfg, "tables_dir") / f"dataset_{dc['version']}_summary.csv"
    summ.to_csv(f, index=False)
    print(f"saved {f}")


if __name__ == "__main__":
    main()
