"""Step 33: recall of the rules B0, B1, B2 on the synthetic FDs of the dataset windows, the same windows on which M1,
LR and M2 are evaluated (held-out folds), at the thresholds of their catalogues (NOTES §8 "Same synthetic FDs").

The summary table (script 21) took the synthetic recall of B0 / B1 / B2 from the 600 injections of scripts/11 and that of
M1 / LR / M2 from the held-out windows of the dataset builder: two sets, comparable only in trend. Here the rules
run on the 14-day windows of `dataset.version` (`calibration.window_onsets`: B1 on the window's x_rel, B2 on its
counts, B0 on 16 days of real data before the window + the window) and are scored as M1 in scripts/21:
- an FD (kind fd, in the visible span) is detected when an onset falls in [onset - 48 h, onset + 72 h];
- chance = the same test around one random anchor hour of each plain window (no injection), anchor drawn among the
  anchor hours of M1 (72 h after the window start ... 144 h before its end), seed `gold.seed`;
- recall corrected for chance by depth bin (depth_gcr of the injected FD), as script 21.
The rules have no training, so every window counts (all the folds are held-out for them).

Usage (from the repo root), after scripts/10_build_dataset.py and 02b (B0 uses the real hourly table):
    python scripts/33_heldout_rules.py                       # B0, B1, B2 on every window (~15-20 min)
    python scripts/33_heldout_rules.py --folds 0 --max-windows 300        # quick look
Input : <processed_dir>/<dataset.version>/ (hours, windows, events), data/interim/radem_psa_hourly.parquet
Output: results/tables/heldout_rules_hits.csv    one row per detector and FD (or plain-window anchor): detected,
                                                 onset error (h) of the nearest onset in the matching range
        results/tables/heldout_rules_recall.csv  one row per detector: threshold, chance, recall corrected for chance
                                                 per depth bin (columns as summary_comparison.csv), onset error of the
                                                 detected FDs deeper than 2 % (median, quartiles)
Then scripts/21_summary_table.py uses these rows for B0 / B1 / B2 (falling back to scripts/11 when missing).
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import calibration as cal  # noqa: E402
from radem_fd import dataset as dsm  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402

H = pd.Timedelta("1h")
BINS = [(0.02, 0.03), (0.03, 0.05), (0.05, 0.08), (0.05, 1.0)]       # as scripts/21_summary_table.py
DETECTORS = {"B0": "B0 ch8", "B1": "B1 gcr", "B2": "B2 gcr"}           # catalogue detectors of calibration.DETECTORS


def bin_name(lo, hi):
    """Column of the recall in the depth bin (lo, hi] (hi >= 1: above lo), as in summary_comparison.csv."""
    return f"syn_recall_{lo * 100:g}-{hi * 100:g}%" if hi < 1 else f"syn_recall_>{lo * 100:g}%"


def thresholds(cfg: dict) -> dict:
    """Threshold of each catalogue: B0 config b0.threshold, B1 / B2 config detection (0.5 false alarms per month)."""
    return {"B0": float(cfg["b0"]["threshold"]), "B1": float(cfg["detection"]["b1"]["gcr"]),
            "B2": float(cfg["detection"]["b2"]["gcr"])}


def plain_anchors(windows: pd.DataFrame, fc: dict, seed: int) -> dict:
    """One random anchor hour per plain window, among the M1 anchor hours (pre_h after the start ... post_h before
    the end), windows in window_id order (the draw of scripts/21 for M1)."""
    rng = np.random.default_rng(seed)
    out = {}
    for _, w in windows[windows["type"] == "plain"].sort_values("window_id").iterrows():
        span = int(round((w["vis_end"] - w["vis_start"]) / H))
        n = span - fc["post_h"] - fc["pre_h"] + 1
        out[int(w["window_id"])] = w["vis_start"] + (fc["pre_h"] + int(rng.integers(n))) * H
    return out


def window_rows(wid, wh, wrow, fds, anchor, dets, thr, cfg, real):
    """Detections of every detector in one window: one row per FD of the window (or per plain-window anchor)."""
    rows = []
    hist = real.loc[wrow["vis_start"] - pd.Timedelta(days=16):wrow["vis_start"]] if "B0" in dets else None
    for d in dets:
        on = cal.window_onsets(cal_detector(d), wh, thr[d], cfg, history=hist)
        targets = ([(t, dep) for t, dep in zip(fds["onset"], fds["depth_gcr"])] if wrow["type"] == "fd"
                   else [(anchor, np.nan)])
        for t, dep in targets:
            ok, err = cal.hit(on, t)
            rows.append({"detector": d, "window_id": wid, "fold": int(wrow["fold"]), "type": wrow["type"],
                         "t": t, "depth_gcr": dep, "detected": ok, "err_h": err})
    return rows


def cal_detector(name: str):
    """The calibration.Detector of a catalogue (B0 / B1 / B2)."""
    return next(d for d in cal.DETECTORS if d.name == DETECTORS[name])


def run_fold(k, ds_dir, dets, thr, cfg, real, anchors, max_windows, t0):
    """Detections on the fd and plain windows of fold k."""
    hours, windows, events = dsm.load(ds_dir, folds=[k], labels=False)
    windows = windows[windows["type"].isin(["fd", "plain"])].sort_values("window_id")
    if max_windows:                                    # quick look: the first windows of each type
        windows = windows.groupby("type", group_keys=False).head(max_windows)
    hours["time"] = pd.to_datetime(hours["time"], utc=True)
    by = dict(tuple(hours[hours["window_id"].isin(windows["window_id"])].groupby("window_id")))
    ev = events[(events["kind"] == "fd") & events["in_visible"].astype(bool)].copy()
    ev["onset"] = pd.to_datetime(ev["onset"], utc=True)
    evw = dict(tuple(ev.groupby("window_id")))
    rows = []
    for i, (_, w) in enumerate(windows.iterrows()):
        wid = int(w["window_id"])
        wh = by[wid].set_index("time").sort_index()
        rows += window_rows(wid, wh, w, evw.get(wid, ev.iloc[:0]), anchors.get(wid), dets, thr, cfg, real)
        if (i + 1) % 500 == 0:
            print(f"  fold {k}: {i + 1}/{len(windows)} windows  [{time.time() - t0:.0f} s]")
    return rows


def summary(hits: pd.DataFrame, thr: dict) -> pd.DataFrame:
    """Per detector: chance on the plain windows, recall corrected for chance per depth bin, onset error."""
    rows = []
    for d, g in hits.groupby("detector"):
        p0 = float(g.loc[g["type"] == "plain", "detected"].mean())
        fd = g[g["type"] == "fd"]
        r = {"detector": d, "threshold": thr[d], "n_fd": len(fd), "n_plain": int((g["type"] == "plain").sum()),
             "chance": p0}
        for lo, hi in BINS:
            m = (fd["depth_gcr"] > lo) & (fd["depth_gcr"] <= hi)
            p = float(fd.loc[m, "detected"].mean()) if m.any() else np.nan
            r[bin_name(lo, hi).replace("syn_recall", "n")] = int(m.sum())
            r[bin_name(lo, hi).replace("syn_recall", "raw_recall")] = p
            r[bin_name(lo, hi)] = cal.corrected_recall(p, p0) if m.any() else np.nan
        e = fd.loc[fd["detected"] & (fd["depth_gcr"] > 0.02), "err_h"]
        r.update({"onset_err_median_h": e.median(), "onset_err_q25_h": e.quantile(0.25),
                  "onset_err_q75_h": e.quantile(0.75)})
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    """Rules on the dataset windows -> per-FD hits and the recall table."""
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--detectors", nargs="+", default=list(DETECTORS), choices=list(DETECTORS))
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--max-windows", type=int, default=None, help="per fold and window type (quick look)")
    args = ap.parse_args()
    ds_dir = path(cfg, "processed_dir") / cfg["dataset"]["version"]
    allw = pd.read_parquet(ds_dir / "windows.parquet")
    folds = args.folds if args.folds is not None else sorted(int(k) for k in allw["fold"].unique())
    thr = thresholds(cfg)
    real = pd.read_parquet(path(cfg, "psa_hourly"), columns=["ch8_counts", "n_valid_ch"])
    anchors = plain_anchors(allw, cfg["features"], cfg["gold"]["seed"])
    t0, rows = time.time(), []
    for k in folds:
        rows += run_fold(k, ds_dir, args.detectors, thr, cfg, real, anchors, args.max_windows, t0)
        print(f"fold {k} done  [{time.time() - t0:.0f} s]")
    hits = pd.DataFrame(rows)
    tab = path(cfg, "tables_dir")
    # 4 decimals: depths rounded to 0.01 would move FDs across the bin edges when the table is read back
    hits.to_csv(tab / "heldout_rules_hits.csv", index=False, float_format="%.4f")
    s = summary(hits, thr)
    s.to_csv(tab / "heldout_rules_recall.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    show = ["detector", "threshold", "n_fd", "chance"] + [bin_name(*b) for b in BINS] + ["onset_err_median_h"]
    print("\n" + s[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n-> {tab / 'heldout_rules_hits.csv'}\n-> {tab / 'heldout_rules_recall.csv'}  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
