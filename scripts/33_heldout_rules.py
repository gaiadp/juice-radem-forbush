"""Step 33: recall of the rules B0, B1, B2 on the synthetic FDs of the dataset windows, the same windows on which M1,
LR and M2 are evaluated (held-out folds), at the thresholds of their catalogues.

The summary table (script 21) took the synthetic recall of B0 / B1 / B2 from the 600 injections of scripts/11 and that of
M1 / LR / M2 from the held-out windows of the dataset builder: two sets, comparable only in trend. Here the rules
run on the 14-day windows of `dataset.version` (`calibration.window_onsets`: B1 on the window's x_rel, B2 on its
counts, B0 on 16 days of real data before the window + the window) and are scored as M1 in scripts/21:
- an FD (kind fd, in the visible span) is detected when an onset falls in [onset - 48 h, onset + 72 h];
- chance = the same test around one random anchor hour of each plain window (no injection), anchor drawn among the
  anchor hours of M1 (72 h after the window start ... 144 h before its end), seed `gold.seed`;
- recall corrected for chance by depth bin (depth_gcr of the injected FD), as script 21.
The rules have no training, so every window counts (all the folds are held-out for them).

Paired comparison with M1 on the same FDs: M1 detects an FD when one of its held-out hours is scored above the
threshold of its catalogue (default: 0.5 false alarms per month) in the same range, as in scripts/21. Per rule and
depth bin: FDs found by both, by M1 only, by the rule only, by neither, and the exact McNemar test on the FDs found by
one of the two only. The raw hits are compared (each detector also finds some FDs by chance, at its own rate). The
median fall time of the injected FDs in each group shows which shapes one of the two misses. The plain windows are
quieter than the FD windows, so their chance rate is a lower bound: the recall of both is also corrected with a
conservative chance rate, their hit rate on the injected FDs at most 1 % deep (too shallow to be found), with a
bootstrap interval of the gain of M1 (config gold.bootstrap, gold.seed).

Usage (from the repo root), after scripts/10_build_dataset.py and 02b (B0 uses the real hourly table), and for the
paired comparison after scripts/16 and 20 (M1 catalogue):
    python scripts/33_heldout_rules.py                       # B0, B1, B2 on every window (~4.5 min)
    python scripts/33_heldout_rules.py --folds 0 --max-windows 300        # quick look
    python scripts/33_heldout_rules.py --paired-only         # only the comparison with M1, from heldout_rules_hits.csv
Input : <processed_dir>/<dataset.version>/ (hours, windows, events), data/interim/radem_psa_hourly.parquet;
        the M1 catalogue (--model-catalogue, its columns `threshold` and `source`) and the held-out scores of its run
Output: results/tables/heldout_rules_hits.csv    one row per detector and FD (or plain-window anchor): detected,
                                                 onset error (h) of the nearest onset in the matching range
        results/tables/heldout_rules_recall.csv  one row per detector: threshold, chance, recall corrected for chance
                                                 per depth bin (columns as summary_comparison.csv), onset error of the
                                                 detected FDs deeper than 2 % (median, quartiles)
        results/tables/heldout_paired.csv        one row per rule and depth bin: paired counts with M1, McNemar
                                                 p-value, raw recall of both, median fall time of each group,
                                                 recall with the conservative chance rate and the gain of M1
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
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.evaluation import load_heldout, paired_counts, synthetic_onset_errors  # noqa: E402

H = pd.Timedelta("1h")
BINS = [(0.02, 0.03), (0.03, 0.05), (0.05, 0.08), (0.05, 1.0)]       # as scripts/21_summary_table.py
DETECTORS = {"B0": "B0 ch8", "B1": "B1 gcr", "B2": "B2 gcr"}           # catalogue detectors of calibration.DETECTORS
# paired comparison: the last bin is above 8 %, not above 5 %, to separate the deep FDs that M1 misses
PAIRED_BINS = [(0.02, 0.03), (0.03, 0.05), (0.05, 0.08), (0.08, 1.0)]
SHALLOW = 0.01      # FDs at most this deep cannot be found: their hit rate is a conservative chance rate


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


def hour_key(times) -> np.ndarray:
    """Whole hours since 1970 of UTC times: a join key that does not depend on the datetime resolution."""
    return ((pd.to_datetime(times, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")) / H).round().astype("int64")


def model_hits(catalogue: Path) -> pd.DataFrame | None:
    """Per-FD hits of a score-series detector (M1) on its held-out windows, at the threshold of its catalogue.

    Args:
        catalogue: candidates file of scripts/20 (columns `threshold` and `source` = folder of the run).
    Returns:
        window_id, key (onset hour), depth_gcr, fall_h, detected; None if the catalogue or the scores are missing.
    """
    if not catalogue.exists():
        return None
    c = pd.read_csv(catalogue)
    data = load_heldout(REPO_ROOT / str(c["source"].iloc[0])) if len(c) and "source" in c else None
    if data is None:
        return None
    scores, events = data
    m = synthetic_onset_errors(scores, events, float(c["threshold"].iloc[0]), min_depth=0.0)
    ev = events[events["kind"] == "fd"].assign(key=lambda e: hour_key(e["onset"]))[["window_id", "key", "fall_h"]]
    return m.assign(key=hour_key(m["onset"])).merge(ev, on=["window_id", "key"], how="left")


def conservative_gain(a, b, a_sh, b_sh, n_boot: int, rng) -> dict:
    """Recall of model (a) and rule (b) corrected with a conservative chance rate: their hit rate on the injected FDs
    at most SHALLOW deep, too shallow to be found (the plain windows are quieter than the FD windows, so their chance
    rate is a lower bound). Bootstrap over the FDs of the bin and over the shallow FDs, independently.

    Args:
        a, b: hits of model and rule on the FDs of one depth bin; a_sh, b_sh: their hits on the shallow FDs.
        n_boot: bootstrap resamples; rng: numpy Generator.
    Returns:
        chance_shallow_model / _rule, recall_cons_model / _rule, gain_cons (model - rule) and its 95 % interval.
    """
    def gain(i, k):
        """Corrected recall of model and rule on the FDs i of the bin and k of the shallow set."""
        ca, cb = a_sh[k].mean(), b_sh[k].mean()
        return cal.corrected_recall(a[i].mean(), ca), cal.corrected_recall(b[i].mean(), cb), ca, cb

    if not (len(a) and len(a_sh)):
        return {}
    ra, rb, ca, cb = gain(np.arange(len(a)), np.arange(len(a_sh)))
    boot = [np.subtract(*gain(rng.integers(len(a), size=len(a)), rng.integers(len(a_sh), size=len(a_sh)))[:2])
            for _ in range(n_boot)]
    return {"chance_shallow_model": ca, "chance_shallow_rule": cb, "recall_cons_model": ra, "recall_cons_rule": rb,
            "gain_cons": ra - rb, "gain_cons_lo": np.quantile(boot, 0.025), "gain_cons_hi": np.quantile(boot, 0.975)}


def bin_row(s: pd.DataFrame, sh: pd.DataFrame, n_boot: int, rng) -> dict:
    """Paired counts, McNemar p-value, raw recall, fall times and conservative gain on the FDs `s` of one depth bin
    (`sh`: the shallow FDs, for the conservative chance rate)."""
    a, b = s["detected_model"].to_numpy(dtype=bool), s["detected_rule"].to_numpy(dtype=bool)
    pc = paired_counts(a, b)
    return {"n_fd": len(s), "both": pc["both"], "model_only": pc["only_a"], "rule_only": pc["only_b"],
            "neither": pc["neither"], "p_mcnemar": pc["p_mcnemar"],
            "raw_recall_model": a.mean() if len(s) else np.nan, "raw_recall_rule": b.mean() if len(s) else np.nan,
            "fall_h_median_both": s.loc[a & b, "fall_h"].median(),
            "fall_h_median_model_only": s.loc[a & ~b, "fall_h"].median(),
            "fall_h_median_rule_only": s.loc[~a & b, "fall_h"].median(), "n_shallow": len(sh),
            **conservative_gain(a, b, sh["detected_model"].to_numpy(dtype=bool),
                                sh["detected_rule"].to_numpy(dtype=bool), n_boot, rng)}


def paired_table(hits: pd.DataFrame, model: pd.DataFrame, model_name: str, n_boot: int, seed: int) -> pd.DataFrame:
    """Per rule and depth bin: the FDs found by both, by the model only, by the rule only, McNemar p-value, raw
    recall of both, the median fall time (hours) of each group and the gain of the model with a conservative chance
    rate (`conservative_gain`).

    Args:
        hits: heldout_rules_hits rows (detector, window_id, type, t, detected); model: `model_hits`.
        model_name: name written in the table; n_boot, seed: bootstrap of the conservative gain.
    Returns:
        One row per rule and depth bin (bins of PAIRED_BINS, on the depth of the injected FD).
    """
    fd = hits[hits["type"] == "fd"].assign(key=lambda h: hour_key(h["t"]))
    rng = np.random.default_rng(seed)
    rows = []
    for d, g in fd.groupby("detector"):
        j = g[["window_id", "key", "detected"]].merge(model, on=["window_id", "key"], suffixes=("_rule", "_model"))
        sh = j[j["depth_gcr"] <= SHALLOW]
        for lo, hi in PAIRED_BINS:
            s = j[(j["depth_gcr"] > lo) & (j["depth_gcr"] <= hi)]
            rows.append({"model": model_name, "rule": d,
                         "depth_bin": f"{lo * 100:g}-{hi * 100:g}%" if hi < 1 else f">{lo * 100:g}%",
                         **bin_row(s, sh, n_boot, rng)})
    return pd.DataFrame(rows)


def paired_step(hits: pd.DataFrame, catalogue: Path, tab: Path, gc: dict) -> None:
    """Paired comparison of every rule with the model of `catalogue` -> heldout_paired.csv (skipped, with a message,
    if the catalogue or the held-out scores of its run are missing); bootstrap settings from config `gold`."""
    model = model_hits(catalogue)
    if model is None:
        print(f"no paired comparison: {catalogue} or the held-out scores of its run are missing (scripts/16, 20)")
        return
    name = catalogue.stem.replace("candidates_", "")
    p = paired_table(hits, model, name, gc["bootstrap"], gc["seed"])
    p.to_csv(tab / "heldout_paired.csv", index=False, float_format="%.4g")
    show = ["rule", "depth_bin", "n_fd", "both", "model_only", "rule_only", "p_mcnemar", "fall_h_median_both",
            "fall_h_median_rule_only", "recall_cons_model", "recall_cons_rule", "gain_cons", "gain_cons_lo",
            "gain_cons_hi"]
    print(f"\npaired with {name}:\n" + p[show].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    print(f"-> {tab / 'heldout_paired.csv'}")


def run_rules(args, cfg, tab, t0) -> pd.DataFrame:
    """Rules on the dataset windows of the requested folds -> heldout_rules_hits.csv and heldout_rules_recall.csv."""
    ds_dir = path(cfg, "processed_dir") / cfg["dataset"]["version"]
    allw = pd.read_parquet(ds_dir / "windows.parquet")
    folds = args.folds if args.folds is not None else sorted(int(k) for k in allw["fold"].unique())
    thr = thresholds(cfg)
    real = pd.read_parquet(path(cfg, "psa_hourly"), columns=["ch8_counts", "n_valid_ch"])
    anchors = plain_anchors(allw, cfg["features"], cfg["gold"]["seed"])
    rows = []
    for k in folds:
        rows += run_fold(k, ds_dir, args.detectors, thr, cfg, real, anchors, args.max_windows, t0)
        print(f"fold {k} done  [{time.time() - t0:.0f} s]")
    hits = pd.DataFrame(rows)
    # 4 decimals: depths rounded to 0.01 would move FDs across the bin edges when the table is read back
    hits.to_csv(tab / "heldout_rules_hits.csv", index=False, float_format="%.4f")
    s = summary(hits, thr)
    s.to_csv(tab / "heldout_rules_recall.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    show = ["detector", "threshold", "n_fd", "chance"] + [bin_name(*b) for b in BINS] + ["onset_err_median_h"]
    print("\n" + s[show].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n-> {tab / 'heldout_rules_hits.csv'}\n-> {tab / 'heldout_rules_recall.csv'}  [{time.time() - t0:.0f} s]")
    return hits


def main():
    """Rules on the dataset windows -> per-FD hits and the recall table; paired comparison with M1."""
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--detectors", nargs="+", default=list(DETECTORS), choices=list(DETECTORS))
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    ap.add_argument("--max-windows", type=int, default=None, help="per fold and window type (quick look)")
    ap.add_argument("--model-catalogue", type=Path, default=None,
                    help="catalogue of the model compared with the rules (default: M1 of config m1.version at 0.5 "
                         "false alarms per month)")
    ap.add_argument("--paired-only", action="store_true",
                    help="only the paired comparison, from an existing heldout_rules_hits.csv")
    args = ap.parse_args()
    tab = path(cfg, "tables_dir")
    t0 = time.time()
    if args.paired_only:
        hits = pd.read_csv(tab / "heldout_rules_hits.csv")
    else:
        hits = run_rules(args, cfg, tab, t0)
    cat = args.model_catalogue or tab / f"candidates_M1_{cfg['m1']['version']}_far0.5.csv"
    paired_step(hits, cat if cat.is_absolute() else REPO_ROOT / cat, tab, cfg["gold"])


if __name__ == "__main__":
    main()
