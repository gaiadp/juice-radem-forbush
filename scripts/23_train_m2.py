"""Step 23: train M2 (1D CNN, src/radem_fd/m2.py, NOTES §7) by group k-fold on the month folds of the synthetic dataset.

For every held-out fold k: a network is trained on the 14-day windows of the other folds (all hours with a label,
`m2.edge_h` hours at both ends left out of the loss), then it scores every hour of the held-out windows. Scores are
written in the same format as M1 (scripts/16_train_m1.py), on the same anchor hours (72 h after the start of the
visible span ... 144 h before its end) and with the same `train` subsample (all positives, one negative every
`features.neg_stride_h` hours), so the average precision is comparable with M1's. With all folds trained, the
real series is scored too (cross-fitting: each hour by the model of the fold of its month; 14-day crops every
`m2.stride_h` hours, triangular weights) -> null_scores.parquet for scripts/20_m1_catalogue.py --detector M2.

Usage (from the repo root):
    python scripts/23_train_m2.py                          # all folds + real series
    python scripts/23_train_m2.py --folds 0 --epochs 2     # quick look (one fold, no real series)
    python scripts/23_train_m2.py --score-only             # only the real series, with the saved models
    python scripts/23_train_m2.py --eval-saved             # no training: held-out scores, metrics and real series
                                                           # of the saved models (when only models/ is available)
Input : <processed_dir>/<dataset.version>/ (scripts/10_build_dataset.py), data/interim/radem_psa_hourly.parquet
Output: <processed_dir>/<dataset.version>/m2/<m2.version>/scores-fold-<k>.parquet (window_id, fold, type, time,
        label, train, ev_depth_gcr, score), null_scores.parquet (time, block, fold, near_real, score),
        config_used.yaml; <models_dir>/<m2.version>/fold-<k>.pt; results/tables/m2_cv_metrics_<m2.version>.csv
Next: python scripts/20_m1_catalogue.py --detector M2 --far 0.5 1, then scripts 05, 19, 21.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from radem_fd import dataset as dsm  # noqa: E402
from radem_fd import m2  # noqa: E402
from radem_fd import models as mdl  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.features import quiet_refs  # noqa: E402

H = pd.Timedelta("1h")


def fold_arrays(ds_dir: Path, k: int, refs: dict, clip: float) -> dict:
    """Inputs (N, C, T), labels (N, T), depth of the positive hours (N, T) and meta of the windows of fold k."""
    used = yaml.safe_load((ds_dir / "config_used.yaml").read_text(encoding="utf-8"))["dataset"]
    lab = {"pos_h": 6, "min_depth": 0.02, **used.get("labels", {})}
    hours, windows, events = dsm.load(ds_dir, folds=[k])
    w = windows.set_index("window_id").sort_index()
    span = int(round(((w["vis_end"] - w["vis_start"]) / H).max()))
    by = dict(tuple(hours.groupby("window_id", sort=False)))
    X = np.zeros((len(w), len(m2.CHANNELS), span), dtype=np.float32)
    Y = np.full((len(w), span), -1, dtype=np.int8)
    D = np.full((len(w), span), np.nan, dtype=np.float32)
    rel = np.arange(span)
    ev = events.groupby("window_id")
    for i, (wid, r) in enumerate(w.iterrows()):
        grid = pd.date_range(r["vis_start"], periods=span, freq="1h")
        g = by[wid].set_index("time").reindex(grid)
        X[i] = m2.crop_inputs(g, refs, clip)
        Y[i] = g["label"].fillna(-1).to_numpy(dtype=np.int8)
        if wid in ev.groups:
            for _, e in ev.get_group(wid).iterrows():
                if e["depth_gcr"] >= lab["min_depth"]:
                    near = np.abs(rel - (e["onset"] - r["vis_start"]) / H) <= lab["pos_h"]
                    D[i, near] = np.fmax(D[i, near], e["depth_gcr"])
    return {"X": X, "Y": Y, "D": D, "window_id": w.index.to_numpy(), "type": w["type"].to_numpy(),
            "vis_start": pd.DatetimeIndex(w["vis_start"]), "span": span}


def metrics(y: np.ndarray, s: np.ndarray, depth: np.ndarray) -> dict:
    """Held-out metrics on the anchor hours: average precision (all, and with only the FDs deeper than 5 %),
    ROC AUC and share of positives.

    Args:
        y: labels (1 = positive, 0 = negative); s: scores; depth: gcr depth of the FD of the positive hours.
    Returns:
        Dict ap, ap_depth_ge_5pct, roc_auc, pos_frac.
    """
    from sklearn.metrics import roc_auc_score
    pos = y == 1
    deep = ~pos | (np.nan_to_num(depth) >= 0.05)
    return {"ap": mdl.average_precision(pos, s), "ap_depth_ge_5pct": mdl.average_precision(pos[deep], s[deep]),
            "roc_auc": float(roc_auc_score(pos, s)), "pos_frac": float(pos.mean())}


def parse_args():
    """Command-line options: held-out folds, epochs, output version, real series, stride of the real crops."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="held-out folds (default: all)")
    ap.add_argument("--epochs", type=int, default=None, help="instead of config m2.epochs")
    ap.add_argument("--m2-version", default=None, help="output name instead of config m2.version")
    ap.add_argument("--no-real", action="store_true", help="do not score the real series")
    ap.add_argument("--score-only", action="store_true",
                    help="no training: score the real series with the saved models of every fold")
    ap.add_argument("--eval-saved", action="store_true",
                    help="no training: held-out scores and metrics of the saved models, then the real series")
    ap.add_argument("--stride-h", type=int, default=None, help="instead of config m2.stride_h (real series)")
    return ap.parse_args()


def m2_config(cfg: dict, args) -> dict:
    """Config `m2` with the command-line overrides (epochs, output version, stride of the real crops)."""
    mc = cfg["m2"]
    if args.epochs:
        mc["epochs"] = args.epochs
    if args.m2_version:
        mc["version"] = args.m2_version
    if args.stride_h:
        mc["stride_h"] = args.stride_h
    return mc


def anchor_masks(span: int, fc: dict):
    """Positions in a window: `zone` = anchor hours (pre_h after the start ... post_h before the end, as M1) and
    `sub` = the anchors of the M1 `train` subsample (one negative every neg_stride_h hours), so that the average
    precision of M2 is computed on the same hours as M1's. Returns rel (0 ... span - 1), zone, sub."""
    rel = np.arange(span)
    zone = (rel >= fc["pre_h"]) & (rel <= span - fc["post_h"])
    sub = zone & ((rel - fc["pre_h"]) % fc["neg_stride_h"] == 0)
    return rel, zone, sub


def held_out_scores(d: dict, p: np.ndarray, k: int, rel, zone, sub) -> pd.DataFrame:
    """Scores of the held-out windows of fold k on their anchor hours, in the format of the M1 scores.

    Args:
        d: arrays of fold k (`fold_arrays`); p: network scores (windows x hours); k: fold.
        rel, zone, sub: `anchor_masks`.
    Returns:
        One row per window and anchor hour: window_id, fold, type, time, label, train, ev_depth_gcr, score.
    """
    lab = d["Y"][:, zone]
    keep = (lab == 1) | ((lab == 0) & sub[zone][None, :])
    sc = pd.DataFrame({
        "window_id": np.repeat(d["window_id"], zone.sum()), "fold": k, "type": np.repeat(d["type"], zone.sum()),
        "time": (d["vis_start"].tz_convert(None).to_numpy()[:, None]
                 + pd.to_timedelta(rel[zone], unit="h").to_numpy()[None, :]).ravel(),
        "label": lab.ravel(), "train": keep.ravel(), "ev_depth_gcr": d["D"][:, zone].ravel(),
        "score": p[:, zone].ravel().astype("float32")})
    sc["time"] = pd.to_datetime(sc["time"], utc=True)
    return sc


def train_fold(k: int, data: dict, n_folds: int, cfg: dict, masks, out: Path, m_dir: Path):
    """Train on the windows of the other folds, save the model, score the held-out windows
    (scores-fold-<k>.parquet) and compute the train vs held-out metrics (a gap = overfitting).

    Returns:
        The trained model and its row of m2_cv_metrics_<m2.version>.csv.
    """
    mc = cfg["m2"]
    tr = [j for j in range(n_folds) if j != k]
    X = np.concatenate([data[j]["X"] for j in tr])
    Y = np.concatenate([data[j]["Y"] for j in tr])
    W = m2.loss_weights(Y, mc["edge_h"])
    print(f"fold {k}: training on {len(X)} windows of folds {tr}")
    model = m2.train(X, Y, W, cfg, seed=mc["seed"] + k)
    torch.save(model.state_dict(), m_dir / f"fold-{k}.pt")
    return model, evaluate_fold(model, k, data, n_folds, masks, out)


def evaluate_fold(model, k: int, data: dict, n_folds: int, masks, out: Path) -> dict:
    """Score the held-out windows of fold k (scores-fold-<k>.parquet) and compute the train vs held-out metrics
    (a gap = overfitting). Used after training and, with --eval-saved, on the saved models: the held-out scores are
    not versioned, the models are.

    Returns:
        The row of m2_cv_metrics_<m2.version>.csv.
    """
    rel, zone, sub = masks
    tr = [j for j in range(n_folds) if j != k]
    X = np.concatenate([data[j]["X"] for j in tr])
    Y = np.concatenate([data[j]["Y"] for j in tr])
    d = data[k]
    sc = held_out_scores(d, m2.predict(model, d["X"]), k, rel, zone, sub)
    sc.to_parquet(out / f"scores-fold-{k}.parquet", index=False)
    v = sc[sc["train"] & (sc["label"] >= 0)]
    m_va = metrics(v["label"].to_numpy(), v["score"].to_numpy(), v["ev_depth_gcr"].to_numpy())
    # training AP on the same kind of anchors (labelled hours of the zone, M1 subsample of the negatives)
    ptr = m2.predict(model, X)
    ltr = Y[:, zone]
    ktr = ((ltr == 1) | ((ltr == 0) & sub[zone][None, :])).ravel()
    ap_tr = mdl.average_precision(ltr.ravel()[ktr] == 1, ptr[:, zone].ravel()[ktr])
    row = {"fold": k, "n_val_windows": len(d["X"]), "pos_frac_val": m_va["pos_frac"], "ap_train": ap_tr,
           "ap_val": m_va["ap"], "ap_val_depth_ge_5pct": m_va["ap_depth_ge_5pct"], "roc_auc_val": m_va["roc_auc"]}
    return row


def load_missing_models(models: dict, n_folds: int, cfg: dict, m_dir: Path):
    """Add to `models` the saved model of every fold not trained in this run (fold-<k>.pt, if it exists)."""
    for k in range(n_folds):
        f = m_dir / f"fold-{k}.pt"
        if k not in models and f.exists():
            mdl_k = m2.build(cfg)
            mdl_k.load_state_dict(torch.load(f, weights_only=True))
            models[k] = mdl_k


def score_real(models: dict, n_folds: int, h: pd.DataFrame, refs: dict, span: int, cfg: dict,
               ds_dir: Path) -> pd.DataFrame:
    """Cross-fitted scores of the real series on the null hours: each hour is scored by the model of the fold of
    its month (that model never saw the month), from 14-day crops every m2.stride_h hours (`m2.score_series`).

    Returns:
        The null hours (time, block, fold, near_real) with their score.
    """
    mc, fc = cfg["m2"], cfg["features"]
    idx = pd.date_range(h.index.min(), h.index.max(), freq="1h")
    hh = h.reindex(idx)
    hh["elec_counts"] = dsm.electron_counts(hh)
    s = m2.score_series(models, hh, refs, span, mc["stride_h"], mc["clip"],
                        zone=(fc["pre_h"], span - fc["post_h"]))
    null = pd.read_parquet(ds_dir / "null.parquet", columns=["time", "block", "fold", "near_real"])
    null["time"] = pd.to_datetime(null["time"], utc=True)
    pos = idx.get_indexer(null["time"])
    score = np.full(len(null), np.nan, dtype=np.float32)
    for k in range(n_folds):
        m = (null["fold"].to_numpy() == k) & (pos >= 0)
        score[m] = s[k][pos[m]]
    null["score"] = score
    return null


def main():
    """Train M2 on every held-out fold, score the real series; write the scores, the models and the metrics."""
    args = parse_args()
    cfg = load_config()
    mc = m2_config(cfg, args)
    ds_dir = path(cfg, "processed_dir") / cfg["dataset"]["version"]
    out = ds_dir / "m2" / mc["version"]
    out.mkdir(parents=True, exist_ok=True)
    m_dir = path(cfg, "models_dir") / mc["version"]
    m_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    h = pd.read_parquet(path(cfg, "psa_hourly"))
    refs = quiet_refs(h)
    n_folds = int(pd.read_parquet(ds_dir / "blocks.parquet")["fold"].max()) + 1
    data = {}
    for k in ([] if args.score_only and not args.eval_saved else range(n_folds)):
        data[k] = fold_arrays(ds_dir, k, refs, mc["clip"])
        print(f"fold {k}: {len(data[k]['X'])} windows of {data[k]['span']} h  [{time.time() - t0:.0f} s]")
    span = data[0]["span"] if data else int(round(cfg["dataset"]["visible_d"] * 24))
    fc = cfg["features"]
    masks = anchor_masks(span, fc)
    n_par = sum(p.numel() for p in m2.build(cfg).parameters())
    print(f"M2 {mc['version']}: {n_par} parameters, receptive field {m2.receptive_field(mc['kernel'], mc['dilations'])} h, "
          f"{mc['epochs']} epochs, {len(m2.CHANNELS)} input channels")

    no_training = args.score_only or args.eval_saved
    folds = [] if no_training else (args.folds if args.folds is not None else list(range(n_folds)))
    models, rows = {}, []
    if args.eval_saved:
        load_missing_models(models, n_folds, cfg, m_dir)
        folds = sorted(models)
    for k in folds:
        if args.eval_saved:
            row = evaluate_fold(models[k], k, data, n_folds, masks, out)
        else:
            models[k], row = train_fold(k, data, n_folds, cfg, masks, out, m_dir)
        rows.append(row)
        print(f"fold {k}: AP train {row['ap_train']:.3f}, AP held-out {row['ap_val']:.3f} (base rate "
              f"{row['pos_frac_val']:.3f}; depth >= 5 %: {row['ap_val_depth_ge_5pct']:.3f}), ROC AUC "
              f"{row['roc_auc_val']:.3f}  [{time.time() - t0:.0f} s]")

    met = pd.DataFrame(rows)
    if not args.no_real:
        load_missing_models(models, n_folds, cfg, m_dir)
        if len(models) < n_folds:
            print(f"real series not scored: models of folds {sorted(set(range(n_folds)) - set(models))} missing")
        else:
            null = score_real(models, n_folds, h, refs, span, cfg, ds_dir)
            null.to_parquet(out / "null_scores.parquet", index=False)
            far = null[~null["near_real"].astype(bool)]
            p99 = far.groupby("fold")["score"].quantile(0.99)
            if len(met):
                met["null_score_p99"] = met["fold"].map(p99)
            print(f"real series: {len(null)} hours scored (cross-fitted, crops every {mc['stride_h']} h)  "
                  f"[{time.time() - t0:.0f} s]")

    if no_training and (out / "config_used.yaml").exists():
        used = yaml.safe_load((out / "config_used.yaml").read_text(encoding="utf-8"))
        used["m2"]["stride_h"] = mc["stride_h"]
        mc = used["m2"]
    (out / "config_used.yaml").write_text(yaml.safe_dump({"m2": mc, "dataset": cfg["dataset"]["version"]},
                                                         sort_keys=False), encoding="utf-8")
    tab = path(cfg, "tables_dir")
    tab.mkdir(parents=True, exist_ok=True)
    if len(met):
        met.to_csv(tab / f"m2_cv_metrics_{mc['version']}.csv", index=False, float_format="%.4f")
        pd.set_option("display.width", 200)
        print("\n" + met.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\n-> {out}\n-> {m_dir}\nNext: python scripts/20_m1_catalogue.py --detector M2 --far 0.5 1  "
          f"[{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
