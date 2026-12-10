"""Step 16: train M1 (NOTES §7, §7.1) by group k-fold on the month folds of the synthetic dataset.

For every fold k: HistGradientBoosting trained on the training anchors of the other folds (all positives,
one negative every 3 h, no ignore anchors), then scores at every hour of the held-out windows and of the
held-out null data (real hours) -> out-of-fold score series for the peak picking, the threshold at a fixed
false-alarm rate and the recall vs depth (common evaluation, NOTES §7.4). Also: average precision on the
training and held-out anchors, and permutation importance per feature and per family on the held-out anchors.

Usage (from the repo root):
    python scripts/16_train_m1.py                   # all folds
    python scripts/16_train_m1.py --folds 0         # one fold (quick look)
    python scripts/16_train_m1.py --no-importance   # skip the permutation importance (faster)
    python scripts/16_train_m1.py --eval-saved      # no training: scores, metrics and importance of the saved
                                                    # models of <models_dir>/<m1.version>/ (the versioned m1_v4)
With --eval-saved the models are read, not written: every machine gets the M1 of the report (training is not
reproducible to the last bit across machines: the multithreaded histogram sums of the boosting differ).
Input : <processed_dir>/<dataset.version>/<features.version>/ (scripts/15_m1_features.py)
Output: .../<features.version>/<m1.version>/scores-fold-<k>.parquet (window_id, fold, type, time, label, train,
        ev_row, ev_dt_h, ev_depth_gcr, score), null_scores.parquet (time, block, fold, near_real, score),
        config_used.yaml; <models_dir>/<m1.version>/fold-<k>.joblib;
        results/tables/m1_cv_metrics_<m1.version>.csv, m1_importance_<m1.version>.csv;
        results/figures/m1_score_examples_<m1.version>.png (one file per model version: runs of other versions,
        e.g. the logistic baseline, do not overwrite it)
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from radem_fd import models as mdl  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.features import load_anchors  # noqa: E402

META = ["window_id", "fold", "type", "time", "label", "train", "ev_row", "ev_dt_h", "ev_depth_gcr"]


def fold_metrics(k, model, cols, tr, va):
    """Train vs held-out metrics of one fold (a gap between ap_train and ap_val = overfitting): average precision
    on the training anchors and on the held-out anchors (all, and with only the FDs deeper than 5 %), ROC AUC.

    Args:
        k: held-out fold; model: the fitted model; cols: input features.
        tr: training anchors; va: held-out hours with their `score` (only the anchors are used).
    Returns:
        Dict of metrics (one row of m1_cv_metrics_<m1.version>.csv).
    """
    from sklearn.metrics import roc_auc_score
    va = va[va["train"] & (va["label"] >= 0)]
    y_tr, y_va = (tr["label"] == 1).to_numpy(), (va["label"] == 1).to_numpy()
    s_tr = model.predict_proba(tr[cols])[:, 1]
    s_va = va["score"].to_numpy()
    deep = ~y_va | (va["ev_depth_gcr"].to_numpy() >= 0.05)
    return {"fold": k, "n_train": len(tr), "pos_frac_train": y_tr.mean(), "n_val": len(va), "pos_frac_val": y_va.mean(),
            "ap_train": mdl.average_precision(y_tr, s_tr), "ap_val": mdl.average_precision(y_va, s_va),
            "ap_val_depth_ge_5pct": mdl.average_precision(y_va[deep], s_va[deep]),
            "roc_auc_val": float(roc_auc_score(y_va, s_va))}


def example_figure(scores: pd.DataFrame, f_out: Path, seed: int = 0):
    """Held-out score series of a few windows: deep FDs, shallow FDs, SEP-only and plain windows."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed)
    first = scores.sort_values("time").groupby("window_id").first()
    on = scores[scores["label"] == 1].groupby("window_id")["ev_depth_gcr"].max()
    pick = []
    for ids, n in ((on[on >= 0.05].index, 4), (on[(on >= 0.02) & (on < 0.04)].index, 4),
                   (first.index[first["type"] == "sep"], 2), (first.index[first["type"] == "plain"], 2)):
        ids = np.asarray(ids)
        pick += list(rng.choice(ids, size=min(n, len(ids)), replace=False)) if len(ids) else []
    if not pick:
        return
    fig, axs = plt.subplots(int(np.ceil(len(pick) / 3)), 3, figsize=(15, 2.6 * np.ceil(len(pick) / 3)), squeeze=False)
    for ax, wid in zip(axs.flat, pick):
        g = scores[scores["window_id"] == wid].sort_values("time")
        t0 = g["time"].iloc[0]
        x = (g["time"] - t0) / pd.Timedelta("1h")
        ax.plot(x, 100 * g["gcr_xrel"].rolling(6, center=True, min_periods=3).mean(), color="0.5", lw=1)
        ax.set_ylabel("gcr x_rel 6 h [%]", fontsize=7)
        ax2 = ax.twinx()
        ax2.plot(x, g["score"], color="C3", lw=1.2)
        ax2.set_ylim(0, 1.02)
        ax2.set_ylabel("M1 score", fontsize=7, color="C3")
        for t in (g["time"] - pd.to_timedelta(g["ev_dt_h"], unit="h")).dropna().unique():
            ax.axvline((t - t0) / pd.Timedelta("1h"), color="k", ls="--", lw=0.8)
        typ = first.loc[wid, "type"]
        d = on.get(wid, np.nan)
        ax.set_title(f"window {wid} ({typ}" + (f", depth {100 * d:.1f} %)" if np.isfinite(d) else ")"), fontsize=8)
        ax.tick_params(labelsize=7)
        ax2.tick_params(labelsize=7)
    for ax in axs.flat[len(pick):]:
        ax.axis("off")
    axs.flat[0].set_xlabel("hours from the first anchor of the window (dashed: true onset)", fontsize=7)
    fig.tight_layout()
    f_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f_out, dpi=110)
    plt.close(fig)


def parse_args():
    """Command-line options: held-out folds, importance, output version, model, feature families."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="held-out folds (default: all)")
    ap.add_argument("--no-importance", action="store_true")
    ap.add_argument("--m1-version", default=None, help="output name instead of config m1.version (ablations)")
    ap.add_argument("--model", default="gbm", choices=["gbm", "logreg"],
                    help="logreg: linear baseline on the same features (default output <m1.version>_logreg)")
    ap.add_argument("--only-families", nargs="*", default=None,
                    help="train on these feature families only (e.g. b2), instead of config m1.only_families")
    ap.add_argument("--eval-saved", action="store_true",
                    help="no training: held-out scores, null scores and metrics of the saved models")
    return ap.parse_args()


def m1_config(cfg: dict, args) -> dict:
    """Config `m1` with the command-line overrides (output version, model, feature families)."""
    mc = cfg["m1"]
    if args.m1_version:
        mc["version"] = args.m1_version
    elif args.model != "gbm":
        mc["version"] = f"{mc['version']}_{args.model}"
    mc["model"] = args.model
    if args.only_families:
        mc["only_families"] = args.only_families
    return mc


def fold_model(k, a, cols, cfg, model_name, m_dir: Path, saved: bool):
    """Model of fold k: trained on the training anchors of the other folds and saved (fold-<k>.joblib), or, with
    `saved`, read from that file (the features must be the ones it was trained on).

    Args:
        k: held-out fold; a: all the anchors; cols: input features.
        cfg: config; model_name: "gbm" or "logreg"; m_dir: folder of the models; saved: read instead of train.
    Returns:
        model, training anchors of fold k.
    """
    import joblib
    tr = a[(a["fold"] != k) & a["train"] & (a["label"] >= 0)]
    f = m_dir / f"fold-{k}.joblib"
    if saved:
        d = joblib.load(f)
        if list(d["columns"]) != list(cols):
            sys.exit(f"{f}: trained on other features than the current ones ({len(d['columns'])} vs {len(cols)})")
        return d["model"], tr
    model = mdl.build_model(cfg, model_name)
    model.fit(tr[cols], (tr["label"] == 1).to_numpy())
    joblib.dump({"model": model, "columns": cols, "fold": k}, f)
    return model, tr


def score_fold(k, model, a, null, cols, out: Path):
    """Score every hour of the held-out windows of fold k (scores-fold-<k>.parquet) and of its null hours.

    Args:
        k: held-out fold; model: model of fold k; a: all the anchors; null: the null hours; cols: input features.
        out: output folder of the scores.
    Returns:
        held-out hours with `score`, null hours of fold k with `score`.
    """
    va = a[a["fold"] == k].copy()
    va["score"] = model.predict_proba(va[cols])[:, 1].astype("float32")
    va[META + ["gcr_xrel", "score"]].to_parquet(out / f"scores-fold-{k}.parquet", index=False)
    nk = null[null["fold"] == k][["time", "block", "fold", "near_real"]].copy()
    nk["score"] = model.predict_proba(null.loc[nk.index, cols])[:, 1].astype("float32")
    return va, nk


def null_score_quantiles(nk: pd.DataFrame) -> dict:
    """High quantiles of the scores on the null hours far from known real events (false-alarm side)."""
    far = nk.loc[~nk["near_real"].astype(bool), "score"]
    return {"null_hours_far": len(far), "null_score_p99": float(far.quantile(0.99)) if len(far) else np.nan,
            "null_score_p999": float(far.quantile(0.999)) if len(far) else np.nan}


def fold_importance(model, va, cols, mc, k) -> pd.DataFrame:
    """Permutation importance per feature and per family on a sample of the held-out anchors of fold k."""
    v = va[va["train"] & (va["label"] >= 0)]
    n = min(mc["importance"]["n_rows"], len(v))
    v = v.sample(n=n, random_state=mc["seed"])
    imp = mdl.permutation_importance(model, v[cols], (v["label"] == 1).to_numpy(),
                                     mdl.importance_groups(cols), mc["importance"]["n_repeats"], mc["seed"])
    return imp.assign(fold=k)


def report_importance(imps: list, f_out: Path):
    """Mean importance over the folds (with the fold min / max) -> f_out (m1_importance_<m1.version>.csv), and the
    console summary."""
    imp = pd.concat(imps)
    s = (imp.groupby("group").agg(ap_drop=("ap_drop", "mean"), ap_drop_fold_min=("ap_drop", "min"),
                                  ap_drop_fold_max=("ap_drop", "max"), n_cols=("n_cols", "first"))
         .sort_values("ap_drop", ascending=False).reset_index())
    s.to_csv(f_out, index=False, float_format="%.4f")
    fam = s[s["group"].str.startswith("family:")]
    print("\nPermutation importance (drop of the held-out AP when shuffled), families:")
    print(fam.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print("\nTop 12 single features:")
    top = s[~s["group"].str.startswith("family:")].head(12)
    print(top.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main():
    """Train M1 on every held-out fold; write the scores, the models, the metrics and the importance."""
    args = parse_args()
    cfg = load_config()
    mc = m1_config(cfg, args)
    f_dir = path(cfg, "processed_dir") / cfg["dataset"]["version"] / cfg["features"]["version"]
    out = f_dir / mc["version"]
    out.mkdir(parents=True, exist_ok=True)
    m_dir = path(cfg, "models_dir") / mc["version"]
    m_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    a = load_anchors(f_dir)
    if "train" not in a.columns:
        sys.exit("feature files without the `train` column: rerun scripts/15_m1_features.py")
    null = pd.read_parquet(f_dir / "null.parquet")
    cols = mdl.m1_columns(a.columns, cfg)
    print(f"{len(cols)} input features (excluded: {mc.get('exclude_features')}, only families: "
          f"{mc.get('only_families')}); {len(a)} hours in "
          f"{a['window_id'].nunique()} windows; {len(null)} null hours")
    folds = args.folds if args.folds is not None else sorted(int(k) for k in a["fold"].unique())
    missing = [k for k in folds if not (m_dir / f"fold-{k}.joblib").exists()]
    if args.eval_saved and missing:
        sys.exit(f"--eval-saved: no saved model for folds {missing} in {m_dir}")

    metrics, imps, null_scores = [], [], []
    for k in folds:
        model, tr = fold_model(k, a, cols, cfg, args.model, m_dir, saved=args.eval_saved)
        va, nk = score_fold(k, model, a, null, cols, out)
        null_scores.append(nk)
        m = fold_metrics(k, model, cols, tr, va)
        m.update(null_score_quantiles(nk))
        metrics.append(m)
        print(f"fold {k}: AP train {m['ap_train']:.3f}, AP held-out {m['ap_val']:.3f} (base rate "
              f"{m['pos_frac_val']:.3f}; depth >= 5 %: {m['ap_val_depth_ge_5pct']:.3f}), "
              f"ROC AUC {m['roc_auc_val']:.3f}; null score p99 {m['null_score_p99']:.3f}  [{time.time() - t0:.0f} s]")
        if not args.no_importance:
            imps.append(fold_importance(model, va, cols, mc, k))
            print(f"         importance done  [{time.time() - t0:.0f} s]")

    pd.concat(null_scores).sort_values("time").to_parquet(out / "null_scores.parquet", index=False)
    (out / "config_used.yaml").write_text(yaml.safe_dump({"m1": mc, "features": cfg["features"],
                                                          "dataset": cfg["dataset"]["version"]}, sort_keys=False),
                                          encoding="utf-8")
    tab = path(cfg, "tables_dir")
    tab.mkdir(parents=True, exist_ok=True)
    met = pd.DataFrame(metrics)
    f_met, f_imp = tab / f"m1_cv_metrics_{mc['version']}.csv", tab / f"m1_importance_{mc['version']}.csv"
    met.to_csv(f_met, index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print("\n" + met[["fold", "ap_train", "ap_val", "pos_frac_val", "ap_val_depth_ge_5pct", "roc_auc_val",
                      "null_score_p99", "null_score_p999"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if imps:
        report_importance(imps, f_imp)
    sc = pd.concat([pd.read_parquet(out / f"scores-fold-{k}.parquet") for k in folds], ignore_index=True)
    f_fig = path(cfg, "figures_dir") / f"m1_score_examples_{mc['version']}.png"
    example_figure(sc, f_fig, seed=mc["seed"])
    print(f"\n-> {out}\n-> {f_met}" + (f", {f_imp}" if imps else "") + f"\n-> {f_fig}"
          f"  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
