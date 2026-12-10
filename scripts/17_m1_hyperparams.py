"""Step 17: sensitivity of M1 to its hyper-parameters (NOTES §7), on the same group k-fold as scripts/16_train_m1.py.

Every configuration of config `m1.sweep.configs` (changes to `m1.gbm`) is trained on the other folds and scored on
the held-out anchors of each fold; the average precision (AP) on the training and held-out anchors is recorded
every `m1.sweep.every` boosting iterations up to `m1.sweep.max_iter` (staged predictions: one fit per config and
fold gives the whole learning curve). Purpose: justify the choice of `m1.gbm` in the report (flat curves =
insensitive; the held-out AP should reach its plateau before `m1.gbm.max_iter`). The same folds choose and
evaluate: keep the grid small (NOTES §7.1).

Usage (from the repo root):
    python scripts/17_m1_hyperparams.py               # all folds (~20 min on 2 CPUs)
    python scripts/17_m1_hyperparams.py --folds 0 2   # some folds
Input : <processed_dir>/<dataset.version>/<features.version>/ (scripts/15_m1_features.py)
Output: results/tables/m1_hyperparams_<m1.version>.csv (config, fold, iteration, ap_train, ap_val, ap_val_shallow),
        results/tables/m1_hyperparams_summary_<m1.version>.csv, results/figures/m1_hyperparams_<m1.version>.png
        (m1.version names the features and m1.gbm of the run)
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import models as mdl  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402
from radem_fd.features import load_anchors  # noqa: E402


def figure(curves: pd.DataFrame, chosen_iter: int, f_out: Path):
    """Learning curves of the configurations of m1.sweep (mean over the folds): held-out and training AP vs boosting
    iterations (a growing gap = overfitting), and held-out AP on the FDs shallower than 4 %.

    Args:
        curves: one row per config, fold and iteration; chosen_iter: iterations of the chosen config (dashed line).
        f_out: PNG file.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    mean = curves.groupby(["config", "iteration"], as_index=False)[["ap_train", "ap_val", "ap_val_shallow"]].mean()
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, (cfg_name, g) in enumerate(mean.groupby("config", sort=False)):
        c = f"C{i}"
        axs[0].plot(g["iteration"], g["ap_val"], color=c, lw=1.6, label=cfg_name)
        axs[0].plot(g["iteration"], g["ap_train"], color=c, lw=0.9, ls=":")
        axs[1].plot(g["iteration"], g["ap_val_shallow"], color=c, lw=1.6, label=cfg_name)
    for ax, title in zip(axs, ("all FDs (solid: held-out, dotted: training)", "FDs shallower than 4 % (held-out)")):
        ax.axvline(chosen_iter, color="0.4", lw=0.8, ls="--")
        ax.set_xlabel("boosting iterations")
        ax.set_ylabel("average precision")
        ax.set_title(title, fontsize=9)
        ax.grid(alpha=0.3)
    axs[1].legend(fontsize=7, frameon=False)
    fig.suptitle(f"M1 hyper-parameters, mean over {curves['fold'].nunique()} held-out folds "
                 f"(dashed: max_iter of config m1.gbm)", fontsize=10)
    fig.tight_layout()
    f_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f_out, dpi=130)
    plt.close(fig)


def main():
    """Learning curves of every configuration of m1.sweep on every held-out fold, summary table and figure."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=None)
    args = ap.parse_args()
    cfg = load_config()
    mc, sw = cfg["m1"], cfg["m1"]["sweep"]
    f_dir = path(cfg, "processed_dir") / cfg["dataset"]["version"] / cfg["features"]["version"]
    a = load_anchors(f_dir)
    a = a[a["train"] & (a["label"] >= 0)]
    cols = mdl.m1_columns(a.columns, cfg)
    folds = args.folds if args.folds else sorted(int(k) for k in a["fold"].unique())
    t0 = time.time()

    rows = []
    for k in folds:
        tr, va = a[a["fold"] != k], a[a["fold"] == k]
        y_tr, y_va = (tr["label"] == 1).to_numpy(), (va["label"] == 1).to_numpy()
        shallow = ~y_va | (va["ev_depth_gcr"].to_numpy() < 0.04)
        sub = np.arange(0, len(tr), sw["train_stride"])   # training AP on every n-th anchor (speed)
        for name, change in sw["configs"].items():
            params = {**mc["gbm"], **(change or {}), "max_iter": sw["max_iter"]}
            model = HistGradientBoostingClassifier(**params, early_stopping=False, random_state=mc["seed"])
            model.fit(tr[cols], y_tr)
            stages = zip(model.staged_predict_proba(va[cols]), model.staged_predict_proba(tr[cols].iloc[sub]))
            for it, (s_va, s_tr) in enumerate(stages, 1):
                if it % sw["every"] and it != sw["max_iter"]:
                    continue
                rows.append({"config": name, "params": json.dumps(change or {}), "fold": k, "iteration": it,
                             "ap_train": mdl.average_precision(y_tr[sub], s_tr[:, 1]),
                             "ap_val": mdl.average_precision(y_va, s_va[:, 1]),
                             "ap_val_shallow": mdl.average_precision(y_va[shallow], s_va[shallow, 1])})
            last = rows[-1]
            print(f"fold {k} {name:22s} AP held-out at {sw['max_iter']}: {last['ap_val']:.3f}  [{time.time() - t0:.0f} s]",
                  flush=True)

    curves = pd.DataFrame(rows)
    tab = path(cfg, "tables_dir")
    tab.mkdir(parents=True, exist_ok=True)
    tag = mc["version"]
    curves.to_csv(tab / f"m1_hyperparams_{tag}.csv", index=False, float_format="%.4f")
    its = np.sort(curves["iteration"].unique())
    chosen = int(its[np.argmin(np.abs(its - mc["gbm"]["max_iter"]))])   # recorded iteration closest to m1.gbm
    at = curves[curves["iteration"] == chosen].groupby("config", sort=False)
    best = curves.groupby(["config", "iteration"], sort=False)["ap_val"].mean().reset_index()
    best = best.loc[best.groupby("config", sort=False)["ap_val"].idxmax()].set_index("config")
    summ = pd.DataFrame({
        "params": at["params"].first(),
        f"ap_val_at_{chosen}": at["ap_val"].mean(), "ap_val_fold_min": at["ap_val"].min(),
        "ap_val_fold_max": at["ap_val"].max(), f"ap_train_at_{chosen}": at["ap_train"].mean(),
        f"ap_val_shallow_at_{chosen}": at["ap_val_shallow"].mean(),
        "best_iteration": best["iteration"], "ap_val_best": best["ap_val"]}).reset_index()
    summ.to_csv(tab / f"m1_hyperparams_summary_{tag}.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print("\n" + summ.drop(columns="params").to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    f_fig = path(cfg, "figures_dir") / f"m1_hyperparams_{tag}.png"
    figure(curves, chosen, f_fig)
    print(f"\n-> {tab / f'm1_hyperparams_{tag}.csv'}, {tab / f'm1_hyperparams_summary_{tag}.csv'}\n-> {f_fig}  "
          f"[{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
