"""ML models (NOTES.md §7). Trained on SYNTHETIC labelled windows (dataset builder), tested on the real gold set.

- M1: HistGradientBoosting on the window features of `features.py` (NOTES §7.2), group k-fold on the month
  folds of the dataset, out-of-fold scores at every hour (NOTES §7.1).
- M2: 1D CNN (PyTorch): src/radem_fd/m2.py, scripts/23_train_m2.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import families, feature_names


def m1_columns(columns, cfg: dict) -> list[str]:
    """Input features of M1: the feature columns present, minus `m1.exclude_features`; with `m1.only_families`
    (ablation) only those of the listed families (`features.families`, e.g. ["b2"]).

    Args:
        columns: columns of the feature table.
        cfg: configuration (blocks `features` and `m1`).
    Returns:
        The input feature names, in the order of `features.feature_names`.
    """
    ex = set(cfg["m1"].get("exclude_features") or [])
    cols = [c for c in feature_names(cfg["features"], columns) if c in columns and c not in ex]
    only = cfg["m1"].get("only_families")
    if only:
        fam = families(cols)
        keep = {c for f in only for c in fam[f]}
        cols = [c for c in cols if c in keep]
    return cols


def build_gbm(cfg: dict):
    """M1 classifier with the hyper-parameters of config `m1.gbm`. No internal early stopping: its random
    validation split would put almost identical neighbouring anchors on both sides.

    Args:
        cfg: configuration (block `m1`).
    Returns:
        An unfitted sklearn HistGradientBoostingClassifier.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(**cfg["m1"]["gbm"], early_stopping=False,
                                          random_state=cfg["m1"]["seed"])


def build_logreg(cfg: dict):
    """Linear baseline of M1 on the same features: NaN -> median of the training rows plus a missing-value indicator
    per feature with NaN, standardisation, logistic regression with balanced classes (config `m1.logreg`).

    Args:
        cfg: configuration (block `m1`).
    Returns:
        An unfitted sklearn pipeline.
    """
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lc = cfg["m1"].get("logreg") or {}
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=lc.get("C", 1.0), class_weight="balanced", max_iter=lc.get("max_iter", 2000)))


def build_model(cfg: dict, kind: str = "gbm"):
    """M1 model of the given kind.

    Args:
        cfg: configuration (block `m1`).
        kind: "gbm" (HistGradientBoosting, the M1 of the report) or "logreg" (linear baseline).
    Returns:
        The unfitted model (`build_gbm` or `build_logreg`).
    """
    if kind == "logreg":
        return build_logreg(cfg)
    if kind != "gbm":
        raise ValueError(f"unknown model {kind!r}")
    return build_gbm(cfg)


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision of the scores.

    Args:
        y: boolean labels (True = positive).
        s: scores, higher = more likely positive.
    Returns:
        The average precision, NaN if y has only one class (undefined).
    """
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s)) if 0 < y.sum() < len(y) else np.nan


def roc_auc(y, s) -> float:
    """ROC AUC on the rows with a finite score.

    Args:
        y: labels (two classes).
        s: scores; NaN scores (e.g. a feature undefined in a gap) are left out.
    Returns:
        The ROC AUC, NaN if the remaining labels have only one class (undefined).
    """
    from sklearn.metrics import roc_auc_score
    y, s = np.asarray(y), np.asarray(s, dtype=float)
    ok = np.isfinite(s)
    return float(roc_auc_score(y[ok], s[ok])) if len(np.unique(y[ok])) == 2 else np.nan


def permutation_importance(model, X: pd.DataFrame, y: np.ndarray, groups: dict[str, list[str]], n_repeats: int,
                           seed: int) -> pd.DataFrame:
    """Drop of the average precision when the columns of a group are shuffled together (same permutation of
    the rows), mean and std over the repeats. One group per feature + one per family gives both views; a
    family shuffled as a whole is not hidden by correlated features inside it.

    Args:
        model: fitted classifier with predict_proba.
        X: held-out features; y: their boolean labels.
        groups: {group name: columns} (`importance_groups`).
        n_repeats: shuffles per group; seed: seed of the shuffles.
    Returns:
        One row per group: group, ap_drop (mean), ap_drop_std, n_cols, and ap_base (AP without shuffling).
    """
    rng = np.random.default_rng(seed)
    base = average_precision(y, model.predict_proba(X)[:, 1])
    rows = []
    for name, cols in groups.items():
        cols = [c for c in cols if c in X.columns]
        if not cols:
            continue
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            drops.append(base - average_precision(y, model.predict_proba(Xp)[:, 1]))
        rows.append({"group": name, "n_cols": len(cols), "ap_drop": float(np.mean(drops)),
                     "ap_drop_std": float(np.std(drops))})
    return pd.DataFrame(rows).assign(ap_base=base)


def importance_groups(cols: list[str]) -> dict[str, list[str]]:
    """Groups of columns for `permutation_importance`: one per feature and one per family (`family:<name>`).

    Args:
        cols: input feature names.
    Returns:
        {group name: list of columns}.
    """
    g = {c: [c] for c in cols}
    g.update({f"family:{f}": cs for f, cs in families(cols).items() if cs})
    return g

