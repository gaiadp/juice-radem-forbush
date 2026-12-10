"""Step 22: realism of the injected FDs seen through the M1 features (NOTES §6.3 "Validation plan of the injector",
check 1): a classifier is trained to tell real FDs from synthetic ones; ROC AUC ~0.5 = no visible difference.

Real FDs, two sets (one row of results each):
  catalogues  union of results/tables/candidates_B1_gcr.csv and candidates_B2_gcr.csv (onsets within 48 h = one event,
              earliest onset): more events, but they include false alarms and only the FDs the detectors find, so
              the AUC tends to be pessimistic for the injector
  gold        certain + probable events of results/label_quiz/gold/gold_events.csv (scripts/18_gold_set.py): FDs
              according to the annotators, independent of the detectors, but few (wide interval). A check only: the
              injector is never tuned on the gold set.
Features of a real FD: row of the null data of scripts/15_m1_features.py at its onset hour. Synthetic FDs: one anchor
per FD window of the dataset, at a random hour within +-`--offset-h` of the injected onset (real onsets are off by
10-15 h), drawn with the same distribution of the observed depth `gcr_min_rel` as the real set
(evaluation.depth_matched_sample), `--n-per-real` per real FD. Features = the input features of M1 (models.m1_columns).
Classifier: small HistGradientBoosting, repeated stratified k-fold, out-of-fold scores averaged over the repeats;
95 % bootstrap interval of the AUC (real and synthetic rows resampled separately). Per feature: AUC of the feature
alone (P(real > synthetic); 0.5 = same distribution) and NaN rates.

Usage (from the repo root), after scripts 12, 02, 15 (and 18 for the gold set):
    python scripts/22_injector_realism.py [--n-per-real 20] [--offset-h 12] [--repeats 5]
Output: results/tables/injector_realism_summary.csv, results/tables/injector_realism_features.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import models as mdl  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.evaluation import depth_matched_sample, merge_onsets  # noqa: E402

DEPTH = "gcr_min_rel"


def real_sets(tab: Path) -> dict:
    """Sets of real FD onsets to compare with the synthetic ones: the B1 + B2 gcr catalogues (merged within 48 h)
    and the certain + probable events of the gold set, when available.

    Args:
        tab: results/tables.
    Returns:
        {set name: onsets}.
    """
    sets = {}
    cats = [tab / f"candidates_{d}_gcr.csv" for d in ("B1", "B2")]
    have = [f for f in cats if f.exists()]
    if have:
        on = pd.concat([pd.to_datetime(pd.read_csv(f)["onset"], utc=True, format="ISO8601") for f in have])
        sets["catalogues (B1 + B2 gcr)"] = merge_onsets(on, tol_h=48)
    g = REPO_ROOT / "results" / "label_quiz" / "gold" / "gold_events.csv"
    if g.exists():
        gold = pd.read_csv(g)
        gold = gold[gold["level"].isin(["certain", "probable"])]
        sets["gold (certain + probable)"] = pd.DatetimeIndex(pd.to_datetime(gold["onset"], utc=True))
    return sets


def synthetic_fd_anchors(f_dir: Path, cols: list[str], offset_h: float, seed: int) -> pd.DataFrame:
    """One anchor per synthetic FD window, within offset_h of its injected onset (same distance as the real anchors).

    Args:
        f_dir: feature folder (scripts/15); cols: features to read; offset_h: largest |anchor - onset| (hours).
        seed: seed of the choice.
    Returns:
        The anchors with window_id, type, ev_row, ev_dt_h and the features.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for f in sorted(f_dir.glob("anchors-fold-*.parquet")):
        a = pd.read_parquet(f, columns=["window_id", "type", "ev_row", "ev_dt_h"] + cols)
        a = a[(a["type"] == "fd") & (a["ev_row"] >= 0) & (a["ev_dt_h"].abs() <= offset_h)]
        pick = a.groupby("window_id").sample(n=1, random_state=int(rng.integers(2 ** 31)))
        parts.append(pick)
    return pd.concat(parts, ignore_index=True)


def cv_scores(X: pd.DataFrame, y: np.ndarray, repeats: int, seed: int) -> np.ndarray:
    """Out-of-fold scores of a small gradient-boosting classifier real vs synthetic (stratified k-fold, k <= 5,
    averaged over repeats). An AUC near 0.5 means the classifier cannot tell the injected FDs from the real ones.

    Args:
        X: features; y: 1 = real, 0 = synthetic; repeats: repetitions with different splits; seed: random seed.
    Returns:
        Mean out-of-fold score of every row.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedKFold
    k = int(min(5, y.sum(), (1 - y).sum()))
    out = np.zeros(len(y))
    for r in range(repeats):
        for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed + r).split(X, y):
            m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=150, max_leaf_nodes=7, min_samples_leaf=10,
                                               l2_regularization=1.0, class_weight="balanced", random_state=seed)
            m.fit(X.iloc[tr], y[tr])
            out[te] += m.predict_proba(X.iloc[te])[:, 1]
    return out / repeats


def boot_ci(y: np.ndarray, s: np.ndarray, n: int, seed: int) -> tuple[float, float]:
    """95 % bootstrap interval of the ROC AUC (positives and negatives resampled separately).

    Args:
        y: labels; s: scores; n: resamples; seed: random seed.
    Returns:
        (2.5 %, 97.5 %) percentiles.
    """
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    v = []
    for _ in range(n):
        i = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        v.append(mdl.roc_auc(y[i], s[i]))
    return tuple(np.nanpercentile(v, [2.5, 97.5]))


def main():
    """Feature distributions of injected vs real FDs, summary tables and figure."""
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n-per-real", type=int, default=20)
    ap.add_argument("--offset-h", type=float, default=12)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args()
    seed = int(cfg["m1"]["seed"])
    f_dir = path(cfg, "processed_dir") / cfg["dataset"]["version"] / cfg["features"]["version"]
    null = pd.read_parquet(f_dir / "null.parquet")
    null["time"] = pd.to_datetime(null["time"], utc=True)
    null = null.set_index("time")
    cols = mdl.m1_columns(null.columns, cfg)
    if DEPTH not in cols:
        sys.exit(f"{DEPTH} is not an M1 feature: cannot match the depths")
    syn = synthetic_fd_anchors(f_dir, cols, args.offset_h, seed)
    tab = path(cfg, "tables_dir")
    sets = real_sets(tab)
    if not sets:
        sys.exit("no real FDs: run scripts/02 and 12 (catalogues) or 18 (gold set) first")
    print(f"features: {len(cols)} M1 inputs ({cfg['features']['version']}); synthetic FD anchors: {len(syn)} windows, "
          f"within +-{args.offset_h:g} h of the onset")

    rows, feats = [], []
    for name, onsets in sets.items():
        t = pd.DatetimeIndex(onsets).floor("h")
        real = null.reindex(t)[cols].dropna(how="all")
        idx = depth_matched_sample(real[DEPTH], syn[DEPTH], args.n_per_real, rng=seed)
        s = syn.iloc[idx][cols]
        X = pd.concat([real, s], ignore_index=True)
        y = np.r_[np.ones(len(real), dtype=int), np.zeros(len(s), dtype=int)]
        sc = cv_scores(X, y, args.repeats, seed)
        a = mdl.roc_auc(y, sc)
        lo, hi = boot_ci(y, sc, args.bootstrap, seed)
        rows.append({"real_set": name, "n_real": len(real), "n_real_outside_scope": len(t) - len(real),
                     "n_synthetic": len(s), "auc": a, "auc_lo95": lo, "auc_hi95": hi,
                     "depth_median_real": float(real[DEPTH].median()), "depth_median_synthetic": float(s[DEPTH].median())})
        for c in cols:
            xr, xs = real[c].to_numpy(dtype=float), s[c].to_numpy(dtype=float)
            fa = mdl.roc_auc(np.r_[np.ones(len(xr)), np.zeros(len(xs))], np.r_[xr, xs])
            feats.append({"real_set": name, "feature": c, "auc": fa, "separation": abs(fa - 0.5) * 2 if np.isfinite(fa) else np.nan,
                          "median_real": float(np.nanmedian(xr)) if np.isfinite(xr).any() else np.nan,
                          "median_synthetic": float(np.nanmedian(xs)) if np.isfinite(xs).any() else np.nan,
                          "nan_real": float(np.isnan(xr).mean()), "nan_synthetic": float(np.isnan(xs).mean())})

    summ = pd.DataFrame(rows)
    fe = pd.DataFrame(feats).sort_values(["real_set", "separation"], ascending=[True, False])
    tab.mkdir(parents=True, exist_ok=True)
    summ.to_csv(tab / "injector_realism_summary.csv", index=False, float_format="%.3f")
    fe.to_csv(tab / "injector_realism_features.csv", index=False, float_format="%.3f")
    pd.set_option("display.width", 200)
    print("\nClassifier real vs synthetic FDs (out-of-fold, 0.5 = indistinguishable):")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    for name in summ["real_set"]:
        print(f"\nFeatures that separate real and synthetic the most, {name}:")
        print(fe[fe["real_set"] == name].head(8).drop(columns="real_set").to_string(index=False,
                                                                                   float_format=lambda v: f"{v:.3f}"))
    print(f"\n-> {tab / 'injector_realism_summary.csv'}, {tab / 'injector_realism_features.csv'}")


if __name__ == "__main__":
    main()
