"""Step 15: M1 window features (NOTES §7.2) on the synthetic dataset and on the null data, plus a check of
every feature alone: how well it separates positive from negative anchors in each fold (AUC), how often it
is NaN, and which features look suspicious (too good, or NaN much more often in one class).

Usage (from the repo root):
    python scripts/15_m1_features.py                # all folds + null data + check
    python scripts/15_m1_features.py --folds 0      # one fold only, no null data (quick look)
    python scripts/15_m1_features.py --check-only   # only the check, from the saved features
Input : <processed_dir>/<dataset.version>/ (scripts/10_build_dataset.py),
        data/interim/radem_psa_hourly.parquet (quiet levels of ch1 and hi2)
Output: <processed_dir>/<dataset.version>/<features.version>/anchors-fold-<k>.parquet (every hour of the
        usable span of each window; `train` marks the training sample), null.parquet, info.yaml
        results/tables/m1_feature_check.csv, results/figures/m1_feature_hist.png
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from radem_fd import dataset as dsm  # noqa: E402
from radem_fd import features as ft  # noqa: E402
from radem_fd.config import load_config, path  # noqa: E402


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(feature of a positive > feature of a negative), ties counted 1/2 (Mann-Whitney); NaN dropped."""
    pos, neg = pos[np.isfinite(pos)], neg[np.isfinite(neg)]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    r = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def check(a: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Every feature alone: how well it separates positive from negative anchors (AUC, overall, per fold and against
    the negatives of the SEP-only windows) and its NaN rate per class. An AUC near 0 or 1 alone points to leakage,
    a NaN rate that differs between classes to a feature the model could exploit for the wrong reason.

    Args:
        a: anchors with label, fold, type and the features; cols: features to check.
    Returns:
        One row per feature (results/tables/m1_feature_check.csv), with separation = 2 |AUC - 0.5| and a note.
    """
    fam = {c: f for f, cs in ft.families(cols).items() for c in cs}
    pos, neg = a["label"] == 1, a["label"] == 0
    sep_neg = neg & (a["type"] == "sep")
    rows = []
    for c in cols:
        x = a[c].to_numpy(dtype=float)
        per = [auc(x[pos & (a["fold"] == k)], x[neg & (a["fold"] == k)]) for k in sorted(a["fold"].unique())]
        r = {"feature": c, "family": fam.get(c, ""), "auc": auc(x[pos], x[neg]), "auc_fold_min": np.nanmin(per),
             "auc_fold_max": np.nanmax(per), "auc_vs_sep_windows": auc(x[pos], x[sep_neg]),
             "nan_pos": float(np.isnan(x[pos]).mean()), "nan_neg": float(np.isnan(x[neg]).mean())}
        notes = []
        if abs(r["auc"] - 0.5) >= 0.47:
            notes.append("very high: check for leakage")
        if abs(r["nan_pos"] - r["nan_neg"]) >= 0.10:
            notes.append("NaN rate differs between classes")
        r["note"] = "; ".join(notes)
        rows.append(r)
    out = pd.DataFrame(rows)
    out["separation"] = (out["auc"] - 0.5).abs() * 2  # 0 = none, 1 = perfect (either direction)
    return out.sort_values("separation", ascending=False).reset_index(drop=True)


def histograms(a: pd.DataFrame, chk: pd.DataFrame, f_out: Path):
    """Histogram of every feature for positive and negative anchors (1-99 % range), with its AUC and NaN rates.

    Args:
        a: anchors; chk: output of `check`; f_out: PNG file.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = list(chk["feature"])
    nc = 6
    nr = int(np.ceil(len(cols) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.0 * nc, 2.3 * nr))
    pos, neg = a["label"] == 1, a["label"] == 0
    for ax, (_, r) in zip(axs.flat, chk.iterrows()):
        x = a[r["feature"]].to_numpy(dtype=float)
        fin = x[np.isfinite(x)]
        lo, hi = (np.percentile(fin, [1, 99]) if len(fin) else (0, 1))
        bins = np.linspace(lo, hi if hi > lo else lo + 1, 41)
        for m, lab, col in ((neg, "negative", "0.55"), (pos, "positive (onset ±6 h)", "C3")):
            v = x[m.to_numpy()]
            ax.hist(np.clip(v[np.isfinite(v)], lo, hi), bins=bins, density=True, histtype="step", color=col, label=lab)
        ax.set_title(f"{r['feature']}\nAUC {r['auc']:.2f}, NaN {r['nan_pos']:.0%}/{r['nan_neg']:.0%}", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.set_yticks([])
    for ax in axs.flat[len(cols):]:
        ax.axis("off")
    axs.flat[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    f_out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f_out, dpi=110)
    plt.close(fig)


def main():
    """M1 features of every fold of the dataset and of the null data, then the check of each feature."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="*", default=None, help="folds to compute (default: all)")
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    fc = cfg["features"]
    ds_dir = path(cfg, "processed_dir") / cfg["dataset"]["version"]
    out = ds_dir / fc["version"]
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if not args.check_only:
        h = pd.read_parquet(path(cfg, "psa_hourly"), columns=["in_scope", "sep_flag", "ch1_rate", "hi2_rate"])
        refs = ft.quiet_refs(h)
        print(f"quiet levels (counts/min): ch1 {refs['ch1_ref']:.3f}, hi2 {refs['hi2_ref']:.3f}")
        n_folds = int(pd.read_parquet(ds_dir / "blocks.parquet")["fold"].max()) + 1
        folds = args.folds if args.folds is not None else list(range(n_folds))
        for k in folds:
            hours, windows, events = dsm.load(ds_dir, folds=[k])
            a = ft.dataset_features(hours, windows, events, refs, cfg, all_hours=True)
            a.to_parquet(out / f"anchors-fold-{k}.parquet", index=False)
            tr = a[a["train"]]
            print(f"fold {k}: {len(windows)} windows -> {len(a)} hours, {len(tr)} training anchors "
                  f"({int((tr['label'] == 1).sum())} positive)  [{time.time() - t0:.0f} s]")
        if args.folds is None:
            null = pd.read_parquet(ds_dir / "null.parquet")
            nf = ft.series_features(null, refs, cfg, times=null["time"])
            for c in ("near_real", "fold", "block"):
                nf.insert(1, c, null[c].to_numpy())
            nf.to_parquet(out / "null.parquet", index=False)
            far = ~nf["near_real"].astype(bool)
            for c in ("gcr_drop24_sig", "gcr_drop48_sig"):
                x = nf.loc[far, c].dropna()
                mad = 1.4826 * (x - x.median()).abs().median()
                print(f"null data, {c} outside near_real: median {x.median():+.2f}, robust std {mad:.2f} "
                      "(1 = pure Poisson; more = slow variations of the real background)")
            print(f"null data: {len(nf)} hours  [{time.time() - t0:.0f} s]")
        info = {"dataset": cfg["dataset"]["version"], "refs": refs, "features": fc}
        (out / "info.yaml").write_text(yaml.safe_dump(info, sort_keys=False), encoding="utf-8")

    files = sorted(out.glob("anchors-fold-*.parquet"))
    if not files:
        sys.exit(f"no feature files in {out}: run without --check-only first")
    a = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    a = a[a["train"]].reset_index(drop=True)
    cols = [c for c in ft.feature_names(fc, a.columns) if c in a.columns]
    chk = check(a, cols)
    f_tab = path(cfg, "tables_dir") / "m1_feature_check.csv"
    f_tab.parent.mkdir(parents=True, exist_ok=True)
    chk.to_csv(f_tab, index=False, float_format="%.3f")
    f_fig = path(cfg, "figures_dir") / "m1_feature_hist.png"
    histograms(a, chk, f_fig)
    pd.set_option("display.width", 200)
    folds = sorted(int(k) for k in a["fold"].unique())
    print(f"\n{len(a)} anchors in folds {folds}: {int((a['label'] == 1).sum())} positive")
    print(chk[["feature", "family", "auc", "auc_fold_min", "auc_fold_max", "auc_vs_sep_windows", "nan_pos",
               "nan_neg", "note"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n-> {f_tab}\n-> {f_fig}\n-> {out}  [{time.time() - t0:.0f} s]")


if __name__ == "__main__":
    main()
