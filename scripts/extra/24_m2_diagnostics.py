"""Step 24: checks of M2 against M1 on real vs synthetic data (why M2 = M1 on the synthetic windows but worse on
the gold set).

1. Consistency of the two scoring paths: the plain windows of the dataset are real hours without injection, scored
   window by window (as in training, scripts/23 or 16); the same hours are scored again on the real series
   (null_scores.parquet: crops every 7 days for M2, hourly features for M1), by the same fold model. Correlation and
   differences of the two scores, also of the maximum of every window. Large differences for M2 = bug in the real-
   series path; M1 gives the size of the differences due only to the window edges.
2. Real vs synthetic FDs: maximum score within +-`--tol-h` of the onset, for the gold certain + probable events (real
   series) and for depth-matched synthetic FDs (held-out windows; depth = `gcr_min_rel` at the onset hour, as
   scripts/22). AUC real vs synthetic of that maximum (0.5 = same scores; < 0.5 = real FDs get lower scores) and
   share above the threshold of each detector's catalogue at --n-cand candidates.
3. Every gold certain / probable event: maximum score of M1 and M2 within +-`--tol-h`, the thresholds, and the share
   of masked hours (gap or sep_gcr) around it.

Usage (from the repo root), after scripts 16, 20 (M1 and --detector M2), 23 and 18:
    python scripts/extra/24_m2_diagnostics.py [--tol-h 48] [--n-cand 18]
Output: results/tables/m2_diagnostics_consistency.csv, m2_diagnostics_real_vs_synthetic.csv,
        m2_diagnostics_gold_events.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import models as mdl  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.evaluation import depth_matched_sample  # noqa: E402

H = pd.Timedelta("1h")
DEPTH = "gcr_min_rel"


def held_out(d: Path) -> pd.DataFrame:
    """Held-out scores of a model run (scores-fold-*.parquet of scripts/16 or 23), all folds."""
    s = pd.concat([pd.read_parquet(f, columns=["window_id", "fold", "type", "time", "score"])
                   for f in sorted(d.glob("scores-fold-*.parquet"))], ignore_index=True)
    s["time"] = pd.to_datetime(s["time"], utc=True)
    return s


def null_scores(d: Path) -> pd.Series:
    """Cross-fitted scores of the real series of a model run (null_scores.parquet), as a time-indexed series."""
    s = pd.read_parquet(d / "null_scores.parquet", columns=["time", "score"])
    return s.set_index(pd.to_datetime(s["time"], utc=True))["score"].astype(float).sort_index()


def consistency(name: str, ho: pd.DataFrame, real: pd.Series) -> dict:
    """Same model, same hours: score of the plain held-out windows vs score of the real series at those hours. A large
    difference means the model scores a window differently from the continuous series (edge effects of the crops).

    Args:
        name: model name; ho: `held_out`; real: `null_scores`.
    Returns:
        hours, windows, correlation and absolute differences per hour and of the maximum per window.
    """
    p = ho[ho["type"] == "plain"][["window_id", "time", "score"]].rename(columns={"score": "window"})
    p["series"] = real.reindex(pd.DatetimeIndex(p["time"])).to_numpy()
    p = p.dropna()
    d = (p["series"] - p["window"]).abs()
    mx = p.groupby("window_id")[["window", "series"]].max()
    dm = (mx["series"] - mx["window"]).abs()
    return {"model": name, "hours": len(p), "windows": len(mx), "corr": float(np.corrcoef(p["window"], p["series"])[0, 1]),
            "abs_diff_median": float(d.median()), "abs_diff_p95": float(d.quantile(0.95)),
            "window_max_corr": float(np.corrcoef(mx["window"], mx["series"])[0, 1]),
            "window_max_abs_diff_median": float(dm.median()), "window_max_abs_diff_p95": float(dm.quantile(0.95))}


def max_near(real: pd.Series, onsets, tol_h: float) -> np.ndarray:
    """Largest real-series score within +-tol_h of each onset."""
    return np.array([real.loc[t - tol_h * H:t + tol_h * H].max() for t in onsets], dtype=float)


def max_near_synthetic(ho: pd.DataFrame, ev: pd.DataFrame, tol_h: float) -> pd.Series:
    """Largest held-out score within +-tol_h of each injected onset (one value per event, index ev_row)."""
    m = ho[["window_id", "time", "score"]].merge(ev[["ev_row", "window_id", "onset"]], on="window_id")
    m = m[((m["time"] - m["onset"]) / H).abs() <= tol_h]
    return m.groupby("ev_row")["score"].max()


def main():
    """Consistency, real vs synthetic and gold-event checks of M2 against M1."""
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tol-h", type=float, default=48)
    ap.add_argument("--n-cand", type=int, default=18, help="catalogues candidates_<M>_<version>_n<N>_as_B2_gcr.csv")
    ap.add_argument("--n-per-real", type=int, default=20)
    args = ap.parse_args()
    ds = path(cfg, "processed_dir") / cfg["dataset"]["version"]
    fdir = ds / cfg["features"]["version"]
    dirs = {"M1": fdir / cfg["m1"]["version"], "M2": ds / "m2" / cfg["m2"]["version"]}
    vers = {"M1": cfg["m1"]["version"], "M2": cfg["m2"]["version"]}
    tab = path(cfg, "tables_dir")
    ho = {k: held_out(d) for k, d in dirs.items()}
    real = {k: null_scores(d) for k, d in dirs.items()}
    thr = {}
    for k in dirs:
        f = tab / f"candidates_{k}_{vers[k]}_n{args.n_cand}_as_B2_gcr.csv"
        thr[k] = float(pd.read_csv(f)["threshold"].iloc[0]) if f.exists() else np.nan
    pd.set_option("display.width", 220)
    fmt = lambda v: f"{v:.3f}"  # noqa: E731

    # 1. consistency of the two scoring paths
    c = pd.DataFrame([consistency(k, ho[k], real[k]) for k in dirs])
    c.to_csv(tab / "m2_diagnostics_consistency.csv", index=False, float_format="%.4f")
    print("1) Same real hours (plain windows), scored window by window vs on the real series (same fold model):")
    print(c.to_string(index=False, float_format=fmt))

    # 2. real vs depth-matched synthetic FDs
    gold = pd.read_csv(REPO_ROOT / "results" / "label_quiz" / "gold" / "gold_events.csv")
    gold = gold[gold["level"].isin(["certain", "probable"])].reset_index(drop=True)
    gold["onset"] = pd.to_datetime(gold["onset"], utc=True)
    nf = pd.read_parquet(fdir / "null.parquet", columns=["time", DEPTH])
    nf = nf.set_index(pd.to_datetime(nf["time"], utc=True))[DEPTH]
    gold["depth_feat"] = nf.reindex(pd.DatetimeIndex(gold["onset"]).floor("h")).to_numpy()
    ev = pd.read_parquet(ds / "events.parquet").reset_index(names="ev_row")
    ev["onset"] = pd.to_datetime(ev["onset"], utc=True)
    ev = ev[(ev["kind"] == "fd") & ev["in_visible"].astype(bool)]
    an = pd.concat([pd.read_parquet(f, columns=["window_id", "time", "ev_dt_h", DEPTH])
                    for f in sorted(fdir.glob("anchors-fold-*.parquet"))])
    an = an[an["ev_dt_h"].abs() < 0.5].copy()
    an["onset_h"] = pd.to_datetime(an["time"], utc=True).dt.floor("h")
    an = an.drop_duplicates(["window_id", "onset_h"])[["window_id", "onset_h", DEPTH]]
    ev["onset_h"] = ev["onset"].dt.floor("h")
    ev = ev.merge(an, on=["window_id", "onset_h"], how="left").rename(columns={DEPTH: "depth_feat"})
    ev = ev.dropna(subset=["depth_feat"]).reset_index(drop=True)
    idx = depth_matched_sample(gold["depth_feat"], ev["depth_feat"], args.n_per_real, rng=0)
    syn = ev.iloc[idx]
    rows = []
    for k in dirs:
        r = max_near(real[k], gold["onset"], args.tol_h)
        s = syn["ev_row"].map(max_near_synthetic(ho[k], syn.drop_duplicates("ev_row"), args.tol_h)).to_numpy(dtype=float)
        gold[f"{k}_max"] = r
        y = np.r_[np.ones(len(r)), np.zeros(len(s))]
        rows.append({"model": k, "threshold": thr[k], "n_real": int(np.isfinite(r).sum()), "n_synthetic": int(np.isfinite(s).sum()),
                     "median_real": float(np.nanmedian(r)), "median_synthetic": float(np.nanmedian(s)),
                     "above_thr_real": float(np.nanmean(r > thr[k])), "above_thr_synthetic": float(np.nanmean(s > thr[k])),
                     "auc_real_vs_synthetic": mdl.roc_auc(y, np.r_[r, s])})
    rs = pd.DataFrame(rows)
    rs.to_csv(tab / "m2_diagnostics_real_vs_synthetic.csv", index=False, float_format="%.4f")
    print(f"\n2) Maximum score within +-{args.tol_h:g} h of the onset: gold certain + probable (real) vs depth-matched "
          f"synthetic FDs (held-out). AUC 0.5 = same scores, < 0.5 = lower on the real FDs:")
    print(rs.to_string(index=False, float_format=fmt))
    print(f"   depth ({DEPTH}) median: real {gold['depth_feat'].median():.3f}, synthetic {syn['depth_feat'].median():.3f}")

    # 3. every gold certain / probable event
    h = pd.read_parquet(path(cfg, "psa_hourly"), columns=["gcr_counts", "sep_gcr"])
    bad = h["gcr_counts"].isna() | h["sep_gcr"].astype("boolean").fillna(False).astype(bool)
    gold["masked_frac"] = [float(bad.loc[t - args.tol_h * H:t + args.tol_h * H].mean()) for t in gold["onset"]]
    for k in dirs:
        gold[f"{k}_found"] = gold[f"{k}_max"] > thr[k]
    cols = ["event_id", "onset", "level", "depth_pct", "masked_frac", "M1_max", "M1_found", "M2_max", "M2_found"]
    gold[cols].to_csv(tab / "m2_diagnostics_gold_events.csv", index=False, float_format="%.3f")
    print(f"\n3) Gold certain + probable events: maximum score within +-{args.tol_h:g} h (thresholds at {args.n_cand} "
          f"candidates: M1 {thr['M1']:.3f}, M2 {thr['M2']:.3f}); masked_frac = gap or sep_gcr hours around the onset")
    print(gold[cols].to_string(index=False, float_format=fmt))
    print(f"\n-> {tab / 'm2_diagnostics_consistency.csv'}, m2_diagnostics_real_vs_synthetic.csv, m2_diagnostics_gold_events.csv")


if __name__ == "__main__":
    main()
