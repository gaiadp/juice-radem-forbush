"""Step 34: the gold set counted in other ways (src/radem_fd/gold_schemes.py).

The gold set (script 18) counts every expert who checked a panel once and keeps an event as an FD (certain +
probable) if more than half of them marked it. For every vote-counting scheme of config `gold.schemes` (every event
with at least one or two votes, one expert counted twice, the majority without one expert, votes weighted by
confidence or by agreement, Dawid-Skene weights fitted to the votes) this script gives:
- which gold events count as FDs (positive) and which stay as minority events;
- the metrics of the catalogues of config `figures.detectors` on them, with the matching of scripts/19 and 21
  (inside the labelled parts, one-to-one within `gold.match_tol_h`): recall on the positive events with its
  bootstrap interval, strict precision (candidates near a positive event) with its interval, lenient precision
  (near any event, the same for every scheme), onset MAE and median lag on the positive events found;
- per detector, the paired difference in recall with the reference detector: positive events found by one of the
  two only, exact sign test (McNemar).
Same events and onsets for every scheme (median of the votes): only the set of positive events changes.
Evaluation only: the gold set of script 18 is not changed.

Usage (from the repo root), after scripts/18_gold_set.py and the catalogues of figures.detectors:
    python scripts/34_gold_schemes.py
    python scripts/34_gold_schemes.py --reference M1
Output: results/tables/gold_schemes_events.csv      one row per gold event: votes of every annotator, and per scheme
                                                     score and positive (True / False)
        results/tables/gold_schemes_metrics.csv     one row per scheme and detector
        results/tables/gold_schemes_annotators.csv  per annotator: marks, agreement weight, Dawid-Skene
                                                     sensitivity / specificity / log-likelihood ratios
        results/figures/gold_schemes.png            recall and strict precision of every detector per scheme
With the answers of data/gold/ the annotators are the anonymous codes expert-A ... expert-E; with the local answers
of scripts/07 the tables contain their names (do not version those).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from radem_fd import gold_schemes as gsc  # noqa: E402
from radem_fd import gold_set as gs  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402
from radem_fd.evaluation import sign_test_p  # noqa: E402
from radem_fd.utils import save_figure  # noqa: E402

PROB = ("certain", "probable")


def load_inputs(cfg: dict):
    """Gold events, marks with their votes, panels, pairwise agreement and answer key (scripts/18_gold_set.py)."""
    gdir = REPO_ROOT / "results" / "label_quiz" / "gold"
    if not (gdir / "gold_events.csv").exists():
        sys.exit("no gold set: run scripts/18_gold_set.py first")
    gold = pd.read_csv(gdir / "gold_events.csv")
    gold["onset"] = pd.to_datetime(gold["onset"], utc=True)
    marks = pd.read_csv(gdir / "gold_marks.csv")
    panels = pd.read_csv(gdir / "panels.csv")
    agr = pd.read_csv(gdir / "agreement.csv")
    key = gs.read_key(gs.key_path(cfg))
    return gold, marks, panels, agr, key


def check_majority(V: pd.DataFrame, gold: pd.DataFrame, pos: pd.Series) -> None:
    """Stop if the vote matrix does not give back the counts and the certain + probable events of the gold set."""
    g = gold.set_index("event_id")
    bad = ((V == 1).sum(axis=1) != g["n_marked"]) | (V.notna().sum(axis=1) != g["n_eligible"])
    if bad.any():
        sys.exit(f"vote matrix differs from gold_events.csv on events {list(bad[bad].index)}")
    if not (pos == g["level"].isin(PROB)).all():
        sys.exit("scheme 'majority' does not give the certain + probable events of the gold set")


def score_all(V, C, gold, agr, schemes):
    """Score and positive flag of every event under every scheme -> (events table, {scheme: positive})."""
    ev = gold[["event_id", "onset", "panel_id", "level", "n_marked", "n_eligible", "frac", "depth_pct",
               "onset_spread_h", "annotators"]].copy()
    for a in V.columns:
        ev[f"vote:{a}"] = V[a].to_numpy()
    pos_all = {}
    for name, spec in schemes:
        s = gsc.score_events(V, C, spec, agr)
        pos = gsc.is_positive(s, spec)
        if name == "majority":
            check_majority(V, gold, pos)
        ev[f"{name}_score"] = s.to_numpy()
        ev[name] = pos.to_numpy()
        pos_all[name] = pos
    return ev, pos_all


def annotator_table(V, C, agr) -> pd.DataFrame:
    """Per annotator: eligible events, marks, confidences, agreement weight and Dawid-Skene parameters."""
    _, par, pi = gsc.dawid_skene(V)
    w = gsc.agreement_weights(agr, V.columns)
    par["agreement_weight"] = par["annotator"].map(w)
    for c in ("sure", "probable", "unsure", "blank"):
        par[f"n_{c}"] = [int((C[a] == c).sum()) for a in par["annotator"]]
    par["ds_prevalence"] = pi
    return par


def detector_rows(name, spec, gold_s, cats, key, panels, gc, ref):
    """Metrics of every catalogue on the gold set of one scheme, and the paired recall difference with `ref`."""
    hits = {d: gs.event_lags(c["onset"], gold_s, key, panels, PROB, gc["match_tol_h"]).notna()
            for d, c in cats.items()}
    rows = []
    for d, c in cats.items():
        r, _ = gs.compare_catalogue(d, c["onset"], gold_s, key, panels, gc["match_tol_h"], gc["bootstrap"],
                                    gc["seed"])
        h, hr = hits[d].to_numpy(), hits[ref].to_numpy()
        x = np.r_[np.ones(int((h & ~hr).sum())), -np.ones(int((~h & hr).sum()))]
        rows.append({
            "scheme": name, "family": spec["family"], "detector": d,
            "n_positive": r["n_gold_probable+"], "n_minority": int((gold_s["level"] == "uncertain").sum()),
            "n_candidates": r["n_candidates"], "n_found": int(h.sum()),
            "recall": r["recall_probable+"], "recall_lo": r["recall_probable+_lo"],
            "recall_hi": r["recall_probable+_hi"],
            "precision_strict": r["precision_strict"], "precision_strict_lo": r["precision_strict_lo"],
            "precision_strict_hi": r["precision_strict_hi"], "precision_lenient": r["precision_lenient"],
            "onset_mae_h": r["onset_mae_h"], "onset_lag_median_h": r["onset_lag_median_h"],
            "reference": ref, "only_detector": int((h & ~hr).sum()), "only_reference": int((~h & hr).sum()),
            "recall_minus_reference": float(h.mean() - hr.mean()) if len(h) else np.nan,
            "p_paired": sign_test_p(x) if len(x) else np.nan})
    return rows


def changes(ev: pd.DataFrame, name: str) -> str:
    """Events added to / removed from the certain + probable events of the gold set by a scheme (onset dates)."""
    base, new = ev["level"].isin(PROB), ev[name].astype(bool)
    fmt = lambda m: ", ".join(ev.loc[m, "onset"].dt.strftime("%d/%m/%y")) or "-"  # noqa: E731
    return f"+[{fmt(new & ~base)}] -[{fmt(base & ~new)}]"


def figure(met: pd.DataFrame, det_cfg: dict, out: Path, dpi: int = 200) -> None:
    """Recall and strict precision (95 % bootstrap intervals) of every detector, one row per scheme."""
    import matplotlib.pyplot as plt
    schemes = list(dict.fromkeys(met["scheme"]))
    dets = list(dict.fromkeys(met["detector"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 0.24 * len(schemes) + 1.1), sharey=True)
    off = np.linspace(-0.3, 0.3, len(dets))
    for ax, col, title in zip(axes, ("recall", "precision_strict"), ("Recall on the positive events",
                                                                     "Strict precision")):
        for j, d in enumerate(dets):
            m = met[met["detector"] == d].set_index("scheme").reindex(schemes)
            y = np.arange(len(schemes)) + off[j]
            c = det_cfg.get(d, {})
            ax.errorbar(m[col], y, xerr=[m[col] - m[f"{col}_lo"], m[f"{col}_hi"] - m[col]], fmt=c.get("marker", "o"),
                        color=c.get("color", "k"), ms=3.5, lw=0.8, capsize=0, label=d)
        ax.set_title(title, fontsize=9)
        ax.set_xlim(-0.02, 1.02)
        ax.grid(axis="x", lw=0.4, color="0.85")
        ax.tick_params(labelsize=7)
    n_pos = met.drop_duplicates("scheme").set_index("scheme")["n_positive"].reindex(schemes)
    axes[0].set_yticks(np.arange(len(schemes)), [f"{s} ({n})" for s, n in n_pos.items()])
    axes[0].invert_yaxis()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, ncol=len(dets), fontsize=7, loc="upper center", frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    save_figure(fig, out, dpi, exts=("png",))


def main():
    """Scores of every scheme, detector metrics per scheme, annotator table and figure."""
    cfg = load_config()
    gc = cfg["gold"]
    det_cfg = cfg["figures"]["detectors"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", default=next(iter(det_cfg)), help="detector of the paired comparison")
    ap.add_argument("--no-figure", action="store_true")
    args = ap.parse_args()
    gold, marks, panels, agr, key = load_inputs(cfg)
    V, C = gsc.vote_matrix(marks, panels, gold)
    schemes = gsc.expand_schemes(gc["schemes"], V.columns)
    ev, pos_all = score_all(V, C, gold, agr, schemes)
    cats = {d: pd.read_csv(REPO_ROOT / c["catalogue"]) for d, c in det_cfg.items()}
    if args.reference not in cats:
        sys.exit(f"--reference {args.reference}: not in figures.detectors {list(cats)}")

    rows = []
    for name, spec in schemes:
        rows += detector_rows(name, spec, gsc.relabel(gold, pos_all[name]), cats, key, panels, gc, args.reference)
    met = pd.DataFrame(rows)
    ann = annotator_table(V, C, agr)

    tab = path(cfg, "tables_dir")
    ev.to_csv(tab / "gold_schemes_events.csv", index=False, float_format="%.3f")
    met.to_csv(tab / "gold_schemes_metrics.csv", index=False, float_format="%.3f")
    ann.to_csv(tab / "gold_schemes_annotators.csv", index=False, float_format="%.3f")
    if not args.no_figure:
        figure(met, det_cfg, path(cfg, "figures_dir") / "gold_schemes")

    pd.set_option("display.width", 220)
    print("Annotators:\n" + ann.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nPositive events per scheme (vs the certain + probable events of the gold set):")
    for name, _ in schemes:
        print(f"  {name:32s} {int(ev[name].sum()):2d}  {changes(ev, name)}")
    wide = met.pivot(index="scheme", columns="detector", values="recall").reindex([s for s, _ in schemes])
    wide.insert(0, "n_pos", met.drop_duplicates("scheme").set_index("scheme")["n_positive"])
    print("\nRecall on the positive events:\n" + wide.to_string(float_format=lambda v: f"{v:.2f}"))
    prec = met.pivot(index="scheme", columns="detector", values="precision_strict").reindex([s for s, _ in schemes])
    print("\nStrict precision:\n" + prec.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\n-> {tab / 'gold_schemes_events.csv'}, gold_schemes_metrics.csv, gold_schemes_annotators.csv")


if __name__ == "__main__":
    main()
