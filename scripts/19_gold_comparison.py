"""Step 19: compare detector catalogues with the gold set of the quiz (NOTES §6.3, §8).

For every catalogue (CSV with a column `onset`), inside the labelled parts of the checked panels:
recall on the certain / certain + probable / all gold events (one-to-one, onsets within +-`gold.match_tol_h`),
onset lag vs the gold onset (detector - gold), and precision: candidates near a certain / probable event (agreed),
near an uncertain one (minority) or with no mark near them (none). Bootstrap 95 % intervals.
Compare detectors at the same false-alarm rate (NOTES §7.4): a catalogue with a laxer threshold has a higher
recall and a lower precision by construction.

Usage (from the repo root), after scripts/18_gold_set.py:
    python scripts/19_gold_comparison.py                       # every results/tables/candidates_*.csv but *_low
    python scripts/19_gold_comparison.py results/tables/candidates_B2_gcr.csv path/to/m1_candidates.csv
Output: results/tables/gold_comparison.csv (one row per catalogue), results/tables/gold_matches.csv (one row
        per gold event and catalogue: matched, detector onset, lag)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from radem_fd import gold_set as gs  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config, path  # noqa: E402


def main():
    """Recall, precision and onset error of every catalogue against the gold set."""
    cfg = load_config()
    gc = cfg["gold"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("catalogues", type=Path, nargs="*")
    ap.add_argument("--tol-h", type=float, default=gc["match_tol_h"])
    args = ap.parse_args()
    gdir = REPO_ROOT / "results" / "label_quiz" / "gold"
    if not (gdir / "gold_events.csv").exists():
        sys.exit("no gold set: run scripts/18_gold_set.py first")
    gold = pd.read_csv(gdir / "gold_events.csv", parse_dates=["onset"])
    gold["onset"] = pd.to_datetime(gold["onset"], utc=True)
    panels = pd.read_csv(gdir / "panels.csv")
    key = gs.read_key(REPO_ROOT / "results" / "label_quiz" / f"label_quiz_{cfg['label_quiz']['version']}_key.csv")
    tab = path(cfg, "tables_dir")
    cats = args.catalogues or sorted(p for p in tab.glob("candidates_*.csv") if not p.stem.endswith("_low"))
    if not cats:
        sys.exit("no catalogues")

    res, per = [], []
    for f in cats:
        c = pd.read_csv(f)
        if "onset" not in c.columns:
            print(f"skip {f}: no column onset")
            continue
        name = Path(f).stem.replace("candidates_", "")
        r, p = gs.compare_catalogue(name, c["onset"], gold, key, panels, args.tol_h, gc["bootstrap"], gc["seed"])
        res.append(r)
        per.append(p)
    out = pd.DataFrame(res)
    out.to_csv(tab / "gold_comparison.csv", index=False, float_format="%.3f")
    if per:
        pd.concat(per, ignore_index=True).to_csv(tab / "gold_matches.csv", index=False)
    pd.set_option("display.width", 220)
    show = ["detector", "n_candidates", "recall_certain", "recall_probable+", "recall_probable+_lo",
            "recall_probable+_hi", "recall_all", "precision_strict", "precision_strict_lo", "precision_strict_hi",
            "precision_lenient", "n_none", "onset_lag_median_h", "onset_mae_h"]
    print(f"gold events: {gold['level'].value_counts().to_dict()}; match within +-{args.tol_h:.0f} h\n")
    print(out[show].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n-> {tab / 'gold_comparison.csv'}, {tab / 'gold_matches.csv'}")


if __name__ == "__main__":
    main()
