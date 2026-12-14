"""Step 18: gold set = consensus of the labelling-quiz answers (NOTES §6.3 layer 3, "Aggregation").

Usage (from the repo root):
    python scripts/18_gold_set.py
    python scripts/18_gold_set.py --answers results/label_quiz/answers/label_quiz_v1.3_answers.csv   # other files
Input : data/gold/label_quiz_<version>_answers_anonymous.csv (versioned, one per version in config `gold.versions`),
        or, if it is missing, results/label_quiz/answers/label_quiz_<version>_answers.csv (scripts/07, with names);
        key file data/gold/label_quiz_<label_quiz.version>_key.csv (or results/label_quiz/, `gold_set.key_path`)
Output: results/label_quiz/gold/gold_events.csv   one row per event: onset (median), level certain / probable /
                                                  uncertain, frac (soft label), n_marked / n_eligible, spread ...
        results/label_quiz/gold/gold_marks.csv    every mark with its event_id and `vote`
        results/label_quiz/gold/panels.csv        status of every panel for every annotator
        results/label_quiz/gold/agreement.csv     pairwise agreement (event F1, panel kappa)
From the local answers the outputs contain the annotators' names: results/ is not versioned. After this step:
scripts/19_gold_comparison.py, and `scripts/10_build_dataset.py --gold results/label_quiz/gold/gold_events.csv`
(windows close to gold events must not train a model tested on them, NOTES §6.3).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from radem_fd import gold_set as gs  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config  # noqa: E402


def main():
    """Merge the answers of every quiz version into the gold events and the agreement table."""
    cfg = load_config()
    gc = cfg["gold"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--answers", type=Path, nargs="*", default=None)
    args = ap.parse_args()
    qdir = REPO_ROOT / "results" / "label_quiz"
    files = args.answers or [gs.answers_path(cfg, v) for v in gc["versions"]]
    found = [f for f in files if Path(f).exists()]
    for f in files:
        if not Path(f).exists():
            print(f"missing {f} (scripts/07_fetch_quiz_answers.py --version ...)")
    if not found:
        sys.exit("no answer files")
    answers = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False) for f in found], ignore_index=True)
    print("answers: " + ", ".join(str(Path(f).relative_to(REPO_ROOT)) for f in found))
    key = gs.read_key(gs.key_path(cfg))

    marks, panels = gs.answer_tables(answers, key)
    ex = gc.get("exclude_annotators") or []
    if ex:
        present = sorted(set(ex) & set(panels["annotator"]))
        marks, panels = gs.exclude_annotators(marks, panels, ex)
        print(f"excluded annotators (config gold.exclude_annotators): {present or 'none of ' + str(ex) + ' in the answers'}")
    gold, marks = gs.consensus(marks, panels, key, gc["cluster_tol_h"], gc["min_annotators"])
    agr = gs.agreement(marks, panels, gc["cluster_tol_h"])

    out = qdir / "gold"
    out.mkdir(parents=True, exist_ok=True)
    gold.to_csv(out / "gold_events.csv", index=False)
    marks.to_csv(out / "gold_marks.csv", index=False)
    panels.to_csv(out / "panels.csv", index=False)
    agr.to_csv(out / "agreement.csv", index=False, float_format="%.3f")

    pd.set_option("display.width", 200)
    chk = panels.groupby("annotator").agg(panels_checked=("checked", "sum"), panels=("checked", "size"))
    chk["fd_marked"] = marks.groupby("annotator").size()
    print(chk.fillna(0).astype(int).to_string())
    print(f"\n{len(gold)} gold events: " + ", ".join(f"{n} {lev}" for lev, n in gold["level"].value_counts().items()))
    if len(gold):
        print(gold[["event_id", "onset", "level", "n_marked", "n_eligible", "n_sure", "n_unsure", "onset_spread_h",
                    "depth_pct", "two_step_frac", "sep_before_frac"]].to_string(index=False))
        wide = gold[gold["onset_spread_h"] > gc["cluster_tol_h"]]
        if len(wide):
            print(f"\nTo discuss together (onsets spread over > {gc['cluster_tol_h']} h, or the same annotator "
                  f"marked twice): events {sorted(set(wide['event_id']) | set(gold.loc[gold['extra_marks'] > 0, 'event_id']))}")
    if len(agr):
        print("\nPairwise agreement:\n" + agr.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
