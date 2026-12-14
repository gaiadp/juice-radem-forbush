"""Step 7: collect the answers of the labelling quiz (scripts/06_label_quiz.py) in one CSV.

Usage (from the repo root):  python scripts/07_fetch_quiz_answers.py [--version v1.2] [--no-online]
Input : the online collector (config `label_quiz.collector_url` + `export_token`, both in config/local.yaml;
        scripts/apps_script/label_quiz_collector.gs) and/or the CSV files e-mailed by annotators, saved in
        results/label_quiz/answers/manual/ (fallback when sending from the page failed)
Output: results/label_quiz/answers/label_quiz_<version>_collected_<UTC time>.csv  (raw copy of the collector)
        results/label_quiz/answers/label_quiz_<version>_answers.csv  (last submission of each annotator)
        with --anonymise also data/gold/label_quiz_<version>_answers_anonymous.csv (names replaced, free text
        removed: `quiz_answers.anonymise`) and a copy of the key file: the versioned input of scripts/18_gold_set.py
The answers contain the annotators' names: results/ is not versioned, keep them there.
"""
import argparse
import shutil
import sys
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from radem_fd import quiz_answers as qa  # noqa: E402
from radem_fd.config import REPO_ROOT, load_config  # noqa: E402


def fetch(url: str, token: str, version: str) -> str:
    """Answers of one quiz version from the Apps Script collector.

    Args:
        url: collector URL; token: export token; version: quiz version.
    Returns:
        The CSV text (or the error message of the collector).
    """
    q = urllib.parse.urlencode({"version": version, "token": token})
    with urllib.request.urlopen(f"{url}?{q}", timeout=60) as r:  # Apps Script redirects once: urllib follows it
        return r.read().decode("utf-8")


def main():
    """Collect the answers of one quiz version (online collector and answers/manual/) into one CSV."""
    cfg = load_config()
    qc = cfg["label_quiz"]
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", default=qc["version"])
    ap.add_argument("--no-online", action="store_true", help="only the CSV files in answers/manual/")
    ap.add_argument("--anonymise", action="store_true", help="also write the public copy (config gold.public_dir)")
    args = ap.parse_args()
    out_dir = REPO_ROOT / "results" / "label_quiz" / "answers"
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    url, token = qc.get("collector_url", ""), qc.get("export_token", "")
    if not args.no_online and url and token:
        text = fetch(url, token, args.version)
        stamp = pd.Timestamp.now(tz="UTC").strftime("%Y%m%d_%H%M")
        raw = out_dir / f"label_quiz_{args.version}_collected_{stamp}.csv"
        raw.write_text(text, encoding="utf-8")
        frames.append(qa.read_collector_csv(text))
        print(f"Collector: {len(frames[-1])} rows -> {raw}")
    elif not args.no_online:
        print("No collector_url / export_token in config/local.yaml: only the manual CSV files are used.")
    manual = sorted((out_dir / "manual").glob(f"*_{args.version}.csv"))
    if manual:
        frames.append(qa.read_manual_csv(manual))
        print(f"Manual CSV files: {len(manual)}")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=qa.REQUIRED)
    df = df[df["quiz_version"] == args.version]
    if df.empty:
        print(f"No answers for quiz {args.version} yet.")
        return
    aliases = qc.get("annotator_aliases") or {}
    last = qa.latest_submissions(df, aliases)
    out = out_dir / f"label_quiz_{args.version}_answers.csv"
    last.to_csv(out, index=False)
    print(qa.summary(df, aliases).to_string(index=False))
    print(f"Saved {out} (last submission of each annotator). Merge with label_quiz_{args.version}_key.csv for the dates.")
    if args.anonymise:
        pub = REPO_ROOT / cfg["gold"]["public_dir"]
        pub.mkdir(parents=True, exist_ok=True)
        anon = pub / f"label_quiz_{args.version}_answers_anonymous.csv"
        qa.anonymise(last, qc.get("team")).to_csv(anon, index=False)
        key = REPO_ROOT / "results" / "label_quiz" / f"label_quiz_{args.version}_key.csv"
        shutil.copyfile(key, pub / key.name)
        print(f"Saved {anon} and {key.name} (no names, no free text: these are versioned)")


if __name__ == "__main__":
    main()
