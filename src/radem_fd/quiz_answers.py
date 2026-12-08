"""Answers of the labelling quiz (scripts/06_label_quiz.py), collected online or as downloaded CSV files.

Online: the page sends its rows to the Apps Script collector (scripts/apps_script/label_quiz_collector.gs), which adds
`received_utc` and `submission_id` in front of the CSV columns; scripts/07_fetch_quiz_answers.py downloads them.
Manual fallback: the CSV downloaded from the page ("Download answers"), e-mailed by the annotator.
An annotator can send more than once (or send and also e-mail the CSV): only the last submission counts.
Onset and minimum are in hours from the panel start; dates come from the key file (NOTES §6.3).
"""
import io
import re
from pathlib import Path

import pandas as pd

REQUIRED = ["received_utc", "submission_id", "record_type", "quiz_version", "annotator", "panel_id"]


def annotator_key(name) -> str:
    """Annotator identity for de-duplication: case and spaces do not matter.

    Args:
        name: name as typed by the annotator.
    Returns:
        Normalised name.
    """
    return re.sub(r"\s+", " ", str(name)).strip().lower()


def _check(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """The table, if it has every REQUIRED column (ValueError otherwise)."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{source}: missing columns {missing}")
    return df


def read_collector_csv(text: str) -> pd.DataFrame:
    """Answers exported by the online collector (doGet of the Apps Script).

    Args:
        text: CSV text.
    Returns:
        The rows, all as strings.
    Raises:
        ValueError: the collector answered with an error (JSON) or a required column is missing.
    """
    if text.lstrip().startswith("{"):
        raise ValueError(f"collector answered {text.strip()[:200]}")
    df = pd.read_csv(io.StringIO(text.lstrip("﻿")), dtype=str, keep_default_na=False)
    return _check(df, "collector")


def read_manual_csv(paths) -> pd.DataFrame:
    """CSV files downloaded from the page and e-mailed by the annotators; the file name stands for the submission,
    exported_utc for its time.

    Args:
        paths: CSV files.
    Returns:
        The rows of all files, all as strings.
    """
    frames = []
    for p in map(Path, paths):
        df = pd.read_csv(p, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        df.insert(0, "submission_id", "file:" + p.name)
        df.insert(0, "received_utc", df["exported_utc"] if "exported_utc" in df else "")
        frames.append(_check(df, str(p)))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=REQUIRED)


def latest_submissions(df: pd.DataFrame) -> pd.DataFrame:
    """Only the rows of the last submission of each annotator (by received time): an annotator may send more than
    once.

    Args:
        df: answers (`read_collector_csv` / `read_manual_csv`).
    Returns:
        The rows of the last submissions.
    """
    if df.empty:
        return df.copy()
    t = pd.to_datetime(df["received_utc"], utc=True, format="ISO8601", errors="coerce")
    sub = (pd.DataFrame({"who": df["annotator"].map(annotator_key), "sid": df["submission_id"], "t": t})
           .groupby(["who", "sid"], as_index=False)["t"].max()
           .sort_values("t", na_position="first").groupby("who").tail(1))
    keep = set(zip(sub["who"], sub["sid"]))
    mask = [(w, s) in keep for w, s in zip(df["annotator"].map(annotator_key), df["submission_id"])]
    return df[mask].reset_index(drop=True)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per annotator: submissions received, panels checked and FDs marked in the last submission.

    Args:
        df: all the answers.
    Returns:
        annotator, submissions, received_utc, panels_checked, panels, fd_marked.
    """
    if df.empty:
        return pd.DataFrame(columns=["annotator", "submissions", "received_utc", "panels_checked", "panels", "fd_marked"])
    last = latest_submissions(df)
    who_all = df["annotator"].map(annotator_key)
    rows = []
    for who, g in last.groupby(last["annotator"].map(annotator_key)):
        panels = g[g["record_type"] == "panel"]
        rows.append({"annotator": g["annotator"].iloc[0], "submissions": df.loc[who_all == who, "submission_id"].nunique(),
                     "received_utc": g["received_utc"].iloc[0], "panels_checked": int((panels["panel_status"] != "not_checked").sum()),
                     "panels": len(panels), "fd_marked": int((g["record_type"] == "event").sum())})
    return pd.DataFrame(rows)
