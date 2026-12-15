"""Answers of the labelling quiz (scripts/06_label_quiz.py), collected online or as downloaded CSV files.

Online: the page sends its rows to the Apps Script collector (scripts/apps_script/label_quiz_collector.gs), which adds
`received_utc` and `submission_id` in front of the CSV columns; scripts/07_fetch_quiz_answers.py downloads them.
Manual fallback: the CSV downloaded from the page ("Download answers"), e-mailed by the annotator.
An annotator can send more than once (or send and also e-mail the CSV): only the last send counts. The page keeps
the same `submission_id` when it sends again (browser storage), so a send is identified by its `received_utc`.
Onset and minimum are in hours from the panel start; dates come from the key file.
"""
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = ["received_utc", "submission_id", "record_type", "quiz_version", "annotator", "panel_id"]
# emptied in the public copy of the answers: free text and details that may name or identify an annotator
PRIVATE = ("received_utc", "submission_id", "background", "years_fd", "acknowledge", "panel_comment", "note",
           "exported_utc")


def annotator_key(name, aliases=None) -> str:
    """Annotator identity for de-duplication: case and spaces do not matter.

    Args:
        name: name as typed by the annotator.
        aliases: {name typed: name it stands for} (config label_quiz.annotator_aliases), e.g. a second send of the
            same person under another name.
    Returns:
        Normalised name.
    """
    key = re.sub(r"\s+", " ", str(name)).strip().lower()
    alias = {annotator_key(k): v for k, v in (aliases or {}).items()}
    return annotator_key(alias[key]) if key in alias else key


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


def latest_submissions(df: pd.DataFrame, aliases=None) -> pd.DataFrame:
    """Only the rows of the last send of each annotator (by received time): an annotator may send more than once.
    A send is one `received_utc`, not one `submission_id`: the page re-sends under the same id (module docstring),
    and keeping the whole id would count the marks of the old and the new send together.

    Args:
        df: answers (`read_collector_csv` / `read_manual_csv`).
        aliases: see `annotator_key`; the rows of an alias take the name it stands for.
    Returns:
        The rows of the last sends.
    """
    if df.empty:
        return df.copy()
    t = pd.to_datetime(df["received_utc"], utc=True, format="ISO8601", errors="coerce")
    # seconds since 1970 as the sort key; no time (manual file without exported_utc) = oldest. A float key instead
    # of filling NaT with a Timestamp, which pandas does not accept for every datetime resolution
    key = pd.Series([x.timestamp() if pd.notna(x) else -np.inf for x in t], index=df.index)
    who = df["annotator"].map(lambda n: annotator_key(n, aliases))
    last = key.groupby(who).transform("max")
    out = df[key == last].copy()
    names = {annotator_key(k): v for k, v in (aliases or {}).items()}
    out["annotator"] = [names.get(annotator_key(n), n) for n in out["annotator"]]
    return out.reset_index(drop=True)


def summary(df: pd.DataFrame, aliases=None) -> pd.DataFrame:
    """Per annotator: sends received, panels checked and FDs marked in the last send.

    Args:
        df: all the answers.
        aliases: see `annotator_key`.
    Returns:
        annotator, submissions, received_utc, panels_checked, panels, fd_marked.
    """
    if df.empty:
        return pd.DataFrame(columns=["annotator", "submissions", "received_utc", "panels_checked", "panels", "fd_marked"])
    last = latest_submissions(df, aliases)
    who_all = df["annotator"].map(lambda n: annotator_key(n, aliases))
    rows = []
    for who, g in last.groupby(last["annotator"].map(annotator_key)):
        panels = g[g["record_type"] == "panel"]
        rows.append({"annotator": g["annotator"].iloc[0], "submissions": df.loc[who_all == who, "received_utc"].nunique(),
                     "received_utc": g["received_utc"].iloc[0], "panels_checked": int((panels["panel_status"] != "not_checked").sum()),
                     "panels": len(panels), "fd_marked": int((g["record_type"] == "event").sum())})
    return pd.DataFrame(rows)


def anonymise(answers: pd.DataFrame, team, seed: int = 0) -> pd.DataFrame:
    """Answers without the annotators' names, for the public copy in the repository (config gold.public_dir).

    The experts become expert-A, expert-B, ... (order drawn with `seed`, not alphabetical), the team members
    team-1, team-2, ... (alphabetical); the columns of PRIVATE are emptied.

    Args:
        answers: last submission of each annotator (`latest_submissions`).
        team: names of the team members (config label_quiz.team).
        seed: seed of the order of the expert letters.
    Returns:
        The same rows, with the new names.
    """
    who = answers["annotator"].map(annotator_key)
    team_keys = sorted({annotator_key(n) for n in team or []} & set(who))
    experts = sorted(set(who) - set(team_keys))
    order = np.random.default_rng(seed).permutation(len(experts))
    names = {experts[i]: f"expert-{chr(65 + k)}" for k, i in enumerate(order)}
    names.update({n: f"team-{k + 1}" for k, n in enumerate(team_keys)})
    out = answers.copy()
    out["annotator"] = who.map(names)
    for c in PRIVATE:
        if c in out:
            out[c] = ""
    return out
