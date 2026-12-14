"""Gold set from the labelling quiz (NOTES §6.3, layer 3) and comparison of the detector catalogues with it.

1. Answers -> absolute times: onset and minimum of every marked FD are hours from the panel start (`t0` of the
   key file). Only the last submission of each annotator counts (`quiz_answers.latest_submissions`).
2. Consensus: the onsets of all annotators are sorted and chained (a new event starts when the gap to the previous
   onset is > `cluster_tol_h`). Each annotator votes at most once per event (the mark closest to the median onset).
   Votes are counted only among the annotators who checked the panel of the event (`n_eligible`).
   A mark with its onset before the earliest minimum of the current event also joins it (same decrease, onset
   put at different points of the main phase). Confidence left blank = not given (not "unsure").
   Levels (NOTES §6.3 "Aggregation"): *certain* = every eligible annotator marked it, none with "unsure", and at
   least `min_annotators` eligible; *probable* = more than half; *uncertain* = the rest. `frac` = soft label.
   Onset / minimum / depth = medians of the marks; `onset_spread_h` = max - min of the marked onsets.
3. Comparison of a catalogue (column `onset`) with the gold events, only inside the labelled parts of the panels:
   recall per level (one-to-one matching within +-`match_tol_h`), and every candidate classified as
   *agreed* (near a certain / probable event), *minority* (near an uncertain one) or *none* (no annotator marked
   anything near it) -> precision strict = agreed / candidates, lenient = (agreed + minority) / candidates.
   Bootstrap 95 % intervals (events resampled for the recall, candidates for the precision).
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from . import quiz_answers as qa
from .config import REPO_ROOT
from .evaluation import match_events

H = pd.Timedelta("1h")
CONFIDENCES = ("sure", "probable", "unsure")
TAGS = ("two_step", "sep_before")
LEVELS = {"certain": ("certain",), "probable+": ("certain", "probable"), "all": ("certain", "probable", "uncertain")}


# ---------------------------------------------------------------------------------------------- answers
def answers_path(cfg: dict, version: str) -> Path:
    """Answer file of one quiz version: the anonymised copy in config gold.public_dir (versioned) if it exists,
    otherwise the local file of scripts/07_fetch_quiz_answers.py (with the annotators' names, never versioned).

    Args:
        cfg: configuration; version: quiz version.
    Returns:
        Path of the answer file.
    """
    public = REPO_ROOT / cfg["gold"]["public_dir"] / f"label_quiz_{version}_answers_anonymous.csv"
    return public if public.exists() else REPO_ROOT / "results" / "label_quiz" / "answers" / f"label_quiz_{version}_answers.csv"


def key_path(cfg: dict) -> Path:
    """Key file of the quiz (panel codes -> dates): the copy in config gold.public_dir if it exists, otherwise the
    one written by scripts/06_label_quiz.py in results/label_quiz/.

    Args:
        cfg: configuration.
    Returns:
        Path of the key file.
    """
    name = f"label_quiz_{cfg['label_quiz']['version']}_key.csv"
    public = REPO_ROOT / cfg["gold"]["public_dir"] / name
    return public if public.exists() else REPO_ROOT / "results" / "label_quiz" / name


def read_key(path) -> pd.DataFrame:
    """Key file of the quiz: panel code -> dates.

    Args:
        path: label_quiz_<version>_key.csv (scripts/06_label_quiz.py).
    Returns:
        One row per panel: panel_id, t0 (panel start, UTC) and [label_t0, label_t1) (labelled part).
    """
    k = pd.read_csv(path)
    for c in ("t0", "label_t0", "label_t1", "t1"):
        k[c] = pd.to_datetime(k[c], utc=True)
    return k.rename(columns={"id": "panel_id"})


def answer_tables(answers: pd.DataFrame, key: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Last submission of each annotator as tables of marks and of panels.

    Args:
        answers: answer table of the quiz (`quiz_answers`).
        key: `read_key`.
    Returns:
        marks : annotator, panel_id, onset, t_min, depth_pct, confidence, two_step, sep_before, note (absolute UTC
                times; marks with the onset outside the labelled part of their panel are dropped);
        panels: annotator, panel_id, status (fd_marked / no_fd / not_checked), checked (bool).
    """
    last = qa.latest_submissions(answers)
    who = last["annotator"].map(lambda s: " ".join(str(s).split()))
    last = last.assign(annotator=who)
    kp = key.set_index("panel_id")
    unknown = set(last["panel_id"]) - set(kp.index)
    if unknown:
        raise ValueError(f"panel codes not in the key file: {sorted(unknown)[:5]}")

    p = last[last["record_type"] == "panel"][["annotator", "panel_id", "panel_status"]].rename(
        columns={"panel_status": "status"})
    ev = last[last["record_type"] == "event"]
    # an annotator who marked an FD in a panel has checked it, whatever the panel row says
    extra = ev[["annotator", "panel_id"]].drop_duplicates().assign(status="fd_marked")
    p = (pd.concat([p, extra]).sort_values("status").drop_duplicates(["annotator", "panel_id"], keep="first")
         .reset_index(drop=True))  # "fd_marked" < "no_fd" < "not_checked"
    p["checked"] = p["status"] != "not_checked"

    ev = ev.reset_index(drop=True)
    t0 = ev["panel_id"].map(kp["t0"])
    num = lambda c: pd.to_numeric(ev[c], errors="coerce")  # noqa: E731
    tags = ev["tags"].fillna("").astype(str).str.split(";")
    marks = pd.DataFrame({
        "annotator": ev["annotator"], "panel_id": ev["panel_id"],
        "onset": t0 + pd.to_timedelta(num("onset_h"), unit="h"),
        "t_min": t0 + pd.to_timedelta(num("minimum_h"), unit="h"),
        "depth_pct": num("depth_auto_pct"),
        "confidence": ev["confidence"].fillna("").str.strip().str.lower(),
        **{t: tags.map(lambda xs, t=t: t in xs) for t in TAGS},
        "note": ev["note"].fillna("")})
    lo = marks["panel_id"].map(kp["label_t0"])
    hi = marks["panel_id"].map(kp["label_t1"])
    inside = marks["onset"].notna() & (marks["onset"] >= lo) & (marks["onset"] < hi)
    return marks[inside].sort_values("onset").reset_index(drop=True), p


def exclude_annotators(marks: pd.DataFrame, panels: pd.DataFrame, names) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Marks and panels without some annotators (config `gold.exclude_annotators`, e.g. team members who are not blind
    to the detectors): their marks do not vote and their panels do not count as checked. Names are compared with
    the same whitespace normalisation as `answer_tables`.

    Args:
        marks, panels: `answer_tables`.
        names: annotators to leave out (empty = none).
    Returns:
        marks, panels without them.
    """
    ex = {" ".join(str(s).split()) for s in names or []}
    if not ex:
        return marks, panels
    return (marks[~marks["annotator"].isin(ex)].reset_index(drop=True),
            panels[~panels["annotator"].isin(ex)].reset_index(drop=True))


# -------------------------------------------------------------------------------------------- consensus
def cluster_marks(onsets, t_mins, tol_h: float) -> np.ndarray:
    """Cluster id of every mark. Marks sorted by onset; a mark joins the current event if its onset is within tol_h of
    the previous onset, or before the earliest minimum marked in the event (annotators who put the onset of the
    same decrease at different points of its main phase).

    Args:
        onsets, t_mins: onset and minimum of every mark (any order).
        tol_h: chaining distance (hours).
    Returns:
        Cluster ids in input order.
    """
    on = pd.Series(pd.to_datetime(pd.Series(onsets), utc=True).to_numpy())
    mn = pd.Series(pd.to_datetime(pd.Series(t_mins), utc=True).to_numpy())
    order = np.argsort(on.to_numpy(), kind="stable")
    cid = np.empty(len(on), dtype=int)
    k, prev, first_min = -1, None, None
    for i in order:
        t = on.iloc[i]
        if prev is None or not ((t - prev) / H <= tol_h or (pd.notna(first_min) and t < first_min)):
            k, first_min = k + 1, pd.NaT
        m = mn.iloc[i]
        if pd.notna(m) and (pd.isna(first_min) or m < first_min):
            first_min = m
        cid[i], prev = k, t
    return cid


def panel_of(times, key: pd.DataFrame) -> np.ndarray:
    """Panel whose labelled part contains each time.

    Args:
        times: times; key: `read_key`.
    Returns:
        Panel codes ('' if none).
    """
    t = pd.DatetimeIndex(times)
    out = np.full(len(t), "", dtype=object)
    for _, r in key.iterrows():
        out[(t >= r["label_t0"]) & (t < r["label_t1"])] = r["panel_id"]
    return out


def consensus(marks: pd.DataFrame, panels: pd.DataFrame, key: pd.DataFrame, cluster_tol_h: float = 24,
              min_annotators: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gold events from the marks of all annotators (module docstring, step 2).

    Args:
        marks, panels: `answer_tables` (after `exclude_annotators`).
        key: `read_key`.
        cluster_tol_h: chaining distance of `cluster_marks` (hours).
        min_annotators: smallest number of eligible annotators of a certain event.
    Returns:
        gold: one row per cluster of marks: event_id, onset, panel_id, level (certain / probable / uncertain),
        n_marked, n_eligible, frac (soft label), n_<confidence>, onset_spread_h, t_min, depth_pct, <tag>_frac,
        extra_marks, annotators;
        marks: the marks with their event_id and vote flag (one vote per annotator and event).
    """
    m = marks.copy()
    if m.empty:
        return pd.DataFrame(columns=["event_id", "onset", "level", "frac"]), m.assign(event_id=[], vote=[])
    m["event_id"] = cluster_marks(m["onset"], m["t_min"], cluster_tol_h)
    med = m.groupby("event_id")["onset"].transform(lambda s: pd.DatetimeIndex(s).sort_values()[len(s) // 2])
    m["dist_h"] = ((m["onset"] - med).abs() / H).to_numpy()
    m = m.sort_values(["event_id", "annotator", "dist_h"])
    m["vote"] = ~m.duplicated(["event_id", "annotator"])  # one vote per annotator: closest mark to the median

    checked = panels[panels["checked"]].groupby("panel_id")["annotator"].agg(set)
    rows = []
    for eid, g in m.groupby("event_id"):
        v = g[g["vote"]]
        onset = pd.DatetimeIndex(v["onset"]).sort_values()[len(v) // 2] if len(v) % 2 else \
            pd.DatetimeIndex(v["onset"]).sort_values()[len(v) // 2 - 1:len(v) // 2 + 1].mean()
        pid = panel_of([onset], key)[0]
        eligible = set(checked.get(pid, set())) | set(v["annotator"])
        n_el, n_mk = len(eligible), len(v)
        conf = v["confidence"]
        if n_mk == n_el and n_el >= min_annotators and not (conf == "unsure").any():   # blank = not given
            level = "certain"
        elif n_mk > n_el / 2:
            level = "probable"
        else:
            level = "uncertain"
        rows.append({
            "event_id": int(eid), "onset": onset, "panel_id": pid, "level": level,
            "n_marked": n_mk, "n_eligible": n_el, "frac": n_mk / n_el,
            **{f"n_{c}": int((conf == c).sum()) for c in CONFIDENCES},
            "onset_spread_h": float((v["onset"].max() - v["onset"].min()) / H),
            "t_min": pd.DatetimeIndex(v["t_min"].dropna()).sort_values()[len(v["t_min"].dropna()) // 2]
            if v["t_min"].notna().any() else pd.NaT,
            "depth_pct": float(v["depth_pct"].median()),
            **{f"{t}_frac": float(v[t].mean()) for t in TAGS},
            "extra_marks": int((~g["vote"]).sum()),   # same annotator marked twice: two steps or a split
            "annotators": ";".join(sorted(v["annotator"]))})
    gold = pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)
    return gold, m.drop(columns="dist_h").sort_values("onset").reset_index(drop=True)


def agreement(marks: pd.DataFrame, panels: pd.DataFrame, tol_h: float = 24) -> pd.DataFrame:
    """Pairwise agreement of the annotators on the panels both checked.

    Args:
        marks, panels: `answer_tables`.
        tol_h: matching tolerance of the onsets (hours).
    Returns:
        One row per pair: annotator_a, annotator_b, panels_both, fd_a, fd_b, fd_matched, event_f1 (one-to-one onsets
        within tol_h), panel_agreement and panel_kappa (Cohen's kappa of the panel answer "at least one FD here").
    """
    ann = sorted(panels["annotator"].unique())
    st = panels[panels["checked"]].set_index(["annotator", "panel_id"])["status"]
    rows = []
    for a, b in combinations(ann, 2):
        pa = set(st.loc[a].index) if a in st.index.get_level_values(0) else set()
        pb = set(st.loc[b].index) if b in st.index.get_level_values(0) else set()
        both = sorted(pa & pb)
        if not both:
            continue
        ea = marks[(marks["annotator"] == a) & marks["panel_id"].isin(both)]["onset"]
        eb = marks[(marks["annotator"] == b) & marks["panel_id"].isin(both)]["onset"]
        tp = int(match_events(eb, ea, tol_h)["det_time"].notna().sum()) if len(ea) and len(eb) else 0
        ya = np.array([st[(a, p)] == "fd_marked" for p in both])
        yb = np.array([st[(b, p)] == "fd_marked" for p in both])
        po = float((ya == yb).mean())
        pe = float(ya.mean() * yb.mean() + (1 - ya.mean()) * (1 - yb.mean()))
        rows.append({"annotator_a": a, "annotator_b": b, "panels_both": len(both), "fd_a": len(ea), "fd_b": len(eb),
                     "fd_matched": tp, "event_f1": 2 * tp / (len(ea) + len(eb)) if len(ea) + len(eb) else np.nan,
                     "panel_agreement": po, "panel_kappa": (po - pe) / (1 - pe) if pe < 1 else np.nan})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------- comparison
def labelled_mask(times, key: pd.DataFrame, panels: pd.DataFrame) -> np.ndarray:
    """Times inside the labelled part of a panel checked by at least one annotator (only there can a candidate be
    compared with the gold set).

    Args:
        times: times; key: `read_key`; panels: `answer_tables`.
    Returns:
        Boolean array.
    """
    ok = set(panels.loc[panels["checked"], "panel_id"])
    return np.isin(panel_of(times, key), list(ok))


def classify_candidates(onsets, gold: pd.DataFrame, tol_h: float) -> pd.DataFrame:
    """Class of every candidate against the gold set (module docstring, step 3).

    Args:
        onsets: candidate onsets; gold: gold events (`consensus`).
        tol_h: matching tolerance (hours).
    Returns:
        onset, gold_event_id, gold_level, lag_h of the nearest gold event within tol_h (any level), class: agreed
        (certain / probable event), minority (uncertain event) or none.
    """
    t = pd.DatetimeIndex(onsets)
    g = gold.sort_values("onset")
    gt = pd.DatetimeIndex(g["onset"])
    rows = []
    for x in t:
        if len(gt):
            lag = (x - gt) / H
            j = int(np.argmin(np.abs(lag)))
            near = abs(lag[j]) <= tol_h
        else:
            near = False
        lev = g["level"].iloc[j] if near else ""
        rows.append({"onset": x, "gold_event_id": int(g["event_id"].iloc[j]) if near else -1,
                     "gold_level": lev, "lag_h": float(lag[j]) if near else np.nan,
                     "class": "agreed" if lev in ("certain", "probable") else ("minority" if lev else "none")})
    return pd.DataFrame(rows, columns=["onset", "gold_event_id", "gold_level", "lag_h", "class"])


def _ci(values: np.ndarray, rng, n_boot: int) -> tuple[float, float]:
    """Bootstrap 95 % interval of the mean of `values` (NaN without values)."""
    if len(values) == 0:
        return np.nan, np.nan
    b = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    return float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975))


def event_lags(onsets, gold: pd.DataFrame, key: pd.DataFrame, panels: pd.DataFrame,
               levels=LEVELS["probable+"], tol_h: float = 48) -> pd.Series:
    """Signed onset error of a catalogue on every gold event of the given levels, with the matching of
    `compare_catalogue` (candidates inside the labelled parts, one-to-one within tol_h): the errors behind its
    onset MAE, one per event, so that two catalogues can be compared on the same events.

    Args:
        onsets: candidate onsets; gold: gold events (`consensus`); key: `read_key`; panels: `answer_tables`.
        levels: levels of the gold events kept; tol_h: matching tolerance (hours).
    Returns:
        lag_h = detector onset - gold onset (hours) indexed by event_id, NaN where the event is missed.
    """
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(onsets), utc=True)).sort_values()
    t = t[labelled_mask(t, key, panels)]
    g = gold[gold["level"].isin(levels)].sort_values("onset")
    m = match_events(t, g["onset"], tol_h) if len(g) else pd.DataFrame(columns=["lag_h"])
    return pd.Series(m["lag_h"].to_numpy(dtype=float), index=g["event_id"].to_numpy(), name="lag_h")


def compare_catalogue(name: str, onsets, gold: pd.DataFrame, key: pd.DataFrame, panels: pd.DataFrame,
                      tol_h: float = 48, n_boot: int = 2000, seed: int = 0) -> tuple[dict, pd.DataFrame]:
    """Metrics of one catalogue against the gold set, with the candidates inside the labelled parts only.

    Args:
        name: catalogue name; onsets: its onsets.
        gold: gold events; key: `read_key`; panels: `answer_tables`.
        tol_h: matching tolerance (hours).
        n_boot, seed: bootstrap of the 95 % intervals.
    Returns:
        res: detector, n_candidates, tol_h, per level n_gold_<level>, recall_<level> with its interval, onset lag
        median and MAE (certain + probable events), n_agreed / n_minority / n_none, precision strict and lenient
        with their intervals;
        per_event: one row per gold event (all levels) with matched, det_onset and lag_h.
    """
    rng = np.random.default_rng(seed)
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(onsets), utc=True)).sort_values()
    t = t[labelled_mask(t, key, panels)]
    res = {"detector": name, "n_candidates": len(t), "tol_h": tol_h}
    per_event = []
    for lev, keep in LEVELS.items():
        g = gold[gold["level"].isin(keep)]
        m = match_events(t, g["onset"], tol_h) if len(g) else pd.DataFrame(columns=["ref_time", "det_time", "lag_h"])
        hit = m["det_time"].notna().to_numpy().astype(float)
        res[f"n_gold_{lev}"] = len(g)
        res[f"recall_{lev}"] = float(hit.mean()) if len(hit) else np.nan
        res[f"recall_{lev}_lo"], res[f"recall_{lev}_hi"] = _ci(hit, rng, n_boot)
        if lev == "probable+":
            lag = m["lag_h"].dropna()
            res["onset_lag_median_h"] = float(lag.median()) if len(lag) else np.nan
            res["onset_mae_h"] = float(lag.abs().mean()) if len(lag) else np.nan
        if lev == "all":
            per_event = g.sort_values("onset").assign(detector=name, matched=hit.astype(bool),
                                                      det_onset=m["det_time"].to_numpy(), lag_h=m["lag_h"].to_numpy())
    c = classify_candidates(t, gold, tol_h)
    agreed = (c["class"] == "agreed").to_numpy().astype(float)
    lenient = c["class"].isin(["agreed", "minority"]).to_numpy().astype(float)
    res.update({"n_agreed": int(agreed.sum()), "n_minority": int((c["class"] == "minority").sum()),
                "n_none": int((c["class"] == "none").sum()),
                "precision_strict": float(agreed.mean()) if len(c) else np.nan,
                "precision_lenient": float(lenient.mean()) if len(c) else np.nan})
    res["precision_strict_lo"], res["precision_strict_hi"] = _ci(agreed, rng, n_boot)
    per_event = per_event if len(per_event) else pd.DataFrame()
    return res, per_event
