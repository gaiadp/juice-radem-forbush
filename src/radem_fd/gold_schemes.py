"""Other ways to count the votes of the labelling quiz (scripts/34_gold_schemes.py, NOTES §6.3 "Other vote counts").

The gold set of the report (`gold_set.consensus`) gives one vote to every annotator who checked the panel, all votes
equal, and calls an event an FD (certain + probable) if more than half of them marked it. Here the same events are
kept (same clusters of marks, same median onset) and only the rule that makes an event *positive* (counted as an FD)
changes; the other events stay in the gold set as *minority* events. Evaluation only: nothing here trains or tunes a
detector.

Vote matrix V (events x annotators): 1 = marked the event, 0 = checked the panel of the event and did not mark it,
NaN = not eligible (did not check that panel). Rules (config `gold.schemes`):
- weighted: score_e = sum_a w_a c_ea V_ea / sum_{a eligible} w_a, positive if score > threshold (>= with `ties`).
  w_a = 1 by default, 2 for one annotator (`double: each` -> one scheme per annotator), or the mean event F1 of the
  annotator with the others, scaled to mean 1 (`weights: agreement`); c_ea = 1, or a value per confidence of the
  mark (`confidence`). All w = c = 1 with threshold 1/2, strict, gives the certain + probable events of the gold set.
- min_votes: positive if at least n annotators marked it, whatever the number of eligible annotators.
- leave_one_out: the simple majority without one annotator (its votes and its eligibility), one scheme per annotator.
- dawid_skene: two-class model of Dawid & Skene (1979, Appl. Stat. 28:20). Annotator a marks a true FD with
  probability se_a (sensitivity) and an event that is not an FD with probability 1 - sp_a (sp_a = specificity);
  prevalence pi. Fitted by EM started from the majority score, with `prior` pseudo-counts added to both outcomes
  (1: (k + 1) / (n + 2), the Laplace rule); positive if the posterior P(FD | votes) > threshold. A mark of a adds
  log(se_a / (1 - sp_a)) to the log-odds, a missing mark adds log((1 - se_a) / sp_a): the weights come from the
  data. Caveat: the events are the clusters with at least one mark, so the model never sees the panels where nobody
  marked anything, and sp_a is measured on these events only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-9
CONF_KEYS = {"": "blank"}      # confidence left blank in the quiz = not given


def vote_matrix(marks: pd.DataFrame, panels: pd.DataFrame, gold: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Votes of every annotator on every gold event, counted as in `gold_set.consensus`.

    Args:
        marks: marks with event_id and vote (`gold_set.consensus`, gold_marks.csv).
        panels: panel status of every annotator (`gold_set.answer_tables`, panels.csv).
        gold: gold events (`gold_set.consensus`, gold_events.csv).
    Returns:
        V: events (index event_id, gold order) x annotators: 1 voted, 0 checked the panel of the event and did not
        mark it, NaN not eligible;
        C: same shape, confidence of the vote (sure / probable / unsure / blank; '' where there is no vote).
    """
    ann = sorted(set(panels["annotator"]) | set(marks["annotator"]))
    idx = pd.Index(gold["event_id"].to_numpy(), name="event_id")
    V = pd.DataFrame(np.nan, index=idx, columns=ann)
    C = pd.DataFrame("", index=idx, columns=ann)
    checked = panels[panels["checked"].astype(bool)].groupby("panel_id")["annotator"].agg(set)
    for eid, pid in zip(gold["event_id"], gold["panel_id"].fillna("")):
        cols = sorted(checked.get(pid, set()) & set(ann))
        V.loc[eid, cols] = 0.0
    v = marks[marks["vote"].astype(bool) & marks["event_id"].isin(idx)]
    for eid, a, conf in zip(v["event_id"], v["annotator"], v["confidence"]):
        conf = "" if pd.isna(conf) else str(conf).strip().lower()
        V.loc[eid, a] = 1.0
        C.loc[eid, a] = CONF_KEYS.get(conf, conf)
    return V, C


def weighted_score(V: pd.DataFrame, weights: dict | None = None, C: pd.DataFrame | None = None,
                   conf_values: dict | None = None) -> pd.Series:
    """Weighted fraction of the eligible annotators who marked every event.

    Args:
        V: `vote_matrix`.
        weights: annotator -> weight (missing annotators: 1).
        C, conf_values: confidences (`vote_matrix`) and the value of a vote per confidence (missing keys: 1).
    Returns:
        score_e = sum_a w_a c_ea V_ea / sum_{a eligible} w_a (NaN where no annotator is eligible).
    """
    w = pd.Series(1.0, index=V.columns)
    for a, x in (weights or {}).items():
        if a not in w.index:
            raise ValueError(f"weight for an unknown annotator: {a!r} (annotators: {list(w.index)})")
        w[a] = float(x)
    c = pd.DataFrame(1.0, index=V.index, columns=V.columns)
    if conf_values:
        c = C.apply(lambda col: col.map(lambda s: float(conf_values.get(s, 1.0))))
    num = (V.fillna(0) * c * w).sum(axis=1)
    den = (V.notna() * w).sum(axis=1)
    return (num / den.where(den > 0)).rename("score")


def agreement_weights(agr: pd.DataFrame, annotators, col: str = "event_f1") -> dict:
    """Weight of every annotator = mean of `col` over the pairs it belongs to (`gold_set.agreement`), scaled so that
    the mean weight is 1.

    Args:
        agr: pairwise agreement table (agreement.csv); annotators: annotators to weight; col: agreement measure.
    Returns:
        annotator -> weight (annotators without pairs: 1).
    """
    long = pd.concat([agr[["annotator_a", col]].set_axis(["a", "x"], axis=1),
                      agr[["annotator_b", col]].set_axis(["a", "x"], axis=1)])
    m = long.groupby("a")["x"].mean().reindex(list(annotators))
    m = m / m.mean()
    return m.fillna(1.0).to_dict()


def dawid_skene(V: pd.DataFrame, prior: float = 1.0, n_iter: int = 1000,
                tol: float = 1e-10) -> tuple[pd.Series, pd.DataFrame, float]:
    """Two-class Dawid-Skene model of the votes, fitted by EM (module docstring).

    Args:
        V: `vote_matrix`.
        prior: pseudo-counts added to both outcomes in the estimates of se, sp and pi (1 = Laplace rule).
        n_iter, tol: EM iterations and stopping tolerance on the posteriors.
    Returns:
        posterior P(FD | votes) per event; per annotator: sensitivity, specificity, llr_mark = log(se / (1 - sp)),
        llr_no = log((1 - se) / sp), n_eligible, n_marked; prevalence pi.
    """
    y = V.to_numpy(dtype=float)
    obs = ~np.isnan(y)
    y = np.nan_to_num(y)
    t = weighted_score(V).fillna(0).to_numpy()            # start: simple majority score
    for _ in range(n_iter):
        pi = (t.sum() + prior) / (len(t) + 2 * prior)
        se = ((t[:, None] * y * obs).sum(0) + prior) / ((t[:, None] * obs).sum(0) + 2 * prior)
        sp = (((1 - t)[:, None] * (1 - y) * obs).sum(0) + prior) / (((1 - t)[:, None] * obs).sum(0) + 2 * prior)
        l1 = np.log(pi) + (obs * (y * np.log(se) + (1 - y) * np.log(1 - se))).sum(1)
        l0 = np.log(1 - pi) + (obs * (y * np.log(1 - sp) + (1 - y) * np.log(sp))).sum(1)
        t_new = 1 / (1 + np.exp(np.clip(l0 - l1, -700, 700)))
        done = np.max(np.abs(t_new - t)) < tol
        t = t_new
        if done:
            break
    par = pd.DataFrame({"annotator": V.columns, "sensitivity": se, "specificity": sp,
                        "llr_mark": np.log(se / (1 - sp)), "llr_no": np.log((1 - se) / sp),
                        "n_eligible": obs.sum(0), "n_marked": (y * obs).sum(0).astype(int)})
    return pd.Series(t, index=V.index, name="score"), par, float(pi)


def expand_schemes(schemes: dict, annotators) -> list[tuple[str, dict]]:
    """Schemes of the config as (name, spec); `double: each` and rule leave_one_out give one scheme per annotator,
    named <name>:<annotator>, with the annotator in spec["double"] / spec["drop"].

    Args:
        schemes: config `gold.schemes` (name -> spec); annotators: annotators of the vote matrix.
    Returns:
        List of (name, spec), in config order.
    """
    out = []
    for name, spec in schemes.items():
        spec = dict(spec)
        if spec.get("double") == "each":
            out += [(f"{name}:{a}", {**spec, "double": a, "family": name}) for a in annotators]
        elif spec["rule"] == "leave_one_out":
            out += [(f"{name}:{a}", {**spec, "drop": a, "family": name}) for a in annotators]
        else:
            out.append((name, {**spec, "family": name}))
    return out


def score_events(V: pd.DataFrame, C: pd.DataFrame, spec: dict, agr: pd.DataFrame | None = None) -> pd.Series:
    """Score of every event under one scheme (compare it with the threshold by `is_positive`).

    Args:
        V, C: `vote_matrix`; spec: one scheme of `expand_schemes`; agr: agreement table (for `weights: agreement`).
    Returns:
        Score per event: weighted fraction, number of votes (min_votes) or posterior (dawid_skene).
    """
    rule = spec["rule"]
    if rule == "weighted":
        w = spec.get("weights")
        if w == "agreement":
            if agr is None:
                raise ValueError("weights: agreement needs the agreement table")
            w = agreement_weights(agr, V.columns)
        if spec.get("double"):
            w = {**(w or {}), spec["double"]: 2.0 * (w or {}).get(spec["double"], 1.0)}
        return weighted_score(V, w, C, spec.get("confidence"))
    if rule == "min_votes":
        return (V == 1).sum(axis=1).astype(float).rename("score")
    if rule == "leave_one_out":
        return weighted_score(V.drop(columns=[spec["drop"]]))
    if rule == "dawid_skene":
        return dawid_skene(V, spec.get("prior", 1.0))[0]
    raise ValueError(f"unknown rule {rule!r}")


def is_positive(score: pd.Series, spec: dict) -> pd.Series:
    """Events counted as FDs under a scheme: score >= n (min_votes), else score > threshold (>= with `ties`).

    Args:
        score: `score_events`; spec: the scheme.
    Returns:
        Boolean Series (NaN scores: False).
    """
    if spec["rule"] == "min_votes":
        return (score >= spec["n"] - EPS).fillna(False)
    thr = float(spec.get("threshold", 0.5))
    pos = score >= thr - EPS if spec.get("ties") else score > thr + EPS
    return pos.fillna(False).astype(bool)


def relabel(gold: pd.DataFrame, positive: pd.Series) -> pd.DataFrame:
    """Gold events with the levels of a scheme, for `gold_set.compare_catalogue` and `event_lags`: a positive event
    stays "certain" if it was, else becomes "probable"; the others become "uncertain" (minority events).

    Args:
        gold: gold events; positive: `is_positive` (index event_id).
    Returns:
        Copy of gold with the new `level` and the old one in `level_gold`.
    """
    g = gold.copy()
    pos = g["event_id"].map(positive).fillna(False).astype(bool).to_numpy()
    g["level_gold"] = g["level"]
    g["level"] = np.where(pos, np.where(g["level"] == "certain", "certain", "probable"), "uncertain")
    return g
