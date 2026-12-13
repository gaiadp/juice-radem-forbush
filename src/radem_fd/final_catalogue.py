"""Final FD catalogue and the NASA cases it confirms, for the ESA tutors (scripts/35_final_catalogue.py, NOTES §6.4).

- `catalogue_table`: every FD of a detector catalogue with its shape (`evaluation.fd_profile`), the NASA predictions
  within ±tol_h of its onset and the nearest gold-set event.
- `nasa_cases`: the confirmed predictions of a script-05 table (one row per prediction) with the FD that confirms
  them (predictions confirmed by the same FD share its `fd_id`) and the time difference onset - predicted arrival.
- `latex_cases_table`: the cases as a LaTeX table for the report (booktabs).
The detector never sees NASA: these tables only read its output (two-stage pipeline, NOTES §6.4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .evaluation import IMPACT_RANK, fd_profile

H = pd.Timedelta("1h")


def _utc(x) -> pd.Series:
    """Times as a UTC datetime Series."""
    return pd.to_datetime(pd.Series(x), utc=True).reset_index(drop=True)


def predictions_near(pp: pd.DataFrame, t: pd.Timestamp, tol_h: float) -> pd.DataFrame:
    """NASA predictions with the predicted arrival within ±tol_h of t.

    Args:
        pp: predictions (predicted_impact_time, impact_type, activity_id, ...), e.g. a script-05 table.
        t: time (FD onset); tol_h: tolerance (hours).
    Returns:
        The rows of pp within the tolerance, with lag_h = t - predicted arrival (hours), strongest type first, then
        the closest.
    """
    lag = (pd.Timestamp(t) - pp["predicted_impact_time"]) / H
    near = pp.assign(lag_h=lag)[lag.abs() <= tol_h]
    order = pd.DataFrame({"rank": near["impact_type"].map(IMPACT_RANK).fillna(9), "dist": near["lag_h"].abs()})
    return near.loc[order.sort_values(["rank", "dist"]).index]


def _gold_columns(gold: pd.DataFrame | None, t: pd.Timestamp, tol_h: float) -> dict:
    """Level, onset and lag (FD onset - gold onset) of the nearest gold event within tol_h, if any."""
    if gold is None or not len(gold):
        return {"gold_level": "", "gold_onset": pd.NaT, "gold_lag_h": np.nan}
    d = (t - gold["onset"]) / H
    i = d.abs().idxmin()
    if abs(d[i]) > tol_h:
        return {"gold_level": "not in gold set", "gold_onset": pd.NaT, "gold_lag_h": np.nan}
    return {"gold_level": gold.loc[i, "level"], "gold_onset": gold.loc[i, "onset"], "gold_lag_h": float(d[i])}


def catalogue_table(onsets, h: pd.DataFrame, pp: pd.DataFrame, gold: pd.DataFrame | None = None, tol_h: float = 24,
                    gold_tol_h: float = 48, extra: pd.DataFrame | None = None, channel: str = "gcr") -> pd.DataFrame:
    """One row per FD of a catalogue: shape, SEP context, NASA predictions near the onset, nearest gold event.

    Args:
        onsets: FD onsets of the catalogue.
        h: hourly PSA table (for `evaluation.fd_profile` and the `sep_tail` flag at the onset).
        pp: NASA predictions (predicted_impact_time as UTC times, impact_type, activity_id).
        gold: gold events (onset as UTC times, level), or None.
        tol_h: NASA tolerance (hours); gold_tol_h: gold-set matching tolerance (hours).
        extra: other columns of the catalogue to keep (same row order as onsets), e.g. the score.
        channel: GCR channel.
    Returns:
        fd_id (1, 2, ... in time order), onset, t_min, depth_pct (below the pre-event level), measurable,
        main_phase_h, recovery_half_h, pre_level_pct, sep_flag_h_before, onset_in_sep_tail, nasa_n_predictions,
        nasa_strongest_type, nasa_predicted_arrival / nasa_lag_h / nasa_activity_id of the reference prediction
        (strongest type, then closest), nasa_activity_ids (all, ";"), gold_level, gold_onset, gold_lag_h, + extra.
    """
    on = _utc(onsets)
    order = np.argsort(on.to_numpy(), kind="stable")
    tail = h["sep_tail"].astype(bool) if "sep_tail" in h else None
    rows = []
    for k, i in enumerate(order, start=1):
        t = on.iloc[i]
        p = fd_profile(h, t, channel=channel)
        near = predictions_near(pp, t, tol_h)
        ref = near.iloc[0] if len(near) else None
        rows.append({
            "fd_id": k, "onset": t, "t_min": p["t_min"], "depth_pct": 100 * p["depth"], "measurable": p["measurable"],
            "main_phase_h": p["main_phase_h"], "recovery_half_h": p["recovery_half_h"],
            "pre_level_pct": 100 * p["pre_level"], "sep_flag_h_before": p["sep_flag_h_before"],
            "onset_in_sep_tail": bool(tail.get(t.floor("h"), False)) if tail is not None else False,
            "nasa_n_predictions": len(near),
            "nasa_strongest_type": ref["impact_type"] if ref is not None else "",
            "nasa_predicted_arrival": ref["predicted_impact_time"] if ref is not None else pd.NaT,
            "nasa_lag_h": float(ref["lag_h"]) if ref is not None else np.nan,
            "nasa_activity_id": ref["activity_id"] if ref is not None else "",
            "nasa_activity_ids": ";".join(near["activity_id"].astype(str)),
            **_gold_columns(gold, t, gold_tol_h),
            **({c: extra.iloc[i][c] for c in extra.columns} if extra is not None else {})})
    return pd.DataFrame(rows)


def nasa_cases(pp: pd.DataFrame, catalogue: pd.DataFrame, types=("Impact",)) -> pd.DataFrame:
    """Confirmed NASA predictions of the given types, with the FD of the catalogue that confirms each of them.

    Args:
        pp: script-05 table of the catalogue (one row per prediction: status, fd_onset = nearest onset within the
            tolerance, lag_h = onset - predicted arrival, n_candidates, candidates, group, link).
        catalogue: `catalogue_table` of the same catalogue.
        types: impact types listed.
    Returns:
        case (1, 2, ... in time order), activity_id, impact_type, predicted_impact_time, fd_id, fd_onset, lag_h,
        depth_pct, t_min, onset_in_sep_tail, gold_level, group, n_candidates (> 1: other FDs in the window),
        candidates, link.
    """
    c = pp[(pp["status"] == "confirmed") & pp["impact_type"].isin(list(types))].copy()
    c["fd_onset"] = pd.to_datetime(c["fd_onset"], utc=True)
    cat = catalogue.set_index("onset")[["fd_id", "depth_pct", "t_min", "onset_in_sep_tail", "gold_level"]]
    missing = set(c["fd_onset"]) - set(cat.index)
    if missing:
        raise ValueError(f"FD onsets of the script-05 table not in the catalogue: {sorted(missing)[:3]} "
                         "(rerun scripts/05_nasa_comparison.py on this catalogue)")
    c = c.join(cat, on="fd_onset").sort_values(["predicted_impact_time", "activity_id"]).reset_index(drop=True)
    c.insert(0, "case", np.arange(1, len(c) + 1))
    cols = ["case", "activity_id", "impact_type", "predicted_impact_time", "fd_id", "fd_onset", "lag_h", "depth_pct",
            "t_min", "onset_in_sep_tail", "gold_level", "group", "n_candidates", "candidates", "link"]
    return c[[x for x in cols if x in c.columns]]


def latex_cases_table(cases: pd.DataFrame, detector: str, tol_h: float = 24, types=("Impact",),
                      label: str | None = None) -> str:
    """The NASA cases as a LaTeX table (booktabs, one column wide; dates without the year after the CME column).

    Args:
        cases: `nasa_cases`; detector: name in the caption; tol_h: tolerance in the caption; types: impact types.
        label: LaTeX label (default tab:nasa_cases_<detector>).
    Returns:
        The LaTeX source of the table.
    """
    label = label or f"tab:nasa_cases_{detector}"
    kind = " / ".join(types)
    lines = [
        "\\begin{table}[h]",
        f"  \\caption{{NASA {kind} predictions at JUICE confirmed by {detector} (an FD onset within "
        f"$\\pm${tol_h:g}\\,h): CME start time (DONKI), predicted arrival, FD onset, $\\Delta t$ = FD onset $-$ "
        "predicted arrival, and FD depth below the pre-event level. Predictions with the same FD number are "
        "confirmed by the same FD.}",
        f"  \\label{{{label}}}",
        "  \\centering\\footnotesize\\setlength{\\tabcolsep}{2.4pt}",
        "  \\begin{tabular}{@{}rlllrrr@{}}",
        "    \\toprule",
        "    & CME start (UTC) & Predicted & FD onset & FD & $\\Delta t$ (h) & Depth (\\%) \\\\",
        "    \\midrule"]
    for _, r in cases.iterrows():
        cme = str(r["activity_id"])[:16].replace("T", " ")
        depth = f"${r['depth_pct']:.1f}$" if pd.notna(r["depth_pct"]) else "--"    # math mode: a real minus sign
        lines.append(f"    {r['case']} & {cme} & {r['predicted_impact_time']:%d/%m %H:%M} & "
                     f"{r['fd_onset']:%d/%m %H:%M} & {r['fd_id']} & ${r['lag_h']:+.0f}$ & {depth} \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)
