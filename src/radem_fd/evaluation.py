"""Event-level evaluation and matching with NASA predictions (NOTES.md §6.4 and §8)."""
import numpy as np
import pandas as pd


def match_events(detected: pd.Series, reference: pd.Series, tol_h: float) -> pd.DataFrame:
    """Greedy one-to-one matching of detected onsets to reference times within +-tol_h.

    Returns one row per reference event: ref_time, det_time (NaT if missed), lag_h = det - ref.
    """
    det = pd.DatetimeIndex(detected).sort_values()
    used = np.zeros(len(det), dtype=bool)
    rows = []
    for r in pd.DatetimeIndex(reference).sort_values():
        lag = (det - r) / pd.Timedelta("1h")
        cand = np.where((np.abs(lag) <= tol_h) & ~used)[0]
        if len(cand):
            j = cand[np.argmin(np.abs(lag[cand]))]
            used[j] = True
            rows.append({"ref_time": r, "det_time": det[j], "lag_h": float(lag[j])})
        else:
            rows.append({"ref_time": r, "det_time": pd.NaT, "lag_h": np.nan})
    return pd.DataFrame(rows)


def event_metrics(detected: pd.Series, reference: pd.Series, tol_h: float) -> dict:
    m = match_events(detected, reference, tol_h)
    tp = int(m.det_time.notna().sum())
    n_det, n_ref = len(detected), len(reference)
    precision = tp / n_det if n_det else np.nan
    recall = tp / n_ref if n_ref else np.nan
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"tol_h": tol_h, "tp": tp, "n_detected": n_det, "n_reference": n_ref,
            "precision": precision, "recall": recall, "f1": f1,
            "timing_mae_h": float(m.lag_h.abs().mean()) if tp else np.nan}


def nasa_comparison(detections: pd.DataFrame, nasa: pd.DataFrame, tol_h: float) -> pd.DataFrame:
    """For each NASA prediction: matched FD onset (if any) and lag (observed - predicted).
    TODO: 'undeterminable' status when data are missing / SEP-contaminated around the prediction;
    group predictions sharing the same predicted time.
    """
    m = match_events(detections["onset"], nasa["predicted_impact_time"], tol_h)
    out = nasa.sort_values("predicted_impact_time").reset_index(drop=True)
    out["fd_onset"] = m["det_time"].values
    out["lag_h"] = m["lag_h"].values
    out["status"] = np.where(out["fd_onset"].notna(), "confirmed", "not_observed")
    return out
