"""Non-ML detectors (baselines B0-B2, NOTES.md §7). They output a list of candidate onsets."""
import numpy as np
import pandas as pd


def threshold_detector(x_rel: pd.Series, threshold: float = -0.03, min_duration_h: int = 6,
                       merge_gap_h: int = 48) -> pd.DataFrame:
    """B1: candidate when x_rel stays below `threshold` for >= min_duration_h hours.

    Returns one row per event: onset (first hour below threshold), t_min, depth (min x_rel).
    TODO: require coherence across several GCR channels; use the Poisson z-score instead.
    """
    below = (x_rel < threshold).fillna(False)
    groups = (below != below.shift()).cumsum()
    events = []
    for _, g in x_rel[below].groupby(groups[below]):
        if len(g) >= min_duration_h:
            events.append({"onset": g.index[0], "t_min": g.idxmin(), "depth": g.min()})
    ev = pd.DataFrame(events, columns=["onset", "t_min", "depth"])
    if ev.empty:
        return ev
    # merge events closer than merge_gap_h (same FD broken by noise)
    keep = [0]
    for i in range(1, len(ev)):
        if (ev.onset[i] - ev.onset[keep[-1]]) < pd.Timedelta(hours=merge_gap_h):
            if ev.depth[i] < ev.depth[keep[-1]]:
                ev.loc[keep[-1], ["t_min", "depth"]] = ev.loc[i, ["t_min", "depth"]]
        else:
            keep.append(i)
    return ev.loc[keep].reset_index(drop=True)


def template_matching(x_rel: pd.Series, tau_d: float = 5.0, length_d: float = 7.0) -> pd.Series:
    """B2 (sketch): cross-correlation of x_rel with a step + exponential-recovery template.
    High score = FD-like shape starting at that time.
    TODO: fit amplitude/onset/tau by (Poisson) least squares around each peak.
    """
    t = np.arange(int(length_d * 24))
    template = -np.exp(-t / (tau_d * 24))
    template = (template - template.mean()) / np.linalg.norm(template - template.mean())
    x = x_rel.fillna(0).to_numpy()
    score = np.correlate(x, template, mode="full")[len(template) - 1:]  # score[i]: template starting at i
    return pd.Series(score, index=x_rel.index, name="template_score")
