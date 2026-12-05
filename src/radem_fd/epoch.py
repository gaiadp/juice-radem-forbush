"""Superposed epoch analysis of the GCR rate around reference times, e.g. the NASA predicted arrivals
(NOTES §6.4 "Superposed epoch analysis", scripts/25_superposed_epoch.py).

Each event k has a reference time t_k (one per group of predictions). On the hourly rate r(t):
    x_k(tau) = r(t_k + tau) / L_k - 1,      tau = -pre_h ... post_h - 1 hours,
    L_k = median of r over the valid hours of [t_k - pre_h, t_k) (level before the arrival).
The superposed curve S(tau) is the median (or mean) of x_k(tau) over the events; W is the mean of S over
a window after t_k (wider than the arrival-time errors, which smear the average profile but keep its
area). Significance from the same construction on false reference times: the whole list shifted by
+-days (keeps the clustering of the events and the activity phase) or uniform random times; interval of
W by bootstrap over the events.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .evaluation import IMPACT_RANK, _seconds, candidates_near, group_predictions, shift_circular

H = 3600


def group_epochs(predictions: pd.DataFrame, span_h: float = 48, rule: str = "span") -> pd.DataFrame:
    """One event per group of predictions (`evaluation.group_predictions`): the strongest impact type of the group
    (Impact > Minor Impact > Glancing Blow) and, as reference time, the earliest predicted time of that type.

    Args:
        predictions: NASA predictions (predicted_impact_time, impact_type).
        span_h, rule: grouping of `evaluation.group_predictions`.
    Returns:
        group, epoch, impact_type, n_predictions, first_prediction, last_prediction.
    """
    p = predictions.sort_values("predicted_impact_time").reset_index(drop=True)
    p["group"] = group_predictions(p["predicted_impact_time"], span_h, rule)
    rows = []
    for g, d in p.groupby("group"):
        rank = d["impact_type"].map(lambda x: IMPACT_RANK.get(x, 99))
        best = d[rank == rank.min()]
        rows.append({"group": g, "epoch": best["predicted_impact_time"].min(),
                     "impact_type": best["impact_type"].iloc[0], "n_predictions": len(d),
                     "first_prediction": d["predicted_impact_time"].min(),
                     "last_prediction": d["predicted_impact_time"].max()})
    return pd.DataFrame(rows)


def epoch_matrix(rate: pd.Series, times, pre_h: int = 72, post_h: int = 168, level_mask=None, post_mask=None,
                 min_level_h: int = 36) -> tuple[np.ndarray, np.ndarray]:
    """Matrix X (events x lags) of x_k(tau) = r(t_k + tau) / L_k - 1, L_k = level of the rate before t_k. Times or
    lags outside the grid give NaN.

    Args:
        rate: hourly rate on a regular hourly grid (NaN = no data).
        times: reference times t_k (floored to the hour).
        pre_h, post_h: lags -pre_h ... post_h - 1 (the hour bin of t_k is tau = 0); L_k = median over the pre_h
            hours before t_k.
        level_mask: hours left out of the level L_k (e.g. SEP flags), bool aligned with rate.
        post_mask: hours set to NaN in x (e.g. sep_gcr), bool aligned with rate.
        min_level_h: valid hours needed in [t_k - pre_h, t_k); otherwise the whole row is NaN.
    Returns:
        X and the lags tau in hours.
    """
    idx = pd.DatetimeIndex(rate.index)
    sec = _seconds(idx)
    if len(sec) > 1 and not (np.diff(sec) == H).all():
        raise ValueError("rate must be on a regular hourly grid (e.g. .asfreq('1h'))")
    r = rate.to_numpy(dtype=float)
    r_level = r.copy()
    r_post = r.copy()
    if level_mask is not None:
        r_level[np.asarray(level_mask, dtype=bool)] = np.nan
    if post_mask is not None:
        r_post[np.asarray(post_mask, dtype=bool)] = np.nan
    lags = np.arange(-pre_h, post_h)
    pos = (_seconds(pd.DatetimeIndex(times).floor("h")) - sec[0]) // H
    j = pos[:, None] + lags[None, :]
    inside = (j >= 0) & (j < len(r))
    jc = np.clip(j, 0, max(len(r) - 1, 0))
    pre = np.where(inside[:, :pre_h], r_level[jc[:, :pre_h]], np.nan)
    n_ok = np.isfinite(pre).sum(axis=1)
    level = np.full(len(pos), np.nan)
    ok = n_ok >= min_level_h
    if ok.any():
        level[ok] = np.nanmedian(pre[ok], axis=1)
    vals = np.where(inside, r_post[jc], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        X = vals / level[:, None] - 1
    return X, lags


def _center(X: np.ndarray, stat: str, axis: int) -> np.ndarray:
    """nanmedian / nanmean without the warnings of all-NaN slices (they give NaN)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(X, axis=axis) if stat == "median" else np.nanmean(X, axis=axis)


def _center_curve(X: np.ndarray, stat: str = "median", min_frac: float = 0.5) -> np.ndarray:
    """Center of the superposed curve only (fast path of superposed_curve, used by the null draws)."""
    Xv = X[np.isfinite(X).any(axis=1)]
    if not len(Xv):
        return np.full(X.shape[1], np.nan)
    n = np.isfinite(Xv).sum(axis=0)
    c = _center(Xv, stat, 0)
    return np.where(n < max(1, int(np.ceil(min_frac * len(Xv)))), np.nan, c)


def superposed_curve(X: np.ndarray, stat: str = "median", min_frac: float = 0.5) -> pd.DataFrame:
    """Superposed epoch curve of `epoch_matrix`.

    Args:
        X: events x lags.
        stat: "median" or "mean" over the events.
        min_frac: lags where fewer than min_frac of the events (those with a level) have a value are NaN.
    Returns:
        Per lag: center, q25, q75 and the number of valid events.
    """
    rows_ok = np.isfinite(X).any(axis=1)
    Xv = X[rows_ok]
    n = np.isfinite(Xv).sum(axis=0)
    need = max(1, int(np.ceil(min_frac * len(Xv))))
    center = _center(Xv, stat, 0) if len(Xv) else np.full(X.shape[1], np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q25 = np.nanpercentile(Xv, 25, axis=0) if len(Xv) else np.full(X.shape[1], np.nan)
        q75 = np.nanpercentile(Xv, 75, axis=0) if len(Xv) else np.full(X.shape[1], np.nan)
    bad = n < need
    return pd.DataFrame({"center": np.where(bad, np.nan, center), "q25": np.where(bad, np.nan, q25),
                         "q75": np.where(bad, np.nan, q75), "n_valid": n})


def window_statistic(X: np.ndarray, lags: np.ndarray, window_h=(12, 48), stat: str = "median",
                     min_frac: float = 0.5) -> float:
    """W = mean over lags in [window_h[0], window_h[1]) of the superposed curve S(tau): one number for "the rate is
    lower after the reference times".

    Args:
        X, lags: `epoch_matrix`.
        window_h: lag window (hours).
        stat, min_frac: as in `superposed_curve`.
    Returns:
        W, NaN if the window has no value.
    """
    c = _center_curve(X, stat, min_frac)
    w = (lags >= window_h[0]) & (lags < window_h[1])
    v = c[w]
    return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan


def bootstrap_window(X: np.ndarray, lags: np.ndarray, window_h=(12, 48), stat: str = "median",
                     n_boot: int = 2000, rng=None) -> np.ndarray:
    """W of n_boot resamples of the events (rows with a level, drawn with replacement), for its confidence interval.

    Args:
        X, lags: `epoch_matrix`; window_h, stat: as in `window_statistic`.
        n_boot: number of resamples.
        rng: random generator or seed.
    Returns:
        n_boot values of W (all NaN without events).
    """
    rng = np.random.default_rng(rng)
    Xv = X[np.isfinite(X).any(axis=1)]
    w = (lags >= window_h[0]) & (lags < window_h[1])
    Xw = Xv[:, w]
    if not len(Xw):
        return np.full(n_boot, np.nan)
    pick = rng.integers(0, len(Xw), size=(n_boot, len(Xw)))
    curves = _center(Xw[pick], stat, 1)              # n_boot x lags in the window
    return _center(curves, "mean", 1)


def null_distribution(rate: pd.Series, times, offsets_h=None, n_uniform: int | None = None, start=None, end=None,
                      window_h=(12, 48), stats=("median",), min_frac: float = 0.5, rng=None,
                      **matrix_kw) -> dict:
    """Curves and W under the null hypothesis (no relation between the reference times and the rate).

    Args:
        rate: hourly rate; times: reference times.
        offsets_h: shifts of the whole list `times`, wrapped inside [start, end) (`evaluation.shift_circular`);
            if None, n_uniform draws of len(times) uniform times in [start, end).
        n_uniform: number of uniform draws.
        start, end: period.
        window_h, min_frac: as in `window_statistic`.
        stats: statistics of the curve ("median", "mean").
        rng: random generator or seed (uniform draws).
        **matrix_kw: arguments of `epoch_matrix`.
    Returns:
        {stat: (curves: draws x lags, W: draws)} for each statistic in `stats`.
    """
    rng = np.random.default_rng(rng)
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if offsets_h is not None:
        draws = [shift_circular(times, off, start, end) for off in offsets_h]
    else:
        span = int((end - start).total_seconds())
        draws = [pd.to_datetime(start.value // 10**9 + rng.integers(0, span, len(times)), unit="s", utc=True)
                 for _ in range(n_uniform)]
    out = {st: ([], []) for st in stats}
    for t in draws:
        X, lags = epoch_matrix(rate, t, **matrix_kw)
        w = (lags >= window_h[0]) & (lags < window_h[1])
        for st in stats:
            c = _center_curve(X, st, min_frac)
            out[st][0].append(c)
            out[st][1].append(float(np.nanmean(c[w])) if np.isfinite(c[w]).any() else np.nan)
    return {st: (np.array(c), np.array(W)) for st, (c, W) in out.items()}


def p_lower(w_obs: float, w_null) -> float:
    """One-sided p-value for a decrease: (1 + #{W_null <= W_obs}) / (1 + B), NaN draws left out (the +1 keeps it
    above 0 with a finite number of draws).

    Args:
        w_obs: observed W; w_null: W of the null draws.
    Returns:
        The p-value, NaN if w_obs or every null draw is NaN.
    """
    w = np.asarray(w_null, dtype=float)
    w = w[np.isfinite(w)]
    if not np.isfinite(w_obs) or not len(w):
        return np.nan
    return float((1 + np.sum(w <= w_obs)) / (1 + len(w)))


def with_onset_near(times, onsets, tol_h: float) -> np.ndarray:
    """Reference times with at least one onset of the catalogue within +-tol_h.

    Args:
        times: reference times; onsets: catalogue onsets; tol_h: tolerance (hours).
    Returns:
        Boolean array.
    """
    n, _, _ = candidates_near(pd.DatetimeIndex(onsets), pd.DatetimeIndex(times), tol_h)
    return np.asarray(n) > 0
