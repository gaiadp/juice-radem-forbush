"""Sliding windows and hand-crafted features for the ML models (NOTES.md §7.2)."""
import numpy as np
import pandas as pd


def make_windows(df: pd.DataFrame, columns: list[str], before_h: int = 72, after_h: int = 96,
                 stride_h: int = 3) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Windows [anchor - before_h, anchor + after_h) on an HOURLY series.
    Returns X with shape (n_windows, n_channels, before_h + after_h) and the anchor times.
    Windows containing NaN are dropped (TODO: allow a few NaN + mask channel).
    """
    arr = df[columns].to_numpy().T
    L = before_h + after_h
    X, anchors = [], []
    for start in range(0, arr.shape[1] - L + 1, stride_h):
        w = arr[:, start:start + L]
        if not np.isnan(w).any():
            X.append(w)
            anchors.append(df.index[start + before_h])
    return np.stack(X) if X else np.empty((0, len(columns), L)), pd.DatetimeIndex(anchors)


def window_features(w: np.ndarray, before_h: int = 72) -> dict:
    """Features on ONE window of x_rel (1 channel). TODO: multi-channel / SEP features."""
    pre, post = w[:before_h], w[before_h:]
    i_min = int(np.argmin(post))
    return {
        "depth": float(np.median(pre) - post.min()),
        "time_to_min_h": i_min,
        "fall_slope": float((post[i_min] - post[0]) / max(i_min, 1)),
        "recovery_slope": float(np.polyfit(np.arange(len(post) - i_min), post[i_min:], 1)[0])
        if len(post) - i_min > 2 else 0.0,
        "pre_std": float(np.std(pre)),
        "post_mean_minus_pre": float(post.mean() - pre.mean()),
    }


def label_windows(anchors: pd.DatetimeIndex, onsets: pd.Series, tol_h: float = 6) -> np.ndarray:
    """y = 1 if a true onset is within +-tol_h of the window anchor."""
    on = pd.DatetimeIndex(onsets)
    if len(on) == 0:
        return np.zeros(len(anchors), dtype=int)
    d = np.abs((anchors.values[:, None] - on.values[None, :]) / np.timedelta64(1, "h"))
    return (d.min(axis=1) <= tol_h).astype(int)
