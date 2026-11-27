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


# ------------------------------------------------------------------------------------------------
# B2, phase 1: matched filter with a local linear background (NOTES §7). Phase 2 (Poisson fit of
# onset, depth and time scales around each candidate) is not implemented yet.
# ------------------------------------------------------------------------------------------------

# Default template bank: log-spaced main-phase durations (hours) and recovery e-folding times (days).
# For every single-step shape in the injector ranges (fall 2-120 h, tau 1-12 d) the best template keeps
# >= 94% of the expected matched-filter score of the exact shape (white noise, linear background, default
# window, onset scanned hourly, true onset mid-hour; checked on a grid of 48 shapes).
BANK_FALL_H = (3.0, 10.0, 30.0, 100.0)
BANK_TAU_D = (1.0, 2.5, 6.0)


def fd_shape(u_h, fall_h: float, tau_h: float) -> np.ndarray:
    """Unit-depth FD shape s(u), u = hours after the onset: 0 before the onset, linear fall to 1 in
    fall_h hours (main phase), then exponential recovery with e-folding time tau_h hours. Same shape
    as the single-step synthetic.fd_profile: 1 - fd_profile(u, 0, A, fall_h, tau_h / 24) = A * s(u)."""
    if fall_h <= 0 or tau_h <= 0:
        raise ValueError("fall_h and tau_h must be > 0")
    u = np.asarray(u_h, dtype=float)
    ramp = np.clip(u / fall_h, 0.0, 1.0)
    return np.where(u < fall_h, ramp, np.exp(-np.maximum(u - fall_h, 0.0) / tau_h))


def fd_template(fall_h: float, tau_h: float, length_h: int, oversample: int = 12) -> np.ndarray:
    """fd_shape averaged over hourly bins: element k = mean of s over [k, k + 1) h after the onset
    (onset at the start of bin 0), k = 0 .. length_h - 1."""
    n_bins = int(length_h)
    sub = (np.arange(n_bins * oversample) + 0.5) / oversample
    return fd_shape(sub, fall_h, tau_h).reshape(n_bins, oversample).mean(axis=1)


def template_bank(fall_h=BANK_FALL_H, tau_d=BANK_TAU_D) -> list[tuple[float, float]]:
    """All (fall_h, tau_h) pairs of the grid, tau in hours."""
    return [(float(f), float(t) * 24.0) for f in fall_h for t in tau_d]


def _window_sums(a: np.ndarray, kernel: np.ndarray, pre: int) -> np.ndarray:
    """S[j] = sum_m a[j - pre + m] * kernel[m] for every j (zeros outside the series)."""
    from scipy import signal

    padded = np.concatenate([np.zeros(pre), a, np.zeros(len(kernel) - pre)])
    return signal.correlate(padded, kernel, mode="valid")[:len(a)]


def matched_filter_scan(counts: pd.Series, n_valid: pd.Series, mask: pd.Series | None = None,
                        fall_h: float = 12.0, tau_h: float = 72.0, pre_h: int = 72,
                        post_h: int = 168, phi: float = 1.25, level_h: int = 168,
                        min_pre_h: int = 24, min_energy: float = 0.5) -> pd.DataFrame:
    """B2 phase 1 with ONE template shape (NOTES §7). For every hour t0 taken as the onset, weighted
    least-squares fit of the rate y_i = N_i / n_i (counts per valid minute) in the window
    [t0 - pre_h, t0 + post_h), the same for every template shape (so that the scores of different
    shapes at the same t0 compare the same data):

        y_i = b0 + b1 * (t_i - t0) - c * s_i ,    Var(y_i) = phi * r_i / n_i ,

    s_i = unit-depth FD template starting at t0 (fd_template), b0 + b1 (t - t0) = local background,
    r_i = smooth level used only in the weights (centred rolling median of y over level_h hours),
    phi = overdispersion of the counts (var / mean; 1.25 for gcr, ~1 for a single channel).

    Score T = c_hat / sd(c_hat): generalised likelihood-ratio statistic of "FD with this shape starting
    at t0" against "linear background only", one-sided (T > 0 = decrease). With Poisson x phi noise it is
    N(0, 1) under the null whatever the background. On real data the slow GCR variations and the
    neighbouring events are not in the model: on gcr in 2025 the robust std of T on hours without SEP
    flags is ~3 (default window), and depth_err (counting noise only) underestimates the real scatter
    of the depth in the same way -> thresholds must be calibrated on the data (mirror test,
    matched_filter_bank). Depth = c / b0, relative to the background at the onset (the neglected term
    c * b1 / b0 is of order 1%).

    Known limits (phase 2 will refine the onset):
    - the onset = hour of the maximum of T is within a few hours for main phases <= 12 h, but late by
      about half the main phase for slow ones (simulations: +10 h for 40 h, +65 h for 100 h): the
      start of a slow ramp is nearly linear and is absorbed by the background;
    - side lobes: a strong event tilts the background of every window containing it, giving weaker
      scores of the opposite sign a few days before and after it (also in the mirror test);
    - window: 72 h before / 168 h after the onset by default. On FDs injected into the 2025 gcr counts,
      at the same number of candidates, it gave a better recall than 120/240 h and 168/336 h (longer
      windows contain more neighbouring events and slow variations).

    counts, n_valid: hourly counts and valid minutes of one channel (e.g. gcr_counts, n_valid_gcr).
    mask: hours to ignore (weight 0, e.g. sep_gcr); hours with NaN counts are ignored too.
    Rows with fewer than min_pre_h valid hours in [t0 - pre_h, t0) or less than min_energy of the
    template energy (sum of s^2) on valid hours are NaN.
    Returns T, depth, depth_err, b0 (counts per minute), n_pre, energy on the index of `counts`.
    """
    full = pd.date_range(counts.index.min(), counts.index.max(), freq="1h")
    N = counts.reindex(full).to_numpy(dtype=float)
    n = n_valid.reindex(full).to_numpy(dtype=float)
    ok = np.isfinite(N) & np.isfinite(n) & (n > 0)
    if mask is not None:
        ok &= ~mask.reindex(full).astype("boolean").fillna(False).to_numpy(dtype=bool)
    if not ok.any():
        raise ValueError("no valid hours")
    y = np.where(ok, N / np.where(ok, n, 1.0), np.nan)
    level = (pd.Series(y, index=full).rolling(level_h, center=True, min_periods=level_h // 4).median()
             .interpolate(limit_direction="both").to_numpy())
    w = np.where(ok, n / (phi * level), 0.0)
    wy = np.where(ok, w * y, 0.0)

    s = fd_template(fall_h, tau_h, post_h)
    sk = np.concatenate([np.zeros(pre_h), s])                 # template over the whole window
    u = (np.arange(-pre_h, len(s)) + 0.5) / 24.0              # bin centres, days after t0
    one = np.ones_like(u)

    def S(a, k):
        return _window_sums(a, k, pre_h)

    M = np.empty((len(full), 3, 3))
    M[:, 0, 0] = S(w, one)
    M[:, 0, 1] = M[:, 1, 0] = S(w, u)
    M[:, 1, 1] = S(w, u * u)
    M[:, 0, 2] = M[:, 2, 0] = -S(w, sk)
    M[:, 1, 2] = M[:, 2, 1] = -S(w, u * sk)
    M[:, 2, 2] = S(w, sk * sk)
    rhs = np.stack([S(wy, one), S(wy, u), -S(wy, sk)], axis=1)
    n_pre = np.rint(S(ok.astype(float), np.r_[np.ones(pre_h), np.zeros(len(s))]))
    energy = S(ok.astype(float), sk * sk) / np.sum(s * s)

    out = pd.DataFrame(np.nan, index=full, columns=["T", "depth", "depth_err", "b0"])
    good = (n_pre >= min_pre_h) & (energy >= min_energy)
    if good.any():
        inv = np.linalg.inv(M[good])
        p = np.einsum("kij,kj->ki", inv, rhs[good])
        var_c = inv[:, 2, 2]
        sd = np.sqrt(np.where(var_c > 0, var_c, np.nan))
        c, b0 = p[:, 2], p[:, 0]
        out.loc[good, "T"] = c / sd
        out.loc[good, "depth"] = c / b0
        out.loc[good, "depth_err"] = sd / b0
        out.loc[good, "b0"] = b0
    out["n_pre"] = n_pre.astype(int)
    out["energy"] = energy
    return out.reindex(counts.index)


def matched_filter_bank(counts: pd.Series, n_valid: pd.Series, mask: pd.Series | None = None,
                        bank: list[tuple[float, float]] | None = None, **kwargs) -> pd.DataFrame:
    """B2 phase 1 with a bank of template shapes (template_bank): matched_filter_scan for every
    (fall_h, tau_h), then per hour the best shape.

    Returns T (max over the shapes) with the depth, depth_err, fall_h and tau_d of the best shape, and
    T_rise = max over the shapes of -T_k: the same search for FD-shaped RISES (fast rise, slow return).
    Mirror test: with every SEP hour masked, the peaks of T_rise above a threshold estimate the false
    alarms of T at that threshold, if the slow GCR variations are symmetric in sign."""
    bank = template_bank() if bank is None else bank
    scans = [matched_filter_scan(counts, n_valid, mask, fall_h=f, tau_h=t, **kwargs) for f, t in bank]
    T = np.column_stack([r["T"].to_numpy() for r in scans])
    has = np.isfinite(T).any(axis=1)
    k_drop = np.argmax(np.where(np.isfinite(T), T, -np.inf), axis=1)
    k_rise = np.argmax(np.where(np.isfinite(T), -T, -np.inf), axis=1)
    rows = np.arange(len(T))
    fall = np.array([f for f, _ in bank])
    tau_d = np.array([t for _, t in bank]) / 24.0

    def pick(col, k):
        return np.column_stack([r[col].to_numpy() for r in scans])[rows, k]

    out = pd.DataFrame({
        "T": T[rows, k_drop], "depth": pick("depth", k_drop), "depth_err": pick("depth_err", k_drop),
        "fall_h": fall[k_drop], "tau_d": tau_d[k_drop],
        "T_rise": -T[rows, k_rise], "fall_h_rise": fall[k_rise], "tau_d_rise": tau_d[k_rise],
    }, index=counts.index)
    out.loc[~has, :] = np.nan
    return out


def b2_candidates(scan: pd.DataFrame, threshold: float, col: str = "T",
                  merge_gap_h: int = 48) -> pd.DataFrame:
    """Candidates from a matched-filter scan: one peak per run of consecutive hours with
    scan[col] > threshold (onset = hour of the maximum), then peaks less than merge_gap_h apart are
    merged, keeping the highest. Returns onset, score, run_h (hours above the threshold in the run)
    and the other columns of the scan at the onset."""
    x = scan[col]
    above = (x > threshold).fillna(False).to_numpy(dtype=bool)
    if not above.any():
        return pd.DataFrame(columns=["onset", "score", "run_h", *[c for c in scan.columns if c != col]])
    run_id = np.cumsum(np.r_[True, above[1:] != above[:-1]])
    peaks = []
    for r in np.unique(run_id[above]):
        sel = np.flatnonzero(run_id == r)
        j = sel[np.argmax(x.to_numpy()[sel])]
        peaks.append((j, len(sel)))
    keep = [peaks[0]]
    for j, run_h in peaks[1:]:
        if (scan.index[j] - scan.index[keep[-1][0]]) < pd.Timedelta(hours=merge_gap_h):
            if x.iloc[j] > x.iloc[keep[-1][0]]:
                keep[-1] = (j, keep[-1][1] + run_h)
            else:
                keep[-1] = (keep[-1][0], keep[-1][1] + run_h)
        else:
            keep.append((j, run_h))
    rows = []
    for j, run_h in keep:
        rec = {"onset": scan.index[j], "score": float(x.iloc[j]), "run_h": int(run_h)}
        rec.update({c: scan[c].iloc[j] for c in scan.columns if c != col})
        rows.append(rec)
    return pd.DataFrame(rows)
