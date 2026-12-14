"""Non-ML detectors (baselines B0-B2, NOTES.md §7). They output a list of candidate onsets."""
import numpy as np
import pandas as pd


def threshold_detector(x_rel: pd.Series, threshold: float = -0.03, min_duration_h: int = 6,
                       merge_gap_h: int = 48) -> pd.DataFrame:
    """B1: candidate when x_rel stays below `threshold` for >= min_duration_h hours. Candidates whose onsets are
    closer than merge_gap_h are the same FD broken by noise: they are merged, keeping the first onset and the
    deepest minimum.

    Single channel, Gaussian threshold on x_rel: the coherence across GCR channels and the Poisson statistic are
    in B2 (`matched_filter_scan`, `coherence_z`).

    Args:
        x_rel: hourly relative deviation (usually smoothed).
        threshold: e.g. -0.03 (3 % below the baseline).
        min_duration_h: hours needed below the threshold.
        merge_gap_h: merging distance (hours).
    Returns:
        One row per event: onset (first hour below threshold), t_min, depth (min x_rel).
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
# onset, depth and time scales around each candidate) is `poisson_fd_fit` below.
# ------------------------------------------------------------------------------------------------

# Default template bank: log-spaced main-phase durations (hours) and recovery e-folding times (days).
# For every single-step shape in the injector ranges (fall 2-120 h, tau 1-12 d) the best template keeps
# >= 94% of the expected matched-filter score of the exact shape (white noise, linear background, default
# window, onset scanned hourly; checked on a grid of 45 shapes). Slow ramps score even higher with a
# shorter template at a later onset (the start of the ramp is absorbed by the background).
# The 100 h main phase was dropped on 29/11 (scripts/extra/13_b2_variants.py, NOTES §7 B2): same coverage
# (>= 94%), but it matched slow background waves; at the same false-alarm rate the 9-template bank finds
# as many or more injected FDs (0.25 / month: 39 more FDs above 3% depth, none lost).
BANK_FALL_H = (3.0, 10.0, 30.0)
BANK_TAU_D = (1.0, 2.5, 6.0)


def fd_shape(u_h, fall_h: float, tau_h: float) -> np.ndarray:
    """Unit-depth FD shape s(u): 0 before the onset, linear fall to 1 in fall_h hours (main phase), then exponential
    recovery with e-folding time tau_h hours. Same shape as the single-step synthetic.fd_profile:
    1 - fd_profile(u, 0, A, fall_h, tau_h / 24) = A * s(u).

    Args:
        u_h: hours after the onset.
        fall_h: duration of the main phase (hours); tau_h: recovery e-folding time (hours).
    Returns:
        s(u), same shape as u_h.
    """
    if fall_h <= 0 or tau_h <= 0:
        raise ValueError("fall_h and tau_h must be > 0")
    u = np.asarray(u_h, dtype=float)
    ramp = np.clip(u / fall_h, 0.0, 1.0)
    return np.where(u < fall_h, ramp, np.exp(-np.maximum(u - fall_h, 0.0) / tau_h))


def fd_template(fall_h: float, tau_h: float, length_h: int, oversample: int = 12) -> np.ndarray:
    """`fd_shape` averaged over hourly bins (onset at the start of bin 0), so that the template matches hourly counts.

    Args:
        fall_h, tau_h: shape (hours).
        length_h: number of bins.
        oversample: sub-samples per bin for the average.
    Returns:
        Element k = mean of s over [k, k + 1) h after the onset, k = 0 .. length_h - 1.
    """
    n_bins = int(length_h)
    sub = (np.arange(n_bins * oversample) + 0.5) / oversample
    return fd_shape(sub, fall_h, tau_h).reshape(n_bins, oversample).mean(axis=1)


def template_bank(fall_h=BANK_FALL_H, tau_d=BANK_TAU_D) -> list[tuple[float, float]]:
    """Template shapes of the B2 bank.

    Args:
        fall_h: main-phase durations (hours); tau_d: recovery times (days).
    Returns:
        All (fall_h, tau_h) pairs of the grid, tau in hours.
    """
    return [(float(f), float(t) * 24.0) for f in fall_h for t in tau_d]


def _window_sums(a: np.ndarray, kernel: np.ndarray, pre: int) -> np.ndarray:
    """S[j] = sum_m a[j - pre + m] * kernel[m] for every j (zeros outside the series)."""
    from scipy import signal

    padded = np.concatenate([np.zeros(pre), a, np.zeros(len(kernel) - pre)])
    return signal.correlate(padded, kernel, mode="valid")[:len(a)]


def _scan_weights(counts: pd.Series, n_valid: pd.Series, mask: pd.Series | None, phi: float, level_h: int):
    """Regular hourly grid of `matched_filter_scan`: valid hours, smooth level of the rate, weights of the fit.

    Args:
        counts, n_valid, mask, phi, level_h: as in `matched_filter_scan`.
    Returns:
        full (hourly index), ok (valid hours), level (centred rolling median of the rate), w = n / (phi level)
        (0 on invalid hours) and w * y.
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
    return full, ok, level, w, wy



def _normal_equations(ok, level, w, wy, fall_h, tau_h, pre_h, post_h, quadratic, red_modes, red_var):
    """Normal equations of the weighted least-squares fit of `matched_filter_scan` at every onset t0 (window sums).

    Args:
        ok, level, w, wy: output of `_scan_weights`.
        fall_h, tau_h, pre_h, post_h, quadratic, red_modes, red_var: as in `matched_filter_scan`.
    Returns:
        M (n_hours x (k + 1) x (k + 1), columns: background, red-noise modes, then -template), rhs (n_hours x (k + 1)),
        n_pre and energy of every t0, n_lin (number of polynomial background columns), U (red modes or None).
    """
    s = fd_template(fall_h, tau_h, post_h)
    sk = np.concatenate([np.zeros(pre_h), s])                 # template over the whole window
    u = (np.arange(-pre_h, len(s)) + 0.5) / 24.0              # bin centres, days after t0
    one = np.ones_like(u)

    def S(a, k):
        """Window sums of a * k at every t0."""
        return _window_sums(a, k, pre_h)

    basis = [one, u] + ([u * u] if quadratic else [])        # background columns, then -template
    n_lin = len(basis)
    U = None
    if red_modes is not None:
        U = np.asarray(red_modes, dtype=float)
        if U.shape[0] != len(u) or red_var is None or len(red_var) != U.shape[1]:
            raise ValueError("red_modes must be (pre_h + post_h) x r with r variances in red_var")
        basis += [U[:, j] for j in range(U.shape[1])]
    k = len(basis)
    M = np.empty((len(w), k + 1, k + 1))
    rhs = np.empty((len(w), k + 1))
    for i, a in enumerate(basis):
        M[:, i, i] = S(w, a * a)
        for j in range(i + 1, k):
            M[:, i, j] = M[:, j, i] = S(w, a * basis[j])
        M[:, i, k] = M[:, k, i] = -S(w, a * sk)
        rhs[:, i] = S(wy, a)
    M[:, k, k] = S(w, sk * sk)
    rhs[:, k] = -S(wy, sk)
    if red_modes is not None:                                  # Gaussian prior of the red-noise modes
        for j, lam in enumerate(np.asarray(red_var, dtype=float)):
            M[:, n_lin + j, n_lin + j] += 1.0 / (lam * level ** 2)
    n_pre = np.rint(S(ok.astype(float), np.r_[np.ones(pre_h), np.zeros(len(s))]))
    energy = S(ok.astype(float), sk * sk) / np.sum(s * s)
    return M, rhs, n_pre, energy, n_lin, U


def _solve_scan(out: pd.DataFrame, good: np.ndarray, M: np.ndarray, rhs: np.ndarray, n_lin: int,
                U: np.ndarray | None, pre_h: int) -> None:
    """Solve the normal equations of the rows `good` and write T, depth, depth_err and b0 into `out` (in place).

    Args:
        out: frame of `matched_filter_scan`; good: rows with enough data.
        M, rhs, n_lin, U: output of `_normal_equations`; pre_h: hours before t0 in the window.
    """
    k = M.shape[1] - 1
    inv = np.linalg.inv(M[good])
    p = np.einsum("kij,kj->ki", inv, rhs[good])
    var_c = inv[:, k, k]
    sd = np.sqrt(np.where(var_c > 0, var_c, np.nan))
    c, b0 = p[:, k], p[:, 0]
    if U is not None:                                      # background at t0 = linear part + modes
        b0 = b0 + p[:, n_lin:k] @ U[pre_h, :]
    out.loc[good, "T"] = c / sd
    out.loc[good, "depth"] = c / b0
    out.loc[good, "depth_err"] = sd / b0
    out.loc[good, "b0"] = b0


def matched_filter_scan(counts: pd.Series, n_valid: pd.Series, mask: pd.Series | None = None,
                        fall_h: float = 12.0, tau_h: float = 72.0, pre_h: int = 72,
                        post_h: int = 168, phi: float = 1.25, level_h: int = 168,
                        min_pre_h: int = 24, min_energy: float = 0.5, quadratic: bool = False,
                        red_modes: np.ndarray | None = None, red_var: np.ndarray | None = None) -> pd.DataFrame:
    """B2 phase 1 with ONE template shape (NOTES §7). For every hour t0 taken as the onset, weighted least-squares
    fit of the rate y_i = N_i / n_i (counts per valid minute) in the window [t0 - pre_h, t0 + post_h), the same for
    every template shape (so that the scores of different shapes at the same t0 compare the same data):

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

    Known limits (phase 2 refines the onset):
    - the onset = hour of the maximum of T is within a few hours for main phases <= 12 h, but late by
      about half the main phase for slow ones (simulations: +10 h for 40 h, +65 h for 100 h): the
      start of a slow ramp is nearly linear and is absorbed by the background;
    - side lobes: a strong event tilts the background of every window containing it, giving weaker
      scores of the opposite sign a few days before and after it (also in the mirror test);
    - window: 72 h before / 168 h after the onset by default. On FDs injected into the 2025 gcr counts,
      at the same number of candidates, it gave a better recall than 120/240 h and 168/336 h (longer
      windows contain more neighbouring events and slow variations).

    Args:
        counts, n_valid: hourly counts and valid minutes of one channel (e.g. gcr_counts, n_valid_gcr).
        mask: hours to ignore (weight 0, e.g. sep_gcr); hours with NaN counts are ignored too.
        fall_h, tau_h: template shape (hours).
        pre_h, post_h: window before / after t0 (hours).
        phi: overdispersion of the counts.
        level_h: window of the smooth level of the weights (hours).
        min_pre_h, min_energy: rows with fewer than min_pre_h valid hours in [t0 - pre_h, t0) or less than
            min_energy of the template energy (sum of s^2) on valid hours are NaN.
        quadratic: background b0 + b1 u + b2 u^2 (u = days after t0) instead of linear: follows the curvature of
            slow variations, at the cost of part of the signal of slow FDs (T still N(0, 1) under the null with
            Poisson noise).
        red_modes, red_var: "whitened" B2 (NOTES §7 B2). Principal modes U (window hours x r) and variances
            lambda (relative units, noise.red_modes) of the slow GCR variations: they are added to the background
            with a Gaussian prior of variance lambda_j * level(t0)^2, which is the generalised least-squares fit
            with noise covariance diag(phi r / n) + level^2 U diag(lambda) U^T (mixed-model equations / Woodbury
            identity). T is then N(0, 1) under the null if the noise model is right, and the depth is relative to
            the fitted background at t0 (linear part + modes).
    Returns:
        T, depth, depth_err, b0 (counts per minute), n_pre, energy on the index of `counts`.
    """
    full, ok, level, w, wy = _scan_weights(counts, n_valid, mask, phi, level_h)
    M, rhs, n_pre, energy, n_lin, U = _normal_equations(ok, level, w, wy, fall_h, tau_h, pre_h, post_h, quadratic,
                                                        red_modes, red_var)
    out = pd.DataFrame(np.nan, index=full, columns=["T", "depth", "depth_err", "b0"])
    good = (n_pre >= min_pre_h) & (energy >= min_energy)
    if good.any():
        _solve_scan(out, good, M, rhs, n_lin, U, pre_h)
    out["n_pre"] = n_pre.astype(int)
    out["energy"] = energy
    return out.reindex(counts.index)


def matched_filter_bank(counts: pd.Series, n_valid: pd.Series, mask: pd.Series | None = None,
                        bank: list[tuple[float, float]] | None = None, **kwargs) -> pd.DataFrame:
    """B2 phase 1 with a bank of template shapes (template_bank): matched_filter_scan for every (fall_h, tau_h), then
    per hour the best shape.

    Mirror test: with every SEP hour masked, the peaks of T_rise above a threshold estimate the false alarms of T at
    that threshold, if the slow GCR variations are symmetric in sign.

    Args:
        counts, n_valid, mask: as in `matched_filter_scan`.
        bank: (fall_h, tau_h) pairs, None = `template_bank()`.
        **kwargs: other arguments of `matched_filter_scan`.
    Returns:
        T (max over the shapes) with the depth, depth_err, fall_h and tau_d of the best shape, and T_rise = max over
        the shapes of -T_k (the same search for FD-shaped RISES: fast rise, slow return) with its fall_h_rise and
        tau_d_rise; NaN on hours without any score.
    """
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
        """Column `col` of the scan of the chosen shape k at every hour."""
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
    """Candidates from a matched-filter scan: one peak per run of consecutive hours with scan[col] > threshold
    (onset = hour of the maximum), then peaks less than merge_gap_h apart are merged, keeping the highest.

    Args:
        scan: output of `matched_filter_bank` (or of a single scan).
        threshold: score threshold.
        col: score column.
        merge_gap_h: merging distance (hours).
    Returns:
        onset, score, run_h (hours above the threshold in the run) and the other columns of the scan at the onset.
    """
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


# ------------------------------------------------------------------------------------------------
# B2 on the two parts of gcr (NOTES §7 B2, §7.2 "Coherence"): ch8 (proton head) and the electron part
# e3-e7 (electron head) measure the same GCR flux with independent counting noise. A real FD lowers
# both; an artefact of one detector head lowers one only; the decay of an SEP lowers ch8 more (SEP
# excess of ch8 1.0-1.7 x that of gcr, NOTES §6.3).
# ------------------------------------------------------------------------------------------------

# Depth of the electron part relative to ch8 for a real FD: mean and std of the uniform range 0.8-1.05
# of the injector (config synthetic.fd.channel_ratio.electrons; 0.99 on the reference FDs of 2025,
# 0.8 in January, NOTES §2.4).
ELECTRON_RATIO = (0.925, 0.072)


def matched_filter_parts(parts: dict, choice: pd.DataFrame, mask: pd.Series | None = None,
                         phi: dict | None = None, bank: list[tuple[float, float]] | None = None,
                         **kwargs) -> pd.DataFrame:
    """B2 phase 1 on separate measurements of the same flux, with the template of every hour chosen on the combined
    channel, so that the amplitudes of the parts compare the same shape at the same onset.

    Args:
        parts: {name: (counts, n_valid)}, e.g. {"ch8": (ch8_counts, n_valid_ch), "electrons":
            (dataset.electron_counts(h), n_valid_gcr)}.
        choice: output of matched_filter_bank on the combined channel (columns fall_h, tau_d).
        mask: hours to ignore.
        phi: overdispersion per part (default 1).
        bank: template bank (None = `template_bank()`).
        **kwargs: other arguments of `matched_filter_scan`.
    Returns:
        T_<name>, depth_<name>, depth_err_<name> on the index of `choice` (NaN where the combined channel has no
        score).
    """
    bank = template_bank() if bank is None else bank
    fall = choice["fall_h"].to_numpy(dtype=float)
    tau_h = 24.0 * choice["tau_d"].to_numpy(dtype=float)
    out = pd.DataFrame(index=choice.index)
    for name, (counts, n_valid) in parts.items():
        res = {c: np.full(len(choice), np.nan) for c in ("T", "depth", "depth_err")}
        for f, t in bank:
            sel = np.isclose(fall, f) & np.isclose(tau_h, t)
            if not sel.any():
                continue
            r = matched_filter_scan(counts, n_valid, mask, fall_h=f, tau_h=t, phi=(phi or {}).get(name, 1.0),
                                    **kwargs).reindex(choice.index)
            for c in res:
                res[c][sel] = r[c].to_numpy()[sel]
        for c in res:
            out[f"{c}_{name}"] = res[c]
    return out


def coherence_z(depth_ref, err_ref, depth_other, err_other, ratio: float = ELECTRON_RATIO[0],
                ratio_sd: float = ELECTRON_RATIO[1]):
    """Coherence of two depth estimates of the same FD (e.g. ref = ch8, other = electron part):

        z = (d_other - r d_ref) / sqrt(err_other^2 + r^2 err_ref^2 + (ratio_sd d_ref)^2),

    r = expected depth ratio other / ref. With independent counting noise and a real FD, z ~ N(0, 1);
    |z| >> 1 = the two heads disagree: z > 0 the other part drops more than expected (e.g. an artefact of
    the electron head), z < 0 the reference drops more (e.g. the decay of an SEP, stronger in ch8).
    The slow GCR variations common to both parts cancel in the difference.

    Args:
        depth_ref, err_ref: depth and error of the reference part (scalars or arrays).
        depth_other, err_other: the same for the other part.
        ratio, ratio_sd: expected depth ratio other / ref and its spread.
    Returns:
        z, same shape as the inputs.
    """
    d1, e1 = np.asarray(depth_ref, dtype=float), np.asarray(err_ref, dtype=float)
    d2, e2 = np.asarray(depth_other, dtype=float), np.asarray(err_other, dtype=float)
    return (d2 - ratio * d1) / np.sqrt(e2 ** 2 + ratio ** 2 * e1 ** 2 + (ratio_sd * d1) ** 2)


# ------------------------------------------------------------------------------------------------
# B2, phase 2: Poisson fit around a candidate (NOTES §7 B2, §6.4): onset with a profile-likelihood
# interval, depth, main-phase duration and recovery time, on the hourly COUNTS.
# ------------------------------------------------------------------------------------------------

def _shape_and_grads(t_h: np.ndarray, t0: float, fall_h: float, tau_h: float, oversample: int = 4):
    """fd_shape averaged over the hourly bins [t, t + 1) with the onset at t0 (hours, any real value),
    and its derivatives with respect to log(fall_h) and log(tau_h)."""
    sub = (np.arange(oversample) + 0.5) / oversample
    u = t_h[:, None] + sub[None, :] - t0
    ramp = (u >= 0) & (u < fall_h)
    rec = u >= fall_h
    e = np.exp(-np.where(rec, u - fall_h, 0.0) / tau_h)
    s = np.where(ramp, u / fall_h, np.where(rec, e, 0.0))
    ds_lf = np.where(ramp, -u / fall_h, np.where(rec, e * fall_h / tau_h, 0.0))
    ds_lt = np.where(rec, e * (u - fall_h) / tau_h, 0.0)
    return s.mean(axis=1), ds_lf.mean(axis=1), ds_lt.mean(axis=1)


def _poisson_terms(p, t0, t_h, u_d, N, n, w):
    """Half Poisson deviance (= negative log-likelihood up to a constant), its gradient and the
    derivatives of the expected counts, for mu = n exp(b0 + b1 u) (1 - A s)."""
    b0, b1, A, lf, lt = p
    s, ds_lf, ds_lt = _shape_and_grads(t_h, t0, np.exp(lf), np.exp(lt))
    L = n * np.exp(b0 + b1 * u_d)
    mu = L * (1 - A * s)
    dmu = np.stack([mu, mu * u_d, -L * s, -L * A * ds_lf, -L * A * ds_lt])
    with np.errstate(divide="ignore", invalid="ignore"):
        dev = mu - N + np.where(N > 0, N * np.log(np.where(N > 0, N, 1.0) / mu), 0.0)
    r = w * (1 - N / mu)
    return float(np.sum(w * dev)), dmu @ r, mu, dmu


def _profile_scan(fit, search_before_h: float, search_after_h: float, step_h: float, fine_step_h: float,
                  fine_half_h: float, fixed_x0: list) -> dict:
    """Profile likelihood of the onset for `poisson_fd_fit`: fit at every t0 of the coarse grid (step_h), each
    fit started from the previous solution and from the fixed starts (the profile is smooth in t0, so the warm
    start avoids most local minima), then on the fine grid (fine_step_h) within +-fine_half_h of the best point.

    Args:
        fit: fit(t0, list of starting points) -> scipy OptimizeResult (fun = minus log-likelihood).
        search_before_h, search_after_h: onsets searched in [-search_before_h, search_after_h] (hours from the
            onset guess).
        step_h, fine_step_h, fine_half_h: coarse step, fine step and half-width of the fine grid (hours).
        fixed_x0: starting points used at every t0 of the coarse grid.
    Returns:
        {t0 (hours, rounded to 1e-6): (minus log-likelihood, best parameters)}.
    """
    res, prev = {}, None
    for t0 in np.arange(-search_before_h, search_after_h + 1e-9, step_h):
        r = fit(float(t0), ([prev] if prev is not None else []) + fixed_x0)
        res[round(float(t0), 6)], prev = (r.fun, r.x), r.x
    tb = min(res, key=lambda k: res[k][0])
    prev = res[tb][1]
    for t0 in np.arange(max(tb - fine_half_h, -search_before_h), min(tb + fine_half_h, search_after_h) + 1e-9,
                        fine_step_h):
        key = round(float(t0), 6)
        if key not in res:
            r = fit(key, [prev, res[tb][1]])
            res[key], prev = (r.fun, r.x), r.x
    return res


def _wilks_interval(grid: np.ndarray, lam: np.ndarray, level: float):
    """Onsets with Lambda = 2 [l_p(best) - l_p(t0)] / phi <= level (Wilks), bounds linearly interpolated between
    grid points.

    Args:
        grid: onsets of the profile (hours, sorted); lam: Lambda at each of them; level: 1 (68 %) or 3.84 (95 %).
    Returns:
        t_lo, t_hi (hull of the set), contiguous (the set is one run of grid points), at_edge (the set touches
        an end of the search range).
    """
    inside = np.flatnonzero(lam <= level)
    lo, hi = inside.min(), inside.max()
    t_lo, t_hi = grid[lo], grid[hi]
    if lo > 0:  # linear interpolation of the crossing
        t_lo = grid[lo - 1] + (level - lam[lo - 1]) / (lam[lo] - lam[lo - 1]) * (grid[lo] - grid[lo - 1])
    if hi < len(grid) - 1:
        t_hi = grid[hi] + (level - lam[hi]) / (lam[hi + 1] - lam[hi]) * (grid[hi + 1] - grid[hi])
    contiguous = len(inside) == hi - lo + 1
    return t_lo, t_hi, contiguous, lo == 0 or hi == len(grid) - 1


def _fit_window(counts: pd.Series, n_valid: pd.Series, mask: pd.Series | None, tc: pd.Timestamp,
                w0: pd.Timestamp, w1: pd.Timestamp):
    """Hourly data of the fit window [w0, w1) of `poisson_fd_fit`.

    Args:
        counts, n_valid, mask: as in `poisson_fd_fit`; tc: onset guess; w0, w1: window.
    Returns:
        N, n (counts and valid minutes, NaN where missing), ok (valid and not masked), t_h (hours from tc).
    """
    idx = pd.date_range(w0, w1, freq="1h", inclusive="left")
    N = counts.reindex(idx).to_numpy(dtype=float)
    n = n_valid.reindex(idx).to_numpy(dtype=float)
    ok = np.isfinite(N) & np.isfinite(n) & (n > 0)
    if mask is not None:
        ok &= ~mask.reindex(idx).astype("boolean").fillna(False).to_numpy(dtype=bool)
    t_h = (idx - tc) / pd.Timedelta("1h")
    return N, n, ok, np.asarray(t_h, dtype=float)


def _start_points(start: dict | None, pre_rate: float) -> list:
    """Fixed starting points (b0, b1, A, log fall_h, log tau_h) of every fit of `poisson_fd_fit`: the phase-1 shape
    (`start`, default 12 h / 72 h) and two fixed shapes."""
    st = start or {}
    A0 = float(np.clip(st.get("depth", 0.03), 0.005, 0.5))
    starts_shape = [(st.get("fall_h", 12.0), st.get("tau_h", 72.0)), (6.0, 48.0), (48.0, 120.0)]
    return [np.array([np.log(pre_rate), 0.0, A0, np.log(f), np.log(tau)]) for f, tau in starts_shape]


def _fd_fit_result(res: dict, data: tuple, ok: np.ndarray, pre_rate: float, bounds: list, phi_min: float,
                   phi_max_reliable: float, tc: pd.Timestamp, w0: pd.Timestamp, w1: pd.Timestamp) -> dict:
    """Results of `poisson_fd_fit` from its profile scan: best onset, phi, Wilks intervals, Fisher error of the depth,
    likelihood ratio against the background only, reliability flags.

    Args:
        res: output of `_profile_scan`; data: (t_h, u_d, N, n, w) of the fit window; ok: valid hours.
        pre_rate: rate before the searched onsets (start of the background-only fit); bounds: of the parameters.
        phi_min, phi_max_reliable: as in `poisson_fd_fit`; tc: onset guess; w0, w1: fit window.
    Returns:
        The keys of the `poisson_fd_fit` result from "ok" to "profile_lambda".
    """
    from scipy.optimize import minimize

    t_h, u_d, N, n, w = data
    grid = np.array(sorted(res))
    prof = np.array([res[k][0] for k in grid])
    sols = [res[k][1] for k in grid]
    kb = int(np.argmin(prof))
    t0b, xb = grid[kb], sols[kb]
    _, _, mu, dmu = _poisson_terms(xb, t0b, t_h, u_d, N, n, w)
    dof = max(int(ok.sum()) - 6, 1)
    phi = max(float(np.sum(w * (N - mu) ** 2 / mu)) / dof, phi_min)
    # background only (A = 0)
    b_bounds = [(None, None), (-0.2, 0.2), (0.0, 0.0), bounds[3], bounds[4]]
    rb = minimize(lambda p: _poisson_terms(p, 0.0, t_h, u_d, N, n, w)[:2],
                  np.array([np.log(pre_rate), 0.0, 0.0, np.log(12.0), np.log(72.0)]), jac=True,
                  method="L-BFGS-B", bounds=b_bounds)
    lam = 2 * (prof - prof[kb]) / phi
    lo68, hi68, cont68, _ = _wilks_interval(grid, lam, 1.0)
    lo95, hi95, _, edge95 = _wilks_interval(grid, lam, 3.84)
    info = (dmu * (w / mu)) @ dmu.T
    try:
        cov = phi * np.linalg.inv(info)
        depth_err = float(np.sqrt(cov[2, 2])) if cov[2, 2] > 0 else np.nan
    except np.linalg.LinAlgError:
        depth_err = np.nan
    in68 = (t_h >= np.floor(lo68)) & (t_h <= np.ceil(hi68))
    H = pd.Timedelta("1h")
    return {
        "ok": True, "onset": tc + t0b * H, "onset_lo68": tc + lo68 * H, "onset_hi68": tc + hi68 * H,
        "onset_lo95": tc + lo95 * H, "onset_hi95": tc + hi95 * H, "ci68_contiguous": bool(cont68),
        "ci_at_edge": bool(edge95), "depth": float(xb[2]), "depth_err": depth_err,
        "fall_h": float(np.exp(xb[3])), "tau_d": float(np.exp(xb[4]) / 24.0),
        "lr": float(2 * (rb.fun - prof[kb]) / phi), "phi": phi,
        "masked_frac_ci68": float(1 - ok[in68].mean()) if in68.any() else np.nan,
        "fall_at_bound": bool(xb[3] <= np.log(1.02) or xb[3] >= np.log(118.0)),
        "reliable": bool(not (xb[3] <= np.log(1.02) or xb[3] >= np.log(118.0)) and not edge95
                         and phi <= phi_max_reliable),
        "bg_rate": float(np.exp(xb[0] + xb[1] * t0b / 24.0)), "bg_slope_d": float(xb[1]),
        "fit_start": w0, "fit_end": w1,
        "profile_t0_h": grid, "profile_lambda": lam,
    }


def poisson_fd_fit(counts: pd.Series, n_valid: pd.Series, onset_guess: pd.Timestamp,
                   mask: pd.Series | None = None, search_before_h: int = 96, search_after_h: int = 24,
                   pre_h: int = 72, post_h: int = 240, step_h: float = 3.0, fine_step_h: float = 0.5,
                   fine_half_h: float = 6.0, phi_min: float = 1.0, phi_max_reliable: float = 2.5,
                   start: dict | None = None) -> dict:
    """B2 phase 2 around one candidate. Model of the hourly counts (Poisson, overdispersion phi):

        mu_i = n_i exp(b0 + b1 (t_i - t_c)) [1 - A s(t_i; t0, fall_h, tau_h)],

    s = unit-depth FD shape (linear fall, exponential recovery, averaged over each hour). The window is
    fixed, [onset_guess - search_before_h - pre_h, onset_guess + search_after_h + post_h), so every
    onset t0 in [onset_guess - search_before_h, onset_guess + search_after_h] is compared on the same
    data: profile log-likelihood l_p(t0) = max over (b0, b1, A, fall_h, tau_h) (L-BFGS-B, analytic
    gradient), on a grid of step_h (warm start + phase-1 start + 2 fixed shapes), refined with
    fine_step_h within +-fine_half_h of the best point (warm start) (`_profile_scan`). Onset = argmax;
    intervals = t0 with Lambda = 2 [l_p(best) - l_p(t0)] / phi <= 1 (68 %) and <= 3.84 (95 %) (Wilks,
    linear interpolation between grid points; the hull if the set is not contiguous: `_wilks_interval`).
    phi = Pearson chi2 / dof of the best fit (>= phi_min): it also absorbs the slow variations not in the
    model, so the intervals widen with them. Masked hours (gap, SEP) have weight 0. depth_err from the Fisher
    information x phi at the best onset. lr = 2 [l(best) - l(background only)] / phi.
    reliable = False when the fitted main phase is at its bounds (1 h or 120 h), the 95 % interval
    touches the search range or phi > phi_max_reliable: then the phase-1 onset is the better estimate.

    Checked on 155 V5 injections into the real gcr counts (27/11, NOTES §7 B2): median onset error +1 h
    (phase 1: +7 h), 68 % of the errors within 11.5 h (phase 1: 20 h), 5.5 h above 14 % depth; but a
    tail of early onsets (fitted ramp too long; 17 % beyond 24 h) and intervals much too narrow:
    coverage 25 % (68 % interval) and 46 % (95 %) -> use them only as a relative measure; t0 is not a
    regular parameter (kinks of the ramp), and the real shapes and slow variations are not in the model.

    Args:
        counts, n_valid: hourly counts and valid minutes of the channel.
        onset_guess: phase-1 onset (t_c).
        mask: hours to ignore (e.g. sep_gcr).
        search_before_h, search_after_h: onsets searched in [t_c - before, t_c + after] (hours).
        pre_h, post_h: data before the earliest / after the latest searched onset (hours).
        step_h, fine_step_h, fine_half_h: coarse grid step, fine grid step and half-width (hours).
        phi_min: lower bound of phi; phi_max_reliable: larger phi -> reliable = False.
        start: optional {"depth", "fall_h", "tau_h"} from phase 1.
    Returns:
        Dict with ok (False if the window has less than 50 % valid hours, then only n_used) and n_used; when ok:
        onset, onset_lo68 / onset_hi68 / onset_lo95 / onset_hi95, ci68_contiguous, ci_at_edge, depth, depth_err,
        fall_h, tau_d, lr, phi, masked_frac_ci68, fall_at_bound, reliable, bg_rate (counts/min at the onset) and
        bg_slope_d (relative change per day) of the fitted background, fit_start / fit_end (the window; with
        bg_rate and bg_slope_d, `fd_model_rate` redraws the fitted model), profile_t0_h and profile_lambda.
    """
    from scipy.optimize import minimize

    tc = pd.Timestamp(onset_guess)
    w0 = tc - pd.Timedelta(hours=search_before_h + pre_h)
    w1 = tc + pd.Timedelta(hours=search_after_h + post_h)
    N, n, ok, t_h = _fit_window(counts, n_valid, mask, tc, w0, w1)
    out = {"ok": False, "n_used": int(ok.sum())}
    if ok.mean() < 0.5:
        return out
    u_d = t_h / 24.0
    w = ok.astype(float)
    N = np.where(ok, N, 0.0)
    n = np.where(ok, n, 1.0)
    pre_rate = np.median(N[ok & (t_h < -search_before_h)] / n[ok & (t_h < -search_before_h)]) \
        if (ok & (t_h < -search_before_h)).any() else np.median(N[ok] / n[ok])
    bounds = [(None, None), (-0.2, 0.2), (0.0, 0.6), (0.0, np.log(120.0)), (np.log(6.0), np.log(360.0))]

    def fit(t0, x0s):
        """Best of the L-BFGS-B fits at onset t0 from the starting points x0s."""
        best = None
        for x0 in x0s:
            r = minimize(lambda p: _poisson_terms(p, t0, t_h, u_d, N, n, w)[:2], x0, jac=True,
                         method="L-BFGS-B", bounds=bounds)
            if best is None or r.fun < best.fun:
                best = r
        return best

    res = _profile_scan(fit, search_before_h, search_after_h, step_h, fine_step_h, fine_half_h,
                        _start_points(start, pre_rate))
    out.update(_fd_fit_result(res, (t_h, u_d, N, n, w), ok, pre_rate, bounds, phi_min, phi_max_reliable, tc, w0, w1))
    return out


def fd_model_rate(index: pd.DatetimeIndex, onset: pd.Timestamp, depth: float, fall_h: float, tau_d: float,
                  bg_rate: float, bg_slope_d: float) -> pd.DataFrame:
    """Model of poisson_fd_fit as an hourly rate (counts/min) on the hourly bins of `index` (bin start):
    background = bg_rate exp(bg_slope_d u), u = days after the onset at the bin start (as in the fit);
    model = background (1 - depth s), s = fd_shape averaged over each bin.

    Args:
        index: hourly bins.
        onset, depth (> 0), fall_h, tau_d: fitted FD.
        bg_rate, bg_slope_d: fitted background.
    Returns:
        DataFrame with the columns model and background.
    """
    t_h = np.asarray((pd.DatetimeIndex(index) - pd.Timestamp(onset)) / pd.Timedelta("1h"), dtype=float)
    s, _, _ = _shape_and_grads(t_h, 0.0, float(fall_h), 24.0 * float(tau_d))
    bg = bg_rate * np.exp(bg_slope_d * t_h / 24.0)
    return pd.DataFrame({"model": bg * (1 - depth * s), "background": bg}, index=index)
