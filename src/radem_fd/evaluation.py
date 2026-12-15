"""Event-level evaluation and matching with NASA predictions."""
import numpy as np
import pandas as pd


def match_events(detected: pd.Series, reference: pd.Series, tol_h: float) -> pd.DataFrame:
    """Greedy one-to-one matching of detected onsets to reference times within +-tol_h: the reference events in time
    order, each taking the nearest detection not used yet.

    Args:
        detected: detected onsets; reference: true onsets.
        tol_h: largest |lag| of a match (hours).
    Returns:
        One row per reference event: ref_time, det_time (NaT if missed), lag_h = det - ref (hours).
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
    """Event-level precision, recall, F1 and onset timing error, with the one-to-one matching of `match_events`.

    Args:
        detected: detected onset times.
        reference: true onset times (e.g. injected FDs).
        tol_h: largest |detected - reference| for a match (hours).
    Returns:
        Dict with tol_h, tp, n_detected, n_reference, precision, recall, f1 (0 without matches) and
        timing_mae_h (mean |lag| of the matches).
    """
    m = match_events(detected, reference, tol_h)
    tp = int(m.det_time.notna().sum())
    n_det, n_ref = len(detected), len(reference)
    precision = tp / n_det if n_det else np.nan
    recall = tp / n_ref if n_ref else np.nan
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return {"tol_h": tol_h, "tp": tp, "n_detected": n_det, "n_reference": n_ref,
            "precision": precision, "recall": recall, "f1": f1,
            "timing_mae_h": float(m.lag_h.abs().mean()) if tp else np.nan}


# ------------------------------------------------------------------ NASA predictions
# match_events above is one-to-one (right for synthetic events). For the NASA predictions the matching
# is many-to-one: several CMEs predicted within a few hours reach JUICE as one structure and give
# one FD, which confirms all of them.

IMPACT_RANK = {"Impact": 0, "Minor Impact": 1, "Glancing Blow": 2}   # strongest first


def _seconds(times) -> np.ndarray:
    """UTC times as int64 seconds, whatever the datetime unit of the input."""
    return pd.DatetimeIndex(times).as_unit("s").asi8


def _times(seconds) -> pd.DatetimeIndex:
    """UTC timestamps from seconds since 1970 (inverse of `_seconds`)."""
    return pd.to_datetime(np.asarray(seconds, dtype="int64"), unit="s", utc=True)


def group_predictions(times, span_h: float = 48, rule: str = "span") -> np.ndarray:
    """Group id of each prediction: several CMEs predicted within a few hours reach JUICE as one structure.

    Args:
        times: predicted times (any order).
        span_h: grouping distance (hours).
        rule: "span": a new group starts when a prediction is more than `span_h` after the FIRST one of the current
            group (a group lasts at most span_h); "chain": when it is more than `span_h` after the PREVIOUS one
            (single linkage; in active periods a chain lasts days, e.g. 01-06/01/2025).
    Returns:
        Group ids in input order, numbered in time order.
    """
    if rule not in ("span", "chain"):
        raise ValueError(f"rule must be 'span' or 'chain', not {rule!r}")
    t = _seconds(times)
    gid = np.empty(len(t), dtype=int)
    g, ref = -1, None
    for i in np.argsort(t, kind="stable"):
        if ref is None or t[i] - ref > span_h * 3600:
            g, ref = g + 1, t[i]
        elif rule == "chain":
            ref = t[i]
        gid[i] = g
    return gid


def window_bad_fraction(bad: pd.Series, times, half_h: float) -> np.ndarray:
    """Fraction of the hourly bins in [t - half_h, t + half_h] that cannot be judged.

    Args:
        bad: bool Series on a regular hourly grid, True = gap, no baseline or SEP contamination (`sep_gcr`).
            Bins outside the grid count as bad.
        times: window centres.
        half_h: half-width of the window (hours).
    Returns:
        One fraction per time.
    """
    g = _seconds(bad.index)
    if len(g) > 1 and not (np.diff(g) == 3600).all():
        raise ValueError("bad must be on a regular hourly grid (e.g. .asfreq('1h', fill_value=True))")
    t = _seconds(times)
    k_lo = np.ceil((t - half_h * 3600 - g[0]) / 3600).astype(int)       # first bin in the window
    k_hi = np.floor((t + half_h * 3600 - g[0]) / 3600).astype(int)      # last bin in the window
    n_exp = k_hi - k_lo + 1
    a = np.clip(k_lo, 0, len(g))
    b = np.maximum(np.clip(k_hi + 1, 0, len(g)), a)
    cs = np.concatenate([[0], np.cumsum(bad.to_numpy(dtype=bool))])
    n_bad, n_in = cs[b] - cs[a], b - a
    return (n_bad + n_exp - n_in) / n_exp


def candidates_near(onsets, times, tol_h: float):
    """FD onsets near each time.

    Args:
        onsets: FD onsets; times: reference times (e.g. predictions).
        tol_h: half-width of the window (hours).
    Returns:
        For each time: number of onsets within ±tol_h, nearest onset (any distance; NaT if there are no onsets)
        and its lag in hours (onset - time).
    """
    on, t = np.sort(_seconds(onsets)), _seconds(times)
    n = np.searchsorted(on, t + tol_h * 3600, "right") - np.searchsorted(on, t - tol_h * 3600, "left")
    if len(on) == 0:
        return n, pd.DatetimeIndex([pd.NaT] * len(t), tz="UTC"), np.full(len(t), np.nan)
    j = np.searchsorted(on, t)
    prev, nxt = on[np.clip(j - 1, 0, len(on) - 1)], on[np.clip(j, 0, len(on) - 1)]
    near = np.where(np.abs(prev - t) <= np.abs(nxt - t), prev, nxt)
    return n, _times(near), (near - t) / 3600


def prediction_status(n_in_window, bad_frac, max_bad_frac: float = 0.5) -> np.ndarray:
    """Status of each prediction window.

    Args:
        n_in_window: FD onsets in the window (`candidates_near`).
        bad_frac: fraction of the window that cannot be judged (`window_bad_fraction`).
        max_bad_frac: largest bad fraction of a judgeable window.
    Returns:
        confirmed: at least one FD onset in the window (even if part of it is bad: the FD was seen); otherwise
        undeterminable if more than max_bad_frac of the window cannot be judged; otherwise not_observed (good
        data, no FD above the detection limit).
    """
    n, f = np.asarray(n_in_window), np.asarray(bad_frac)
    return np.where(n > 0, "confirmed", np.where(f > max_bad_frac, "undeterminable", "not_observed"))


def confirmed_fraction(status) -> float:
    """Confirmed fraction of a set of statuses; the undeterminable ones are left out.

    Args:
        status: statuses (`prediction_status`).
    Returns:
        confirmed / (confirmed + not_observed), NaN if both are 0.
    """
    s = pd.Series(np.asarray(status))
    n = s.isin(["confirmed", "not_observed"]).sum()
    return float((s == "confirmed").sum() / n) if n else np.nan


def group_table(per_pred: pd.DataFrame) -> pd.DataFrame:
    """One row per group of predictions.

    Args:
        per_pred: per-prediction table of `nasa_comparison` (group, predicted_impact_time, impact_type, status).
    Returns:
        group, first and last predicted time, number of predictions, strongest impact type, status = confirmed if
        any prediction is confirmed, else not_observed if any has a usable window, else undeterminable.
    """
    def one(d):
        """Summary of one group of predictions: first / last time, size, strongest impact type, status."""
        st = set(d["status"])
        status = ("confirmed" if "confirmed" in st else
                  "not_observed" if "not_observed" in st else "undeterminable")
        types = sorted(d["impact_type"], key=lambda x: IMPACT_RANK.get(x, 99))
        return pd.Series({"first_prediction": d["predicted_impact_time"].min(),
                          "last_prediction": d["predicted_impact_time"].max(),
                          "n_predictions": len(d), "impact_type": types[0], "status": status})
    return per_pred.groupby("group").apply(one).reset_index()


def nasa_comparison(detections: pd.DataFrame, nasa: pd.DataFrame, tol_h: float,
                    bad: pd.Series | None = None, max_bad_frac: float = 0.5,
                    group_span_h: float = 48, group_rule: str = "span") -> pd.DataFrame:
    """Many-to-one matching of an FD catalogue with the NASA predictions: one FD can confirm all the
    predictions of a burst.

    Args:
        detections: FD catalogue (column `onset`).
        nasa: predictions (predicted_impact_time, impact_type, ...).
        tol_h: match tolerance (hours).
        bad: hours that cannot be judged (`window_bad_fraction`), None = all judgeable.
        max_bad_frac: see `prediction_status`.
        group_span_h, group_rule: see `group_predictions`.
    Returns:
        One row per prediction, sorted in time, with: group, n_candidates (FD onsets within ±tol_h), ambiguous
        (more than one), fd_onset and lag_h of the nearest one (onset - prediction, only if in the window),
        candidates (all of them, "dd/mm HH:MM (lag h)"), bad_frac of the window (0 if `bad` is None) and status.
    """
    out = nasa.sort_values("predicted_impact_time").reset_index(drop=True).copy()
    t = out["predicted_impact_time"]
    on = pd.DatetimeIndex(detections["onset"]).sort_values()
    n, near, lag = candidates_near(on, t, tol_h)
    hit = n > 0
    out["group"] = group_predictions(t, group_span_h, group_rule)
    out["n_candidates"] = n
    out["ambiguous"] = n > 1
    out["fd_onset"] = pd.Series(near, index=out.index).where(hit)
    out["lag_h"] = np.where(hit, lag, np.nan)
    on_s, t_s = _seconds(on), _seconds(t)
    out["candidates"] = ["; ".join(f"{o:%d/%m %H:%M} ({(os - ts) / 3600:+.0f} h)"
                                   for o, os in zip(on, on_s) if abs(os - ts) <= tol_h * 3600)
                         for ts in t_s]
    out["bad_frac"] = (window_bad_fraction(bad, t, tol_h) if bad is not None
                       else np.zeros(len(out)))
    out["status"] = prediction_status(n, out["bad_frac"], max_bad_frac)
    return out


def candidate_prediction_pairs(detections: pd.DataFrame, nasa: pd.DataFrame,
                               window_h: float = 72) -> pd.DataFrame:
    """All (FD candidate, prediction) pairs with |onset - prediction| <= window_h: for the lag distribution (a
    systematic bias of NASA shows up as a shifted peak) and for the catalogue.

    Args:
        detections: FD catalogue (onset, optional depth and onset_in_sep_tail).
        nasa: predictions.
        window_h: largest |lag| (hours).
    Returns:
        One row per pair: onset (+ depth, onset_in_sep_tail if present), predicted_impact_time, impact_type,
        activity_id, lag_h.
    """
    rows = []
    for _, c in detections.iterrows():
        lag = (pd.Timestamp(c["onset"]) - nasa["predicted_impact_time"]) / pd.Timedelta("1h")
        for i in np.flatnonzero((lag.abs() <= window_h).to_numpy()):
            p = nasa.iloc[i]
            rows.append({"onset": c["onset"], **{k: c[k] for k in ("depth", "onset_in_sep_tail")
                                                  if k in c},
                         "predicted_impact_time": p["predicted_impact_time"],
                         "impact_type": p["impact_type"], "activity_id": p.get("activity_id"),
                         "lag_h": float(lag.iloc[i])})
    return pd.DataFrame(rows)


def group_lags(times, types, groups, onsets, tol_h: float) -> pd.DataFrame:
    """One lag per group of NASA predictions (groups as in `nasa_comparison`), for the lag histograms.

    Args:
        times: predicted arrival times (one per prediction).
        types: impact type of each prediction.
        groups: group id of each prediction (column `group` of `nasa_comparison`; kept when the times are
            shifted for a null model).
        onsets: FD onsets of a catalogue.
        tol_h: match tolerance (hours).
    Returns:
        One row per group, sorted by group: impact_type (strongest of the group), matched (an onset within
        ±tol_h of at least one prediction of the group: the `confirmed` rule of `group_table`), ref_time and
        ref_type (the prediction of the group closest to its nearest onset; among the matched ones if the group
        is matched), fd_onset and lag_h = fd_onset - ref_time in hours (for an unmatched group: the nearest
        onset at any distance; NaN if there are no onsets).
    """
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(times)), utc=True))
    n, near, lag = candidates_near(onsets, t, tol_h)
    d = pd.DataFrame({"group": np.asarray(groups), "ref_type": np.asarray(types), "ref_time": t,
                      "fd_onset": near, "lag_h": lag, "matched": n > 0})
    d["_rank"] = d["ref_type"].map(IMPACT_RANK).fillna(99)
    d["_abs"] = d["lag_h"].abs().fillna(np.inf)
    d["impact_type"] = d.groupby("group")["_rank"].transform("min").map({v: k for k, v in IMPACT_RANK.items()})
    first = d.sort_values(["group", "matched", "_abs"], ascending=[True, False, True]).drop_duplicates("group")
    return first[["group", "impact_type", "matched", "ref_time", "ref_type", "fd_onset", "lag_h"]].reset_index(drop=True)


def median_ci(x, n_boot: int = 5000, seed: int = 0, level: float = 0.95) -> tuple:
    """Median of x and its bootstrap percentile interval.

    Args:
        x: values (NaN ignored).
        n_boot: bootstrap resamples.
        seed: random seed.
        level: coverage of the interval.
    Returns:
        (median, low, high); NaNs if x is empty.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if not len(x):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = np.median(rng.choice(x, (n_boot, len(x))), axis=1)
    a = (1 - level) / 2
    return float(np.median(x)), float(np.quantile(b, a)), float(np.quantile(b, 1 - a))


def sign_test_p(x) -> float:
    """Two-sided exact sign test of "median = 0": binomial(n, 1/2) on the number of x > 0 (zeros dropped).

    Args:
        x: values (e.g. lags).
    Returns:
        The p-value (sum of the probabilities not larger than that of the observed count), NaN without non-zero
        values.
    """
    from math import comb
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x) & (x != 0)]
    n, k = len(x), int((x > 0).sum())
    if n == 0:
        return np.nan
    pk = np.array([comb(n, i) for i in range(n + 1)], dtype=float) / 2.0**n
    return float(min(1.0, pk[pk <= pk[k] * (1 + 1e-9)].sum()))


def paired_counts(hit_a, hit_b) -> dict:
    """Two detectors on the same events: how many each finds alone, and the exact McNemar test (sign test on the
    events found by one detector only; the events found by both or by neither carry no information on which is
    better).

    Args:
        hit_a, hit_b: detected or not, one value per event, same events in the same order.
    Returns:
        both, only_a, only_b, neither (counts) and p_mcnemar (two-sided; NaN if no event is found by one only).
    """
    a, b = np.asarray(hit_a, dtype=bool), np.asarray(hit_b, dtype=bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    return {"both": int((a & b).sum()), "only_a": only_a, "only_b": only_b, "neither": int((~a & ~b).sum()),
            "p_mcnemar": sign_test_p(np.r_[np.ones(only_a), -np.ones(only_b)])}


def fd_profile(h: pd.DataFrame, onset, channel: str = "gcr", smooth_h: int = 24, after_d: float = 8,
               pre_h: int = 72, mask: str = "sep_gcr", min_valid: float = 0.5) -> dict:
    """Shape of an FD from the hourly table, for the detailed event figures and table.

    Args:
        h: hourly PSA table (columns <channel>_xrel, ch1_rate, hi2_rate, sep_flag, `mask`).
        onset: FD onset.
        channel: GCR channel.
        smooth_h: centred running mean (hours) of x_rel, `mask` hours left out (at least 75 % valid).
        after_d: search window for the minimum (days after the onset).
        pre_h: hours before the onset for the pre-event level and the SEP peaks.
        mask: hourly flag of the hours where the GCR channel is SEP-contaminated.
        min_valid: minimum share of hours with data in the pre_h hours before and in the 48 h after the onset;
            below it the shape is not measured (an onset just before a data gap would give a minimum days later).
    Returns:
        pre_level (median x_rel of the pre_h hours before the onset, mask hours left out), depth (minimum of the
        smoothed x_rel minus pre_level, < 0), t_min, main_phase_h (t_min - onset), recovery_half_h (hours from
        t_min until half of the depth is recovered; NaN if not within the window), recovery_masked_frac (share
        of `mask` hours between t_min and that time: close to 1 = the recovery is not observed), ch1_peak / hi2_peak
        (maximum
        rate in [onset - pre_h, onset + 24 h] over the median of the quiet hours of the table: SEP strength),
        sep_flag_h_before (hours with sep_flag in the pre_h hours before the onset), measurable (False if the data
        before or right after the onset are mostly missing: then depth, t_min, main phase and recovery are NaN).
    """
    t0 = pd.Timestamp(onset)
    x = h[f"{channel}_xrel"].where(~h[mask].astype(bool)) if mask in h else h[f"{channel}_xrel"]
    sm = x.rolling(smooth_h, center=True, min_periods=int(0.75 * smooth_h)).mean()
    pre = x.loc[t0 - pd.Timedelta(hours=pre_h):t0 - pd.Timedelta("1h")]
    level = float(pre.median()) if pre.notna().any() else 0.0
    w = sm.loc[t0:t0 + pd.Timedelta(days=after_d)] - level
    has_data = h[f"{channel}_xrel"].notna()
    post_frac = has_data.loc[t0:t0 + pd.Timedelta("47h")].mean()
    pre_frac = has_data.loc[t0 - pd.Timedelta(hours=pre_h):t0 - pd.Timedelta("1h")].mean()
    measurable = bool(post_frac >= min_valid and pre_frac >= min_valid)
    out = {"pre_level": level, "depth": np.nan, "t_min": pd.NaT, "main_phase_h": np.nan, "recovery_half_h": np.nan,
           "recovery_masked_frac": np.nan, "measurable": measurable}
    if measurable and w.notna().any():
        tm = w.idxmin()
        d = float(w.min())
        after = w.loc[tm:]
        rec = after[after >= d / 2]
        t_rec = rec.index[0] if len(rec) else None
        span = h[mask].loc[tm:t_rec].astype(bool) if (mask in h and t_rec is not None) else pd.Series(dtype=bool)
        out.update({"depth": d, "t_min": tm, "main_phase_h": (tm - t0) / pd.Timedelta("1h"),
                    "recovery_half_h": (t_rec - tm) / pd.Timedelta("1h") if t_rec is not None else np.nan,
                    "recovery_masked_frac": float(span.mean()) if len(span) else np.nan})
    quiet = h["in_scope"].astype(bool) & ~h["sep_flag"].astype(bool) if "in_scope" in h else ~h["sep_flag"].astype(bool)
    win = h.loc[t0 - pd.Timedelta(hours=pre_h):t0 + pd.Timedelta("24h")]
    for c in ("ch1", "hi2"):
        if f"{c}_rate" in h:
            out[f"{c}_peak"] = float(win[f"{c}_rate"].max() / h.loc[quiet, f"{c}_rate"].median())
    out["sep_flag_h_before"] = int(h["sep_flag"].loc[t0 - pd.Timedelta(hours=pre_h):t0].astype(bool).sum())
    return out


def shift_circular(times, offset_h: float, start, end) -> pd.DatetimeIndex:
    """Times shifted by offset_h, wrapped around inside [start, end): null model that keeps the groups and the mix of
    impact types of the prediction list.

    Args:
        times: times; offset_h: shift (hours).
        start, end: period.
    Returns:
        The shifted UTC times.
    """
    t, s0, s1 = _seconds(times), _seconds([start])[0], _seconds([end])[0]
    return _times(s0 + (t - s0 + int(offset_h * 3600)) % (s1 - s0))


# ------------------------------------------------------------------------------------------------
# Realism of the injected FDs
# ------------------------------------------------------------------------------------------------
def merge_onsets(onsets, tol_h: float = 48) -> pd.DatetimeIndex:
    """Onsets of several catalogues as one list of events: onsets within tol_h of the first one of a group
    (`group_predictions`, rule "span") are one event, represented by its earliest onset.

    Args:
        onsets: onsets (any order, duplicates allowed).
        tol_h: grouping distance (hours).
    Returns:
        One onset per event.
    """
    t = pd.DatetimeIndex(pd.to_datetime(pd.Series(list(onsets)), utc=True)).sort_values()
    if not len(t):
        return t
    gid = group_predictions(t, span_h=tol_h, rule="span")
    return pd.DatetimeIndex(pd.Series(t).groupby(gid).min())


def depth_matched_sample(real, synthetic, n_per_real: int, n_bins: int = 5, rng=None) -> np.ndarray:
    """Positions of `synthetic` drawn so that their values (e.g. the observed depth of the drop) follow the
    distribution of `real`. Without this, a classifier real vs synthetic would mostly learn that the detected real
    FDs are deeper than the injected ones (the injector also makes very shallow FDs).

    Args:
        real: real values; synthetic: synthetic values (NaN and values outside the real range are never drawn).
        n_per_real: synthetic rows per real row in each bin.
        n_bins: bins = quantiles of the real values.
        rng: random generator or seed (passed to np.random.default_rng).
    Returns:
        Sorted positions in `synthetic` (drawn with replacement only where a bin has too few).
    """
    rng = np.random.default_rng(rng)
    r = np.asarray(real, dtype=float)
    r = r[np.isfinite(r)]
    x = np.asarray(synthetic, dtype=float)
    if not len(r):
        return np.empty(0, dtype=int)
    edges = np.unique(np.quantile(r, np.linspace(0, 1, n_bins + 1)))
    if len(edges) == 1:
        edges = np.array([edges[0], edges[0]])
    rb = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, len(edges) - 2)
    ok = np.isfinite(x) & (x >= edges[0]) & (x <= edges[-1])
    xb = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        k = int((rb == b).sum()) * n_per_real
        pool = np.flatnonzero(ok & (xb == b))
        if k == 0 or not len(pool):
            continue
        out.append(rng.choice(pool, size=k, replace=len(pool) < k))
    return np.sort(np.concatenate(out)) if out else np.empty(0, dtype=int)


# ------------------------------------------------------------------------------------------------
# Onset errors of two detectors on the same events (scripts/32_onset_paired.py)
# ------------------------------------------------------------------------------------------------
def error_summary(lag) -> dict:
    """Bias and spread of signed onset errors (detector - reference, hours; NaN = missed, ignored).

    Mean square error = bias² + spread² (bias-variance split): a constant bias can be removed by shifting every
    onset, the spread cannot.

    Args:
        lag: signed errors.
    Returns:
        n, mean (bias), median, sd (ddof 1), mae, rmse; NaNs without errors.
    """
    x = np.asarray(lag, dtype=float)
    x = x[~np.isnan(x)]
    if not len(x):
        return {"n": 0, "mean": np.nan, "median": np.nan, "sd": np.nan, "mae": np.nan, "rmse": np.nan}
    return {"n": len(x), "mean": float(x.mean()), "median": float(np.median(x)),
            "sd": float(x.std(ddof=1)) if len(x) > 1 else np.nan, "mae": float(np.abs(x).mean()),
            "rmse": float(np.sqrt((x ** 2).mean()))}


def paired_onset_comparison(lag_a, lag_b, n_boot: int = 2000, seed: int = 0, level: float = 0.95) -> dict:
    """Onset errors of detectors a and b on the reference events both find: d_i = |e_a,i| - |e_b,i| (> 0: b is
    closer to the reference on event i). Unlike two MAEs, each on the events its detector finds, the comparison
    is on the same events.

    Args:
        lag_a, lag_b: signed errors of a and b on the same reference events, aligned (NaN = missed).
        n_boot: bootstrap resamples of the events; seed: random seed; level: coverage of the interval.
    Returns:
        n_common; mae_a, mae_b on the common events; delta_mean (mean of d) with its bootstrap percentile interval
        delta_lo, delta_hi (events resampled with replacement); b_closer, a_closer, ties; sign_p (exact two-sided
        sign test of d, ties dropped).
    """
    a, b = np.asarray(lag_a, dtype=float), np.asarray(lag_b, dtype=float)
    both = ~np.isnan(a) & ~np.isnan(b)
    d = np.abs(a[both]) - np.abs(b[both])
    out = {"n_common": int(both.sum()), "mae_a": np.nan, "mae_b": np.nan, "delta_mean": np.nan,
           "delta_lo": np.nan, "delta_hi": np.nan, "b_closer": int((d > 0).sum()), "a_closer": int((d < 0).sum()),
           "ties": int((d == 0).sum()), "sign_p": sign_test_p(d)}
    if len(d):
        boot = np.random.default_rng(seed).choice(d, size=(n_boot, len(d)), replace=True).mean(axis=1)
        q = (1 - level) / 2
        out.update({"mae_a": float(np.abs(a[both]).mean()), "mae_b": float(np.abs(b[both]).mean()),
                    "delta_mean": float(d.mean()), "delta_lo": float(np.quantile(boot, q)),
                    "delta_hi": float(np.quantile(boot, 1 - q))})
    return out


def synthetic_onset_errors(scores: pd.DataFrame, events: pd.DataFrame, thr: float, window_h=(-48, 72),
                           min_depth: float = 0.02) -> pd.DataFrame:
    """Onset error of a score-series detector (M1, LR, M2) on the injected FDs of its held-out windows. An FD is
    detected when an hour of its window is scored above `thr` within [onset + window_h[0], onset + window_h[1]]
    (as scripts 11 and 21); the detected onset is the highest-scored hour of that range (the peak, as the
    catalogues of scripts/20).

    Args:
        scores: held-out hours (window_id, time UTC, score); events: injected events (window_id, kind, in_visible,
            onset UTC, depth_gcr); thr: threshold of the catalogue.
        window_h: detection range around the injected onset (hours); min_depth: FDs not deeper than this are left out.
    Returns:
        One row per FD of the scored windows: window_id, onset, depth_gcr, detected, err_h (peak - onset, hours;
        NaN if missed).
    """
    fd = events[(events["kind"] == "fd") & events["in_visible"].astype(bool) & (events["depth_gcr"] > min_depth)]
    fd = fd[fd["window_id"].isin(set(scores["window_id"]))]
    t0, hour = pd.Timestamp("2020-01-01", tz="UTC"), pd.Timedelta("1h")
    by = {w: (((g["time"] - t0) / hour).to_numpy(dtype=float), g["score"].to_numpy())
          for w, g in scores.groupby("window_id")}
    rows = []
    for w, onset, depth in zip(fd["window_id"], fd["onset"], fd["depth_gcr"]):
        th, s = by[w]
        x = th - (onset - t0) / hour
        m = (x >= window_h[0]) & (x <= window_h[1])
        hit = bool(m.any() and s[m].max() > thr)
        rows.append({"window_id": w, "onset": onset, "depth_gcr": depth, "detected": hit,
                     "err_h": float(x[m][np.argmax(s[m])]) if hit else np.nan})
    return pd.DataFrame(rows, columns=["window_id", "onset", "depth_gcr", "detected", "err_h"])


def load_heldout(run_dir) -> tuple[pd.DataFrame, pd.DataFrame] | None:
    """Held-out score series of a model run (scores-fold-*.parquet of scripts/16 or 23, all folds) and the injected
    events of its dataset (two folders up: <dataset>/<features>/<m1> or <dataset>/m2/<m2>).

    Args:
        run_dir: folder of the run (column `source` of the M1 / M2 catalogues).
    Returns:
        (scores: window_id, type, time UTC, score; events with onset UTC), or None if the run has no score file.
    """
    from pathlib import Path
    d = Path(run_dir)
    files = sorted(d.glob("scores-fold-*.parquet"))
    if not files:
        return None
    sc = pd.concat([pd.read_parquet(f, columns=["window_id", "type", "time", "score"]) for f in files],
                   ignore_index=True)
    sc["time"] = pd.to_datetime(sc["time"], utc=True)
    ev = pd.read_parquet(d.parent.parent / "events.parquet")
    ev["onset"] = pd.to_datetime(ev["onset"], utc=True)
    return sc, ev
