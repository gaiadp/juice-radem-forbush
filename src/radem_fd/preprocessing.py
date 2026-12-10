"""Preprocessing of RADEM raw counts. Rationale for every step: NOTES.md §5."""
import re

import numpy as np
import pandas as pd


def to_minute_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex on a regular 1-min grid: missing minutes become NaN (NOT zero, which would look like a drop).

    Args:
        df: minute table with a DatetimeIndex.
    Returns:
        The table on the grid from its first to its last minute.
    """
    grid = pd.date_range(df.index.min().floor("min"), df.index.max().ceil("min"), freq="1min")
    return df.reindex(grid)


def apply_exclusions(df: pd.DataFrame, excluded_periods: list[dict]) -> pd.DataFrame:
    """Set calibration / test / switch-off periods to NaN.

    Args:
        df: table with a UTC DatetimeIndex.
        excluded_periods: config `excluded_periods` ({start, end, reason}).
    Returns:
        The same table, NaN in the excluded periods.
    """
    df = df.copy()
    for p in excluded_periods:
        df.loc[pd.Timestamp(p["start"], tz="UTC"):pd.Timestamp(p["end"], tz="UTC")] = np.nan
    return df


def _add_rate_columns(out: dict, c: str, cnt: pd.Series, n_valid: pd.Series) -> None:
    """Add {c}_counts, {c}_rate (counts per valid minute) and {c}_rate_err (Poisson: sqrt(N) / n_valid) to `out`."""
    out[f"{c}_counts"] = cnt
    out[f"{c}_rate"] = cnt / n_valid
    out[f"{c}_rate_err"] = np.sqrt(cnt) / n_valid


def channel_groups(columns) -> dict[str, list[str]]:
    """Group count columns by prefix (= detector head / PSA variable): ch1..ch8 -> 'ch', e1.. -> 'e'.

    Args:
        columns: column names (non-count columns are ignored).
    Returns:
        {prefix: channels}.
    """
    groups: dict[str, list[str]] = {}
    for c in columns:
        m = re.fullmatch(r"([a-z]+)\d+", c)
        if m:
            groups.setdefault(m.group(1), []).append(c)
    return groups


def psa_bad_minutes(df: pd.DataFrame, groups: dict[str, list[str]],
                    heads: dict[str, list[str]]) -> pd.DataFrame:
    """Quality mask of the PSA minute table (NOTES §5 step 3).

    Bad when RADEM_MODE != 15 (normal), when a detector head of the group is OFF, or when the integration time is
    not 60 s. Minutes without housekeeping are kept (science data are only taken in normal mode).

    Args:
        df: PSA minute table with the housekeeping columns.
        groups: `channel_groups`.
        heads: column prefix -> detector heads (io.PSA_HEADS).
    Returns:
        One boolean column per group, True = the counts of that group must be discarded in that minute.
    """
    common = pd.Series(False, index=df.index)
    if "radem_mode" in df:
        common |= df["radem_mode"].notna() & (df["radem_mode"] != 15)
    if "integration_s" in df:
        common |= df["integration_s"].notna() & (df["integration_s"] != 60)
    out = {}
    for g in groups:
        bad = common.copy()
        for h in heads.get(g, []):
            col = f"{h}_on"
            if col in df:
                bad |= df[col] == 0
        out[g] = bad
    return pd.DataFrame(out, index=df.index)


def resample_counts_by_group(df_min: pd.DataFrame, groups: dict[str, list[str]], rule: str = "1h",
                             min_coverage: float = 0.8) -> pd.DataFrame:
    """SUM the counts per bin (Poisson error stays sqrt(N)) and normalise by the valid minutes, counted PER GROUP
    (detector head): a head switched off (NaN in its channels) does not invalidate the other groups.

    A minute is valid for a group when all its channels are present; only valid minutes are summed.

    Args:
        df_min: minute counts on a regular minute grid (`to_minute_grid`).
        groups: `channel_groups`.
        rule: bin length (pandas rule); min_coverage: smallest valid fraction of a bin, below it the bin is NaN.
    Returns:
        Per channel: {c}_counts, {c}_rate (counts per minute), {c}_rate_err; per group: n_valid_{group}. Bins with
        coverage < min_coverage are NaN.
    """
    n_total = pd.Series(1, index=df_min.index).resample(rule).sum()
    out = {}
    for g, cols in groups.items():
        valid = df_min[cols].notna().all(axis=1)
        n_valid = valid.resample(rule).sum()
        good = (n_valid / n_total) >= min_coverage
        counts = df_min[cols].where(valid, axis=0).resample(rule).sum(min_count=1)
        for c in cols:
            _add_rate_columns(out, c, counts[c].where(good), n_valid)
        out[f"n_valid_{g}"] = n_valid
    return pd.DataFrame(out)


def channel_mask_minutes(index: pd.DatetimeIndex, channels, masks: list[dict] | None) -> pd.DataFrame:
    """Per-channel mask on a minute index, from the masks of config `psa.channel_masks` (NOTES §2.3).

    Args:
        index: minute index.
        channels: channels of the table (masks of other channels are ignored).
        masks: list of {channels: [...], start: "...", end: "..." or None (= until the end of the data)}.
    Returns:
        Boolean table (index x channels), True = discard.
    """
    out = pd.DataFrame(False, index=index, columns=list(channels))
    for mk in masks or []:
        sel = index >= pd.Timestamp(mk["start"], tz="UTC")
        if mk.get("end"):
            sel &= index <= pd.Timestamp(mk["end"], tz="UTC")
        for c in mk["channels"]:
            if c in out.columns:
                out.loc[sel, c] = True
    return out


def mask_channels(h: pd.DataFrame, bad: pd.DataFrame) -> pd.DataFrame:
    """Set the binned values (`_counts`, `_rate`, `_rate_err`) of single channels to NaN where `bad` is True. The
    other channels of the same group and `n_valid_<group>` are not touched: a stuck counter does not invalidate
    its neighbours.

    Args:
        h: binned table.
        bad: boolean table on the bins, one column per channel.
    Returns:
        The table with the masked values (modified in place and returned).
    """
    h = h.copy()
    for c in bad.columns:
        m = bad[c].reindex(h.index, fill_value=False).to_numpy(dtype=bool)
        if not m.any():
            continue
        for suffix in ("_counts", "_rate", "_rate_err"):
            if f"{c}{suffix}" in h.columns:
                h.loc[m, f"{c}{suffix}"] = np.nan
    return h


def combined_channel(counts: pd.DataFrame, channels: list[str], masked: pd.DataFrame | None = None,
                     name: str = "gcr") -> pd.Series:
    """Minute sum of the counts of `channels` (combined GCR channel, NOTES §2.4 and §5 step 11). NaN when one of the
    channels is missing or masked in that minute, so that every valid minute of the combined channel contains all
    of them.

    Args:
        counts: minute counts.
        channels: channels to sum.
        masked: boolean table (minutes x channels), True = masked; None = no mask.
        name: name of the series.
    Returns:
        The summed minute counts.
    """
    s = counts[channels].sum(axis=1, min_count=len(channels))
    if masked is not None:
        cols = [c for c in channels if c in masked.columns]
        if cols:
            s = s.where(~masked[cols].reindex(s.index, fill_value=False).any(axis=1))
    return s.rename(name)


def aggregate(h: pd.DataFrame, rule: str, channels: list[str] | None = None,
              min_coverage: float = 0.8) -> pd.DataFrame:
    """Aggregate the hourly table (scripts/01_preprocess_psa.py) to a coarser resolution exactly: counts and valid
    minutes are summed, so the quantities keep the definitions of the hourly table (data/README.md):

        N = Σ counts      n = Σ valid minutes      rate = N / n      rate_err = √N / n
        E = Σ baseline_h · n_h  (expected counts)   x_rel = N_E / E − 1      z = (N_E − E) / √E

    N_E sums only the hours that also have a baseline. A bin is kept only if its valid minutes are
    ≥ min_coverage × bin length (separately for N and for N_E), so bins at the edges of the table or
    around gaps are NaN. With rule = "1h" the hourly values are returned unchanged.

    Args:
        h: hourly table.
        rule: new resolution ("6h", "12h", "1D", ...).
        channels: channels to aggregate; default every channel with a `_counts` column.
        min_coverage: smallest valid fraction of a bin.
    Returns:
        Per channel: {c}_counts, {c}_n_valid, {c}_rate, {c}_rate_err and, for channels with a baseline,
        {c}_expected, {c}_xrel, {c}_z. Also: n_hours, sep_frac / sep_gcr_frac / sep_tail_frac (fraction of
        the hours of the bin with sep_flag / sep_gcr / sep_tail), in_scope (all hours of the bin in scope).
    """
    bin_min = pd.Timedelta(rule) / pd.Timedelta("1min")
    if channels is None:
        channels = [c[: -len("_counts")] for c in h.columns if c.endswith("_counts")]
    out = {}
    for c in channels:
        nv = h[f"n_valid_{re.match(r'[a-z]+', c).group(0)}"]
        cnt = h[f"{c}_counts"]
        has = cnt.notna()
        n = nv.where(has, 0).resample(rule).sum()
        good = n >= min_coverage * bin_min
        N = cnt.where(has).resample(rule).sum(min_count=1).where(good)
        out[f"{c}_counts"] = N
        out[f"{c}_n_valid"] = n
        out[f"{c}_rate"] = N / n.where(good)
        out[f"{c}_rate_err"] = np.sqrt(N) / n.where(good)
        if f"{c}_baseline" in h.columns:
            b = h[f"{c}_baseline"]
            hb = has & b.notna()
            ok = nv.where(hb, 0).resample(rule).sum() >= min_coverage * bin_min
            NE = cnt.where(hb).resample(rule).sum(min_count=1)
            E = (b * nv).where(hb).resample(rule).sum(min_count=1)
            out[f"{c}_expected"] = E.where(ok)
            out[f"{c}_xrel"] = (NE / E - 1).where(ok)
            out[f"{c}_z"] = ((NE - E) / np.sqrt(E)).where(ok)
    out["n_hours"] = pd.Series(1, index=h.index).resample(rule).sum()
    if "sep_flag" in h.columns:
        out["sep_frac"] = h["sep_flag"].astype(float).resample(rule).mean()
    for flag in ("sep_gcr", "sep_tail"):
        if flag in h.columns:
            out[f"{flag}_frac"] = h[flag].astype(float).resample(rule).mean()
    if "in_scope" in h.columns:
        out["in_scope"] = h["in_scope"].astype(int).resample(rule).min().astype(bool)
    return pd.DataFrame(out)


def _masked_by_segment(rate: pd.Series, mask: pd.Series | None, segments: pd.Series | None):
    """Copy of `rate` with the masked hours set to NaN, and the segment labels (one segment if None)."""
    x = rate.copy()
    if mask is not None:
        x[mask.reindex(x.index, fill_value=False)] = np.nan
    seg = segments if segments is not None else pd.Series(0, index=x.index)
    return x, seg


def causal_baseline(rate: pd.Series, days: int = 14, mask: pd.Series | None = None,
                    segments: pd.Series | None = None, min_periods: int | None = None) -> pd.Series:
    """Rolling MEDIAN of the PREVIOUS `days` days (causal: the FD itself does not pull it down).

    Args:
        rate: rate series (hourly or daily).
        days: window length (days).
        mask: True where the point must be ignored (e.g. SEP-flagged hours).
        segments: e.g. configuration id -> the baseline is never computed across a config change.
        min_periods: minimum number of valid bins in the window. Pass a fixed value (e.g. 50% of the window);
            None keeps the old rule max(3, len // 1000), which depends on the length of the loaded series
            (NOTES §5 step 8); the pipeline always passes a fixed value.
    Returns:
        The baseline on the index of rate (NaN where the window has too few valid bins).
    """
    x, seg = _masked_by_segment(rate, mask, segments)
    win = f"{days}D"
    return x.groupby(seg).transform(
        lambda s: s.shift(1).rolling(
            win, min_periods=min_periods if min_periods is not None else max(3, len(s) // 1000)
        ).median()
    )


def relative_deviation(rate: pd.Series, baseline: pd.Series) -> pd.Series:
    """Relative deviation from the baseline.

    Args:
        rate: rate C; baseline: baseline B on the same index.
    Returns:
        x_rel = C / B - 1 (e.g. -0.05 = 5% decrease).
    """
    return rate / baseline - 1.0


def poisson_zscore(counts: pd.Series, baseline_rate: pd.Series, n_valid: pd.Series) -> pd.Series:
    """Poisson z-score of the counts against the baseline.

    Args:
        counts: counts C; baseline_rate: baseline (counts per minute); n_valid: valid minutes.
    Returns:
        (C - E[C]) / sqrt(E[C]) with E[C] = baseline_rate * n_valid.
    """
    expected = baseline_rate * n_valid
    return (counts - expected) / np.sqrt(expected)


def robust_std(x: pd.Series) -> float:
    """Robust standard deviation: 1.4826 × median absolute deviation (= std for Gaussian data, insensitive to
    outliers).

    Args:
        x: values (NaN dropped).
    Returns:
        The robust std, NaN without values.
    """
    x = pd.Series(x).dropna()
    return float(1.4826 * (x - x.median()).abs().median()) if len(x) else np.nan


def sep_contamination_flag(z: pd.Series, quiet: pd.Series, n_sigma: float = 3.0,
                           pad_h: int = 3, context: pd.Series | None = None,
                           context_pad_h: int = 6, sigma: float | None = None) -> tuple[pd.Series, float]:
    """`sep_gcr` (NOTES §2.5): hours in which a GCR channel is clearly ABOVE its baseline, i.e. contaminated by SEP
    particles. z > n_sigma × (robust std of z on the `quiet` hours), extended by ±pad_h bins. An SEP that
    overlaps the start of an FD can compensate it and stay unflagged: see `sep_tail_flag`.

    Args:
        z: Poisson z-score of the GCR channel.
        quiet: hours used to measure the robust std of z.
        n_sigma: threshold in robust std.
        pad_h: bins added on each side of a flagged bin.
        context: optional SEP context (e.g. sep_flag | sep_tail). If given, an hour above the threshold counts
            only within ±context_pad_h bins of a context hour. Without an SEP the GCR channel can also rise above
            its causal baseline because the baseline lags slow GCR changes, or because of an instrumental step.
            The margin keeps the start of a real SEP, which reaches the GCR channel (high energy, fast particles)
            a few hours before ch1/ch2 cross their threshold.
        context_pad_h: see context.
        sigma: use this robust std instead of measuring it on `quiet` (e.g. on a short window with injected
            events, where it must be the value of the whole scope).
    Returns:
        The flag (boolean series "sep_gcr") and the robust std used.
    """
    s = sigma if sigma is not None else robust_std(z[quiet.reindex(z.index, fill_value=False)])
    hit = z > n_sigma * s
    if context is not None:
        near = context.reindex(z.index, fill_value=False).astype(float)
        near = near.rolling(2 * context_pad_h + 1, center=True, min_periods=1).max()
        hit &= near.fillna(0).astype(bool)
    f = hit.astype(float).rolling(2 * pad_h + 1, center=True, min_periods=1).max()
    return f.fillna(0).astype(bool).rename("sep_gcr"), s


def sep_tail_flag(xrel: pd.Series, window_h: int = 6, threshold: float = 0.5) -> pd.Series:
    """`sep_tail` (NOTES §2.5): centred `window_h`-bin mean of the x_rel of a very SEP-sensitive channel (HEAVY_IONS
    bin 2) above `threshold`. Marks SEP tails in which the GCR channels may still be a little contaminated: the
    hours are kept, but an FD onset found there is uncertain.

    Args:
        xrel: x_rel of the SEP-sensitive channel.
        window_h: width of the centred mean (bins).
        threshold: threshold on the mean x_rel.
    Returns:
        Boolean series "sep_tail".
    """
    m = xrel.rolling(window_h, center=True, min_periods=max(1, window_h // 2)).mean()
    return (m > threshold).fillna(False).astype(bool).rename("sep_tail")


def centred_reference(rate: pd.Series, days: int = 14, mask: pd.Series | None = None,
                      segments: pd.Series | None = None, min_periods: int | None = None) -> pd.Series:
    """Centred rolling median over `days` days, without the masked hours, never across a change of `segments`. It
    uses the future, so it is NOT a baseline for the detectors: it is the fallback reference of the SEP flags
    where the causal baseline is missing (e.g. after a long data gap).

    Args:
        rate, days, mask, segments: as in `causal_baseline`.
        min_periods: minimum number of valid bins in the window (None = 1).
    Returns:
        The reference on the index of rate.
    """
    x, seg = _masked_by_segment(rate, mask, segments)
    mp = min_periods if min_periods is not None else 1
    return x.groupby(seg).transform(lambda s: s.rolling(f"{days}D", center=True, min_periods=mp).median())


def extend_while(flag: pd.Series, hot: pd.Series) -> pd.Series:
    """Extend a flag forward in time while another condition holds: a run of flagged hours continues as long as the
    next hour is hot.

    Args:
        flag: boolean series (NaN = False).
        hot: boolean series (NaN = not hot).
    Returns:
        The extended flag, with the index and name of `flag`.
    """
    f = flag.fillna(False).astype(bool).to_numpy().copy()
    k = hot.reindex(flag.index).astype("boolean").fillna(False).to_numpy(dtype=bool)
    for i in range(1, len(f)):
        if not f[i] and f[i - 1] and k[i]:
            f[i] = True
    return pd.Series(f, index=flag.index, name=flag.name)


def sep_flag(rate: pd.Series, days: int = 14, n_sigma: float = 5.0) -> pd.Series:
    """SEP context flag: True where a low-energy channel is > n_sigma (robust) above its rolling median.

    Args:
        rate: hourly rate of a low-energy channel (ch1, ch2).
        days: window of the rolling median and MAD (days).
        n_sigma: threshold in robust std.
    Returns:
        Boolean series (NaN comparisons give False).
    """
    med = rate.rolling(f"{days}D", min_periods=24).median()
    mad = (rate - med).abs().rolling(f"{days}D", min_periods=24).median() * 1.4826
    return (rate - med) > n_sigma * mad


def _channel_baselines(h: pd.DataFrame, channels: list[str], group_of: dict[str, str], sep: pd.Series, days: int,
                       segments: pd.Series | None, min_periods: int, verbose: bool) -> dict:
    """Causal baseline, x_rel and Poisson z of every channel present in h (`derive_hourly`).

    Args:
        h: hourly table; channels, group_of, segments, verbose: as in `derive_hourly`.
        sep: sep_flag (hours left out of the baselines); days, min_periods: baseline window and valid bins needed.
    Returns:
        {c}_baseline (NaN where <= 0), {c}_xrel and {c}_z for every channel.
    """
    out = {}
    for c in channels:
        if f"{c}_rate" not in h:
            if verbose:
                print(f"  warning: candidate channel {c} not in the data, skipped")
            continue
        b = causal_baseline(h[f"{c}_rate"], days, mask=sep, segments=segments, min_periods=min_periods)
        b = b.where(b > 0)  # channels with a zero median carry no usable baseline
        out[f"{c}_baseline"] = b
        out[f"{c}_xrel"] = relative_deviation(h[f"{c}_rate"], b)
        out[f"{c}_z"] = poisson_zscore(h[f"{c}_counts"], b, h[f"n_valid_{group_of[c]}"])
    return out


def _sep_gcr_flag(h: pd.DataFrame, extra: dict, sep: pd.Series, quiet: pd.Series, sc: dict, group_of: dict[str, str],
                  sigma_gcr: float | None, flag_reference, fallback: bool) -> tuple[pd.Series, float]:
    """sep_gcr of `derive_hourly`: SEP contamination of the GCR channel, extended along the SEP decay if configured.

    Args:
        h: hourly table; extra: derived columns so far (baselines, z, sep_tail); sep: sep_flag; quiet: in scope and
            not sep_flag; sc: config `psa.sep`; group_of, sigma_gcr: as in `derive_hourly`.
        flag_reference: reference of a channel for the SEP flags (`derive_hourly`).
        fallback: z of the GCR channel recomputed against flag_reference (config psa.sep.fallback_reference).
    Returns:
        sep_gcr and the sigma of the GCR z used for it.
    """
    gc = sc["gcr_channel"]
    gz = f"{gc}_z"
    # sep_gcr only near an SEP seen by ch1/ch2 or hi2 (NOTES §2.5): outside, a GCR channel above
    # its baseline is baseline lag or an instrumental step, not SEP contamination
    ctx_pad = sc.get("gcr_context_pad_h")
    ctx = None if ctx_pad is None else sep | extra.get("sep_tail", False)
    z = poisson_zscore(h[f"{gc}_counts"], flag_reference(gc), h[f"n_valid_{group_of[gc]}"]) \
        if fallback else extra[gz]
    if sigma_gcr is None:  # robust std of the normal z, also when the fallback is used
        sigma_gcr = robust_std(extra[gz][quiet.reindex(extra[gz].index, fill_value=False)])
    flag, sigma = sep_contamination_flag(
        z, quiet, sc["gcr_sigma"], sc["gcr_pad_h"], context=ctx,
        context_pad_h=ctx_pad if ctx_pad is not None else 0, sigma=sigma_gcr)
    if sc.get("decay_x") is not None:
        dc = sc.get("decay_channel", "ch1")
        ratio = h[f"{dc}_rate"] / flag_reference(dc)
        wd = int(sc.get("decay_window_h", 6))
        hot = ratio.rolling(wd, center=True, min_periods=max(1, wd // 2)).mean() > sc["decay_x"]
        flag = extend_while(flag, hot)
    return flag, sigma


def derive_hourly(h: pd.DataFrame, cfg: dict, channels: list[str], group_of: dict[str, str],
                  segments: pd.Series | None = None, in_scope: pd.Series | None = None,
                  sigma_gcr: float | None = None, verbose: bool = False) -> tuple[pd.DataFrame, float | None]:
    """Derived columns of the hourly table (NOTES §5 steps 7-11, §2.5), from its counts / rates / n_valid.

    Used by scripts/01_preprocess_psa.py and, on short windows with injected events, by the synthetic injector
    (synthetic.py), so that synthetic data get exactly the same baselines and flags as real data.
    Options of config `psa.sep` (absent = previous behaviour):
    - fallback_reference: where the causal baseline is missing (first days after a long gap), the SEP flags use
      a centred median of the same channel (centred_reference, at least fallback_min_h hours without SEP)
      instead; {c}_xrel and {c}_z are unchanged.
    - decay_x (with decay_channel, decay_window_h): sep_gcr is extended forward from each flagged run while the
      `decay_window_h` centred mean of decay_channel stays above decay_x times its reference (causal baseline
      without SEP hours, or the fallback): the decay of an SEP keeps contaminating the GCR channel below the
      hourly threshold of sep_gcr.

    Args:
        h: hourly table with counts, rates and n_valid.
        cfg: configuration (blocks `preprocessing`, `psa`).
        channels: channels that get a baseline, x_rel and z.
        group_of: channel -> group of its n_valid column (e.g. {"ch8": "ch", "gcr": "gcr"}).
        segments: e.g. configuration id; the baselines never cross a change.
        in_scope: hours in the analysis period (used to measure sigma_gcr).
        sigma_gcr: robust std of the GCR z on quiet hours; None = measure it on in_scope & ~sep_flag.
        verbose: print a warning for every channel of `channels` missing from h.
    Returns:
        The derived columns (sep_flag, {c}_baseline / {c}_xrel / {c}_z, sep_tail, sep_gcr) and the sigma used for
        sep_gcr (None if the GCR channel of config psa.sep.gcr_channel has no z).
    """
    pc, psa = cfg["preprocessing"], cfg["psa"]
    sc = psa["sep"]
    sep = pd.Series(False, index=h.index)
    for c in psa["sep_channels"]:
        sep |= sep_flag(h[f"{c}_rate"], pc["baseline_days"], pc["sep_sigma"]).fillna(False).astype(bool)
    extra = {"sep_flag": sep}
    bins_per_day = pd.Timedelta("1D") / pd.Timedelta(pc["resample"])
    min_periods = int(pc["baseline_min_frac"] * pc["baseline_days"] * bins_per_day)
    extra.update(_channel_baselines(h, channels, group_of, sep, pc["baseline_days"], segments, min_periods, verbose))
    fallback = bool(sc.get("fallback_reference", False))

    def flag_reference(c: str) -> pd.Series:
        """Reference of a channel for the SEP flags: its causal baseline, completed by the fallback.

        Args:
            c: channel (its {c}_rate column).
        Returns:
            The reference rate on the index of h (NaN where neither is available).
        """
        b = extra.get(f"{c}_baseline")
        if b is None:
            b = causal_baseline(h[f"{c}_rate"], pc["baseline_days"], mask=sep, segments=segments,
                                min_periods=min_periods)
            b = b.where(b > 0)
        if fallback:
            alt = centred_reference(h[f"{c}_rate"], pc["baseline_days"], mask=sep, segments=segments,
                                    min_periods=int(sc.get("fallback_min_h", 72) * bins_per_day / 24))
            b = b.fillna(alt.where(alt > 0))
        return b

    tc = sc["tail_channel"]
    if f"{tc}_xrel" in extra:
        tx = relative_deviation(h[f"{tc}_rate"], flag_reference(tc)) if fallback else extra[f"{tc}_xrel"]
        extra["sep_tail"] = sep_tail_flag(tx, sc["tail_window_h"], sc["tail_xrel"])
    scope = in_scope if in_scope is not None else pd.Series(True, index=h.index)
    quiet = scope & ~sep
    sigma = None
    if f"{sc['gcr_channel']}_z" in extra:
        extra["sep_gcr"], sigma = _sep_gcr_flag(h, extra, sep, quiet, sc, group_of, sigma_gcr, flag_reference,
                                                fallback)
    return pd.DataFrame(extra, index=h.index), sigma
