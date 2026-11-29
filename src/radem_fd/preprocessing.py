"""Preprocessing of RADEM raw counts. Rationale for every step: NOTES.md §5."""
import re

import numpy as np
import pandas as pd


def to_minute_grid(df: pd.DataFrame) -> pd.DataFrame:
    """Reindex on a regular 1-min grid: missing minutes become NaN (NOT zero)."""
    grid = pd.date_range(df.index.min().floor("min"), df.index.max().ceil("min"), freq="1min")
    return df.reindex(grid)


def apply_exclusions(df: pd.DataFrame, excluded_periods: list[dict]) -> pd.DataFrame:
    """Set calibration / test / switch-off periods to NaN."""
    df = df.copy()
    for p in excluded_periods:
        df.loc[pd.Timestamp(p["start"], tz="UTC"):pd.Timestamp(p["end"], tz="UTC")] = np.nan
    return df


def add_configuration(df: pd.DataFrame, configurations: list[dict]) -> pd.Series:
    """Instrument configuration id for every timestamp."""
    conf = pd.Series(-1, index=df.index, name="config")
    for c in configurations:
        conf[pd.Timestamp(c["start"], tz="UTC"):pd.Timestamp(c["end"], tz="UTC")] = c["id"]
    return conf


def resample_counts(df_min: pd.DataFrame, rule: str = "1h", min_coverage: float = 0.8) -> pd.DataFrame:
    """SUM counts per bin (Poisson error stays sqrt(N)) and normalise by valid minutes.

    Returns for each channel: counts (sum), rate (counts per minute) and
    rate_err (sqrt(counts)/n_valid); plus n_valid. Bins with coverage < min_coverage -> NaN.
    """
    valid = df_min.notna().all(axis=1)
    n_valid = valid.resample(rule).sum()
    n_total = pd.Series(1, index=df_min.index).resample(rule).sum()
    counts = df_min.resample(rule).sum(min_count=1)
    good = (n_valid / n_total) >= min_coverage
    out = {}
    for c in df_min.columns:
        cnt = counts[c].where(good)
        out[f"{c}_counts"] = cnt
        out[f"{c}_rate"] = cnt / n_valid
        out[f"{c}_rate_err"] = np.sqrt(cnt) / n_valid
    out["n_valid"] = n_valid
    return pd.DataFrame(out)


def channel_groups(columns) -> dict[str, list[str]]:
    """Group count columns by prefix (= detector head / PSA variable): ch1..ch8 -> 'ch', e1.. -> 'e'."""
    groups: dict[str, list[str]] = {}
    for c in columns:
        m = re.fullmatch(r"([a-z]+)\d+", c)
        if m:
            groups.setdefault(m.group(1), []).append(c)
    return groups


def psa_bad_minutes(df: pd.DataFrame, groups: dict[str, list[str]],
                    heads: dict[str, list[str]]) -> pd.DataFrame:
    """Quality mask of the PSA minute table (NOTES §5 step 3): one boolean column per group,
    True = the counts of that group must be discarded in that minute.

    Bad when RADEM_MODE != 15 (normal), when a detector head of the group is OFF, or when the
    integration time is not 60 s. Minutes without housekeeping are kept (science data are only
    taken in normal mode).
    heads: column prefix -> detector heads (io.PSA_HEADS).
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
    """Like `resample_counts`, but valid minutes are counted PER GROUP (detector head): a head
    switched off (NaN in its channels) does not invalidate the other groups.

    df_min must be on a regular minute grid (to_minute_grid). A minute is valid for a group when
    all its channels are present; only valid minutes are summed.
    Returns per channel: {c}_counts, {c}_rate (counts per minute), {c}_rate_err; per group:
    n_valid_{group}. Bins with coverage < min_coverage -> NaN.
    """
    n_total = pd.Series(1, index=df_min.index).resample(rule).sum()
    out = {}
    for g, cols in groups.items():
        valid = df_min[cols].notna().all(axis=1)
        n_valid = valid.resample(rule).sum()
        good = (n_valid / n_total) >= min_coverage
        counts = df_min[cols].where(valid, axis=0).resample(rule).sum(min_count=1)
        for c in cols:
            cnt = counts[c].where(good)
            out[f"{c}_counts"] = cnt
            out[f"{c}_rate"] = cnt / n_valid
            out[f"{c}_rate_err"] = np.sqrt(cnt) / n_valid
        out[f"n_valid_{g}"] = n_valid
    return pd.DataFrame(out)


def channel_mask_minutes(index: pd.DatetimeIndex, channels, masks: list[dict] | None) -> pd.DataFrame:
    """Per-channel mask (True = discard) on a minute index, from a list of
    {channels: [...], start: "...", end: "..." or None} (config `psa.channel_masks`, NOTES §2.3).
    end = None means until the end of the data. Channels not in `channels` are ignored."""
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
    """Set the binned values (`_counts`, `_rate`, `_rate_err`) of single channels to NaN where `bad`
    is True (bool DataFrame on the bins, one column per channel). The other channels of the same
    group and `n_valid_<group>` are not touched: a stuck counter does not invalidate its neighbours."""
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
    """Minute sum of the counts of `channels` (combined GCR channel, NOTES §2.4 and §5 step 11).
    NaN when one of the channels is missing or masked in that minute, so that every valid minute of
    the combined channel contains all of them."""
    s = counts[channels].sum(axis=1, min_count=len(channels))
    if masked is not None:
        cols = [c for c in channels if c in masked.columns]
        if cols:
            s = s.where(~masked[cols].reindex(s.index, fill_value=False).any(axis=1))
    return s.rename(name)


def aggregate(h: pd.DataFrame, rule: str, channels: list[str] | None = None,
              min_coverage: float = 0.8) -> pd.DataFrame:
    """Aggregate the hourly table (scripts/01_preprocess_psa.py) to a coarser resolution ("6h", "12h",
    "1D", ...) exactly: counts and valid minutes are summed, so the quantities keep the definitions of
    the hourly table (data/README.md):

        N = Σ counts      n = Σ valid minutes      rate = N / n      rate_err = √N / n
        E = Σ baseline_h · n_h  (expected counts)   x_rel = N_E / E − 1      z = (N_E − E) / √E

    N_E sums only the hours that also have a baseline. A bin is kept only if its valid minutes are
    ≥ min_coverage × bin length (separately for N and for N_E), so bins at the edges of the table or
    around gaps are NaN. With rule = "1h" the hourly values are returned unchanged.
    Per channel: {c}_counts, {c}_n_valid, {c}_rate, {c}_rate_err and, for channels with a baseline,
    {c}_expected, {c}_xrel, {c}_z. Also: n_hours, sep_frac / sep_gcr_frac / sep_tail_frac (fraction of
    the hours of the bin with sep_flag / sep_gcr / sep_tail), in_scope (all hours of the bin in scope).
    channels: default every channel with a `_counts` column.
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


def causal_baseline(rate: pd.Series, days: int = 14, mask: pd.Series | None = None,
                    segments: pd.Series | None = None, min_periods: int | None = None) -> pd.Series:
    """Rolling MEDIAN of the PREVIOUS `days` days (causal: the FD itself does not pull it down).

    mask: True where the point must be ignored (e.g. SEP-flagged hours).
    segments: e.g. configuration id -> the baseline is never computed across a config change.
    min_periods: minimum number of valid bins in the window. Pass a fixed value (e.g. 50% of the
    window); None keeps the old rule max(3, len // 1000), which depends on the length of the loaded
    series (NOTES §5 step 8) and is kept only for scripts/01_preprocess.py.
    """
    x = rate.copy()
    if mask is not None:
        x[mask.reindex(x.index, fill_value=False)] = np.nan
    seg = segments if segments is not None else pd.Series(0, index=x.index)
    win = f"{days}D"
    return x.groupby(seg).transform(
        lambda s: s.shift(1).rolling(
            win, min_periods=min_periods if min_periods is not None else max(3, len(s) // 1000)
        ).median()
    )


def relative_deviation(rate: pd.Series, baseline: pd.Series) -> pd.Series:
    """x_rel = C/B - 1 (e.g. -0.05 = 5% decrease)."""
    return rate / baseline - 1.0


def poisson_zscore(counts: pd.Series, baseline_rate: pd.Series, n_valid: pd.Series) -> pd.Series:
    """(C - E[C]) / sqrt(E[C]) with E[C] = baseline_rate * n_valid."""
    expected = baseline_rate * n_valid
    return (counts - expected) / np.sqrt(expected)


def anscombe(counts: pd.Series) -> pd.Series:
    """Variance-stabilising transform: Poisson -> approx. N(., 1)."""
    return 2.0 * np.sqrt(counts + 3.0 / 8.0)


def robust_std(x: pd.Series) -> float:
    """1.4826 × median absolute deviation (= std for Gaussian data, insensitive to outliers)."""
    x = pd.Series(x).dropna()
    return float(1.4826 * (x - x.median()).abs().median()) if len(x) else np.nan


def sep_contamination_flag(z: pd.Series, quiet: pd.Series, n_sigma: float = 3.0,
                           pad_h: int = 3, context: pd.Series | None = None,
                           context_pad_h: int = 6, sigma: float | None = None) -> tuple[pd.Series, float]:
    """`sep_gcr` (NOTES §2.5): hours in which a GCR channel is clearly ABOVE its baseline, i.e.
    contaminated by SEP particles. z > n_sigma × (robust std of z on the `quiet` hours), extended by
    ±pad_h bins. Returns the flag and the robust std used. An SEP that overlaps the start of an FD can
    compensate it and stay unflagged: see `sep_tail_flag`.

    context: optional SEP context (e.g. sep_flag | sep_tail). If given, an hour above the threshold
    counts only within ±context_pad_h bins of a context hour. Without an SEP the GCR channel can also
    rise above its causal baseline because the baseline lags slow GCR changes, or because of an
    instrumental step. The margin keeps the start of a real SEP, which reaches the GCR channel (high
    energy, fast particles) a few hours before ch1/ch2 cross their threshold.
    sigma: use this robust std instead of measuring it on `quiet` (e.g. on a short window with injected
    events, where it must be the value of the whole scope)."""
    s = sigma if sigma is not None else robust_std(z[quiet.reindex(z.index, fill_value=False)])
    hit = z > n_sigma * s
    if context is not None:
        near = context.reindex(z.index, fill_value=False).astype(float)
        near = near.rolling(2 * context_pad_h + 1, center=True, min_periods=1).max()
        hit &= near.fillna(0).astype(bool)
    f = hit.astype(float).rolling(2 * pad_h + 1, center=True, min_periods=1).max()
    return f.fillna(0).astype(bool).rename("sep_gcr"), s


def sep_tail_flag(xrel: pd.Series, window_h: int = 6, threshold: float = 0.5) -> pd.Series:
    """`sep_tail` (NOTES §2.5): centred `window_h`-bin mean of the x_rel of a very SEP-sensitive
    channel (HEAVY_IONS bin 2) above `threshold`. Marks SEP tails in which the GCR channels may still
    be a little contaminated: the hours are kept, but an FD onset found there is uncertain."""
    m = xrel.rolling(window_h, center=True, min_periods=max(1, window_h // 2)).mean()
    return (m > threshold).fillna(False).astype(bool).rename("sep_tail")


def centred_reference(rate: pd.Series, days: int = 14, mask: pd.Series | None = None,
                      segments: pd.Series | None = None, min_periods: int | None = None) -> pd.Series:
    """Centred rolling median over `days` days, without the masked hours, never across a change of
    `segments`. It uses the future, so it is NOT a baseline for the detectors: it is the fallback
    reference of the SEP flags where the causal baseline is missing (e.g. after a long data gap)."""
    x = rate.copy()
    if mask is not None:
        x[mask.reindex(x.index, fill_value=False)] = np.nan
    seg = segments if segments is not None else pd.Series(0, index=x.index)
    mp = min_periods if min_periods is not None else 1
    return x.groupby(seg).transform(lambda s: s.rolling(f"{days}D", center=True, min_periods=mp).median())


def extend_while(flag: pd.Series, hot: pd.Series) -> pd.Series:
    """`flag` extended forward in time over the hours that follow it while `hot` stays True (a run of
    flagged hours continues as long as the next hour is hot; NaN = not hot)."""
    f = flag.fillna(False).astype(bool).to_numpy().copy()
    k = hot.reindex(flag.index).astype("boolean").fillna(False).to_numpy(dtype=bool)
    for i in range(1, len(f)):
        if not f[i] and f[i - 1] and k[i]:
            f[i] = True
    return pd.Series(f, index=flag.index, name=flag.name)


def sep_flag(rate: pd.Series, days: int = 14, n_sigma: float = 5.0) -> pd.Series:
    """True where a low-energy channel is > n_sigma (robust) above its rolling median."""
    med = rate.rolling(f"{days}D", min_periods=24).median()
    mad = (rate - med).abs().rolling(f"{days}D", min_periods=24).median() * 1.4826
    return (rate - med) > n_sigma * mad


def derive_hourly(h: pd.DataFrame, cfg: dict, channels: list[str], group_of: dict[str, str],
                  segments: pd.Series | None = None, in_scope: pd.Series | None = None,
                  sigma_gcr: float | None = None, verbose: bool = False) -> tuple[pd.DataFrame, float | None]:
    """Derived columns of the hourly table (NOTES §5 steps 7-11, §2.5), from its counts / rates / n_valid:
    sep_flag (SEP context, ch1/ch2), {c}_baseline / {c}_xrel / {c}_z for every channel in `channels`
    (causal baseline without the sep_flag hours, never across a change of `segments`), sep_tail (hi2)
    and sep_gcr (contamination of the GCR channel). Used by scripts/01_preprocess_psa.py and, on short
    windows with injected events, by the synthetic injector (synthetic.py), so that synthetic data get
    exactly the same baselines and flags as real data.
    sigma_gcr: robust std of the GCR z on quiet hours; None = measure it on in_scope & ~sep_flag.
    Options of config `psa.sep` (absent = previous behaviour):
    - fallback_reference: where the causal baseline is missing (first days after a long gap), the SEP
      flags use a centred median of the same channel (centred_reference, at least fallback_min_h hours
      without SEP) instead; {c}_xrel and {c}_z are unchanged.
    - decay_x (with decay_channel, decay_window_h): sep_gcr is extended forward from each flagged run
      while the `decay_window_h` centred mean of decay_channel stays above decay_x times its reference
      (causal baseline without SEP hours, or the fallback): the decay of an SEP keeps contaminating the
      GCR channel below the hourly threshold of sep_gcr.
    Returns (derived columns, sigma used for sep_gcr or None)."""
    pc, psa = cfg["preprocessing"], cfg["psa"]
    sc = psa["sep"]
    rule = pc["resample"]
    extra = {}
    sep = pd.Series(False, index=h.index)
    for c in psa["sep_channels"]:
        sep |= sep_flag(h[f"{c}_rate"], pc["baseline_days"], pc["sep_sigma"]).fillna(False).astype(bool)
    extra["sep_flag"] = sep
    bins_per_day = pd.Timedelta("1D") / pd.Timedelta(rule)
    min_periods = int(pc["baseline_min_frac"] * pc["baseline_days"] * bins_per_day)
    for c in channels:
        if f"{c}_rate" not in h:
            if verbose:
                print(f"  warning: candidate channel {c} not in the data, skipped")
            continue
        b = causal_baseline(h[f"{c}_rate"], pc["baseline_days"], mask=sep, segments=segments,
                            min_periods=min_periods)
        b = b.where(b > 0)  # channels with a zero median carry no usable baseline
        extra[f"{c}_baseline"] = b
        extra[f"{c}_xrel"] = relative_deviation(h[f"{c}_rate"], b)
        extra[f"{c}_z"] = poisson_zscore(h[f"{c}_counts"], b, h[f"n_valid_{group_of[c]}"])
    fallback = bool(sc.get("fallback_reference", False))

    def flag_reference(c: str) -> pd.Series:
        """Reference of channel c for the SEP flags: its causal baseline, completed by the fallback."""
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
    gc = sc["gcr_channel"]
    gz = f"{gc}_z"
    sigma = None
    if gz in extra:
        # sep_gcr only near an SEP seen by ch1/ch2 or hi2 (NOTES §2.5): outside, a GCR channel above
        # its baseline is baseline lag or an instrumental step, not SEP contamination
        ctx_pad = sc.get("gcr_context_pad_h")
        ctx = None if ctx_pad is None else sep | extra.get("sep_tail", False)
        z = poisson_zscore(h[f"{gc}_counts"], flag_reference(gc), h[f"n_valid_{group_of[gc]}"]) \
            if fallback else extra[gz]
        if sigma_gcr is None:  # robust std of the normal z, also when the fallback is used
            sigma_gcr = robust_std(extra[gz][quiet.reindex(extra[gz].index, fill_value=False)])
        extra["sep_gcr"], sigma = sep_contamination_flag(
            z, quiet, sc["gcr_sigma"], sc["gcr_pad_h"], context=ctx,
            context_pad_h=ctx_pad if ctx_pad is not None else 0, sigma=sigma_gcr)
        if sc.get("decay_x") is not None:
            dc = sc.get("decay_channel", "ch1")
            ratio = h[f"{dc}_rate"] / flag_reference(dc)
            wd = int(sc.get("decay_window_h", 6))
            hot = ratio.rolling(wd, center=True, min_periods=max(1, wd // 2)).mean() > sc["decay_x"]
            extra["sep_gcr"] = extend_while(extra["sep_gcr"], hot)
    return pd.DataFrame(extra, index=h.index), sigma
