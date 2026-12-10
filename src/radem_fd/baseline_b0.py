"""B0: the tutors' method (Adel) on daily sums of one GCR channel (NOTES §7).

Definition reconstructed from the data embedded in Adel's html plots (baseline and deviation reproduced
in all 154 plots of 2025):
- daily value = sum of the counts of the UTC day of the data cut to the plot window; missing minutes
  count as 0, so a day without data inside the window is 0 (-100%); the list starts at the first day
  with data;
- the plot window is [t_pred - 14 d, t_pred + 14 d]; the baseline ("average counts from previous 14 days
  no peak") is the mean of the daily values BELOW their mean, over positions 1..13 of the list of days
  of the window (position 0 is the partial first day). Without gaps these are the days D-13 .. D-1,
  D = day of t_pred; after a gap the 13 positions can reach days after t_pred;
- deviation = daily value / baseline - 1 on the days after D, up to the day of t_pred + 14 d (the last
  one is partial).

Two versions (NOTES §7):
- literal: as above, from the hourly table (hours below the coverage cut of the hourly table count as
  0; this differs from Adel's minute sums only on the days at the edges of a gap);
- gaps: daily rate over the valid minutes (x 1440, counts per day), days with coverage < min_coverage
  are NaN, baseline days chosen by date.
`event_view` gives Adel's panel for one prediction; `b0_deviation` + `detect_b0` give the detector,
which never uses the NASA times: the baseline of every day d is computed from the days d-13 .. d-1.
"""
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .preprocessing import aggregate

MINUTES_PER_DAY = 1440
MODES = ("literal", "gaps")


def _check_mode(mode: str) -> None:
    """Raise ValueError if `mode` is not one of MODES."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")


def daily_values(h: pd.DataFrame, channel: str = "ch8", mode: str = "literal",
                 min_coverage: float = 0.8) -> pd.DataFrame:
    """Daily values of `channel` from the hourly table (data/README.md), on a regular UTC day grid.

    literal: as Adel, days without data between the first and the last day with data are 0 (a gap looks like a
    -100% day); NaN only outside that span. gaps: NaN when coverage < min_coverage.

    Args:
        h: hourly table with {channel}_counts and the n_valid column of the channel's group.
        channel: channel name, e.g. "ch8".
        mode: "literal" or "gaps".
        min_coverage: smallest valid fraction of the day (mode gaps).
    Returns:
        Daily table with value (counts per day: the sum in `literal`, rate x 1440 in `gaps`), counts (sum of the
        counts of the hours with data), n_valid (valid minutes in those hours), coverage (n_valid / 1440).
    """
    _check_mode(mode)
    cnt = h[f"{channel}_counts"]
    if mode == "literal":
        nv = h[f"n_valid_{re.match(r'[a-z]+', channel).group(0)}"]
        counts = cnt.resample("1D").sum(min_count=1)
        n_valid = nv.where(cnt.notna(), 0).resample("1D").sum()
        has = counts.notna()
        inside = has.cummax() & has[::-1].cummax()[::-1]
        value = counts.fillna(0).where(inside)
    else:
        a = aggregate(h, "1D", channels=[channel], min_coverage=min_coverage)
        counts, n_valid = a[f"{channel}_counts"], a[f"{channel}_n_valid"]
        value = a[f"{channel}_rate"] * MINUTES_PER_DAY
    out = pd.DataFrame({"value": value, "counts": counts, "n_valid": n_valid})
    out["coverage"] = out["n_valid"] / MINUTES_PER_DAY
    return out.asfreq("1D")


def peakless_mean(values) -> float:
    """Adel's "average ... no peak": mean of the finite values below their mean (all of them if they are all equal).

    Args:
        values: daily values.
    Returns:
        The mean, NaN without finite values.
    """
    v = np.asarray(values, dtype="float64")
    v = v[np.isfinite(v)]
    if v.size == 0:
        return np.nan
    low = v[v < v.mean()]
    return float(low.mean()) if low.size else float(v.mean())


@dataclass
class EventView:
    """Adel's panel for one prediction. deviation is a fraction (-0.05 = 5% below the baseline)."""
    t_pred: pd.Timestamp
    window: pd.Series      # daily values of the plot window
    baseline_days: pd.Series   # daily values used for the baseline (before the peak removal)
    baseline: float
    deviation: pd.Series   # days after the day of t_pred


def event_view(h: pd.DataFrame, t_pred, channel: str = "ch8", mode: str = "literal",
               window_days: int = 14, baseline_days: int = 13, min_baseline_days: int = 7,
               min_coverage: float = 0.8) -> EventView:
    """Baseline and daily deviation around one predicted time, as in Adel's plots.

    The hourly table is cut to the plot window [t_pred - window_days, t_pred + window_days) before the
    daily sums, as Adel does with the minute data: the first and last days are partial (hour bins:
    exact when t_pred is on the hour, otherwise up to one hour more on each side).
    literal: Adel's positional rule (module docstring). gaps: baseline from the valid days among
    D-baseline_days .. D-1, NaN if fewer than min_baseline_days; deviation on the days after D, NaN on
    days with coverage < min_coverage (including a partial last day).

    Args:
        h: hourly table; t_pred: predicted arrival time (D = its day).
        channel, mode, min_coverage: as in `daily_values`.
        window_days: half-width of the plot window (days).
        baseline_days, min_baseline_days: days before D used for the baseline, and the minimum (mode gaps).
    Returns:
        EventView with the window, the baseline days, the baseline and the daily deviation after D.
    """
    _check_mode(mode)
    t0 = pd.Timestamp(t_pred)
    t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
    day0 = t0.floor("D")
    span = pd.Timedelta(days=window_days)
    hw = h[(h.index >= (t0 - span).floor("h")) & (h.index < t0 + span)]
    daily = daily_values(hw, channel, mode, min_coverage)["value"]
    if mode == "literal":
        window = daily.dropna()
        used = window.iloc[1:1 + baseline_days]
        baseline = peakless_mean(used)
    else:
        window = daily
        used = daily[(daily.index >= day0 - pd.Timedelta(days=baseline_days)) & (daily.index < day0)].dropna()
        baseline = peakless_mean(used) if len(used) >= min_baseline_days else np.nan
    after = window[window.index > day0]
    return EventView(t_pred=t0, window=window, baseline_days=used, baseline=baseline,
                     deviation=(after / baseline - 1).rename("deviation"))


def b0_deviation(daily: pd.Series, baseline_days: int = 13, min_baseline_days: int = 7) -> pd.DataFrame:
    """Detector form of B0: for every day d, baseline = `peakless_mean` of the days d-baseline_days .. d-1 (by
    date, NaN days skipped) and x_rel = value / baseline - 1. Causal: day d never enters its own baseline.

    Args:
        daily: daily values (`daily_values`, column value).
        baseline_days: days before d in the baseline.
        min_baseline_days: fewer valid days -> NaN baseline.
    Returns:
        Daily table with value, baseline, x_rel.
    """
    s = daily.asfreq("1D")
    base = s.shift(1).rolling(baseline_days, min_periods=min_baseline_days).apply(peakless_mean, raw=True)
    return pd.DataFrame({"value": s, "baseline": base, "x_rel": s / base - 1})


def detect_b0(dev: pd.DataFrame, threshold: float = -0.05, min_days: int = 2, window_days: int = 14,
              merge_gap_d: int = 2) -> pd.DataFrame:
    """Candidates of the B0 detector, from `b0_deviation`.

    As in Adel's plots the baseline is frozen before the drop: day d is an onset day when the values
    of d .. d+min_days-1, relative to the baseline of d, are all below `threshold` (a missing day
    breaks the run). Consecutive onset days, and onsets closer than merge_gap_d days, are one candidate.

    Args:
        dev: output of `b0_deviation`.
        threshold: relative deviation below which a day counts (e.g. -0.05).
        min_days: consecutive days needed below the threshold.
        window_days: days after the onset searched for the minimum.
        merge_gap_d: onsets closer than this (days) are merged.
    Returns:
        Catalogue with onset (start of the first onset day), t_min and depth (minimum of
        value / baseline(onset) - 1 over onset .. onset+window_days-1), baseline (frozen at the onset).
    """
    v, base = dev["value"].to_numpy(dtype="float64"), dev["baseline"].to_numpy(dtype="float64")
    days = dev.index
    n = len(v)
    onset_day = np.zeros(n, dtype=bool)
    for i in np.flatnonzero(np.isfinite(base) & (base > 0)):
        if i + min_days <= n:
            onset_day[i] = bool(np.all(v[i:i + min_days] / base[i] - 1 < threshold))
    events = []
    for i in np.flatnonzero(onset_day):
        if events and (i - events[-1]["i_last"] <= 1 or i - events[-1]["i"] < merge_gap_d):
            events[-1]["i_last"] = i
            continue
        seg = v[i:i + window_days] / base[i] - 1
        j = int(np.nanargmin(seg))
        events.append({"i": i, "i_last": i, "onset": days[i], "t_min": days[i + j],
                       "depth": float(seg[j]), "baseline": float(base[i])})
    cols = ["onset", "t_min", "depth", "baseline"]
    return pd.DataFrame([{k: e[k] for k in cols} for e in events], columns=cols)


def run_b0(h: pd.DataFrame, channel: str = "ch8", mode: str = "literal", threshold: float = -0.05,
           min_days: int = 2, window_days: int = 14, merge_gap_d: int = 2, baseline_days: int = 13,
           min_baseline_days: int = 7, min_coverage: float = 0.8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Whole B0 chain on the hourly table (`daily_values`, `b0_deviation`, `detect_b0`). The baseline uses all the
    loaded days (warm-up included); if the table has `in_scope`, only candidates with the onset on a day in
    scope are kept.

    Args:
        h: hourly table.
        Other arguments: as in `daily_values`, `b0_deviation` and `detect_b0`.
    Returns:
        The daily table (value / baseline / x_rel) and the candidate catalogue (column `onset`, read by
        scripts/05_nasa_comparison.py).
    """
    d = daily_values(h, channel, mode, min_coverage)
    dev = b0_deviation(d["value"], baseline_days, min_baseline_days)
    d = d.join(dev[["baseline", "x_rel"]])
    cand = detect_b0(dev, threshold, min_days, window_days, merge_gap_d)
    if "in_scope" in h.columns and not cand.empty:
        scope = h["in_scope"].astype(bool).resample("1D").max().reindex(d.index, fill_value=False)
        cand = cand[scope.reindex(cand["onset"]).to_numpy(dtype=bool)].reset_index(drop=True)
    cand.insert(0, "channel", channel)
    cand["method"] = f"B0-{mode}"
    cand["threshold"] = threshold
    cand["min_days"] = min_days
    return d, cand
