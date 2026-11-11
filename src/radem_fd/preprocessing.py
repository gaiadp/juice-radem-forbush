"""Preprocessing of RADEM raw counts. Rationale for every step: NOTES.md §5."""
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


def causal_baseline(rate: pd.Series, days: int = 14, mask: pd.Series | None = None,
                    segments: pd.Series | None = None) -> pd.Series:
    """Rolling MEDIAN of the PREVIOUS `days` days (causal: the FD itself does not pull it down).

    mask: True where the point must be ignored (e.g. SEP-flagged hours).
    segments: e.g. configuration id -> the baseline is never computed across a config change.
    """
    x = rate.copy()
    if mask is not None:
        x[mask.reindex(x.index, fill_value=False)] = np.nan
    seg = segments if segments is not None else pd.Series(0, index=x.index)
    win = f"{days}D"
    return x.groupby(seg).transform(
        lambda s: s.shift(1).rolling(win, min_periods=max(3, len(s) // 1000)).median()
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


def sep_flag(rate: pd.Series, days: int = 14, n_sigma: float = 5.0) -> pd.Series:
    """True where a low-energy channel is > n_sigma (robust) above its rolling median."""
    med = rate.rolling(f"{days}D", min_periods=24).median()
    mad = (rate - med).abs().rolling(f"{days}D", min_periods=24).median() * 1.4826
    return (rate - med) > n_sigma * mad
