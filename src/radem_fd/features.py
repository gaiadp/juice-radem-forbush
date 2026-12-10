"""Window features of M1 (NOTES §7.2).

For an anchor hour t the features summarise the hourly series in [t - pre_h, t + post_h) (72 h + 144 h).
Levels are relative to the pre-anchor level (median of the masked hourly rate in [t - pre_h, t)); masked
hours (gap or sep_gcr) are left out of every GCR mean and never count as 0; a feature that cannot be
computed is NaN (HistGradientBoosting handles it natively). Nothing here reads labels or injected events.

GCR channels: gcr (ch8 + e3-e7), ch8 and the electron part (gcr - ch8), in counts per valid minute.
SEP channels: ch1 and hi2 relative to their quiet level over the whole scope (`quiet_refs`).

Entry points
- `series_features(h, refs, cfg)`: features at the hours of one continuous hourly series (real table, null data).
- `dataset_features(hours, windows, events, refs, cfg, all_hours)`: anchors of saved synthetic windows
  (training sample: all positives, one negative every `neg_stride_h`; or every hour, to score held-out
  windows); the windows are laid end to end with empty hours between them, so a window never sees the data
  of another one.
- `families(columns)`: feature families for the ablations (NOTES §7.2).
- `b2_hourly(df)`: B2 phase 1 at every hour of a regular hourly frame (score T and depths), added by the two entry
  points above when config `features.b2_columns` / `b2_score_col` ask for columns the frame does not have.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

H = pd.Timedelta("1h")

# channel -> (counts column, valid-minutes column)
GCR_CHANNELS = {"gcr": ("gcr_counts", "n_valid_gcr"), "ch8": ("ch8_counts", "n_valid_ch"),
                "elec": ("elec_counts", "n_valid_gcr")}
FLAGS = ("sep_flag", "sep_gcr", "sep_tail")
INPUT_COLS = ["gcr_counts", "n_valid_gcr", "ch8_counts", "n_valid_ch", "elec_counts", "ch1_rate", "hi2_rate",
              "gcr_xrel", *FLAGS]
B2_HOURLY = ("b2_score", "b2_depth", "b2_amp_ch8", "b2_amp_elec")   # columns of `b2_hourly`


# ----------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------
def quiet_refs(h: pd.DataFrame) -> dict:
    """Quiet levels of the SEP channels, the same two scalars for real and synthetic data (a per-window level would
    hide an SEP that covers most of the window).

    Args:
        h: real hourly table (in_scope, sep_flag, ch1_rate, hi2_rate).
    Returns:
        {"ch1_ref", "hi2_ref"}: median rate on the in-scope hours without sep_flag.
    """
    q = h["in_scope"].astype(bool) & ~h["sep_flag"].astype(bool)
    return {"ch1_ref": float(h.loc[q, "ch1_rate"].median()), "hi2_ref": float(h.loc[q, "hi2_rate"].median())}


def num_col(df: pd.DataFrame, c: str, missing_ok: bool = False) -> np.ndarray:
    """Column `c` as float64 (missing values = NaN). A missing column raises KeyError, or is all NaN with
    missing_ok (M2 crops: a missing column counts as missing data)."""
    if missing_ok and c not in df:
        return np.full(len(df), np.nan)
    return df[c].to_numpy(dtype="float64", na_value=np.nan)


def flag_col(df: pd.DataFrame, c: str, missing_ok: bool = False) -> np.ndarray:
    """Column `c` as a boolean flag (> 0; NaN = False); a missing column as in `num_col`."""
    return np.nan_to_num(num_col(df, c, missing_ok), nan=0.0) > 0


def _cs(x: np.ndarray) -> np.ndarray:
    """Cumulative sum with a leading 0 (NaN counted as 0): sum over [a, b) = cs[b] - cs[a]."""
    return np.concatenate([[0.0], np.cumsum(np.nan_to_num(np.asarray(x, dtype="float64"), nan=0.0))])


def _wsum(cs: np.ndarray, i: np.ndarray, a: int, b: int) -> np.ndarray:
    """Sum over the hours [i + a, i + b) of every anchor (cut at the series edges)."""
    n = len(cs) - 1
    return cs[np.clip(i + b, 0, n)] - cs[np.clip(i + a, 0, n)]


def _take(x: np.ndarray, j: np.ndarray, fill=np.nan) -> np.ndarray:
    """x[j] with `fill` outside the series."""
    inb = (j >= 0) & (j < len(x))
    return np.where(inb, x[np.clip(j, 0, len(x) - 1)], fill)


def _nanmin_arg(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Row minimum and its position; NaN / -1 for all-NaN rows."""
    f = np.where(np.isnan(m), np.inf, m)
    j = np.argmin(f, axis=1)
    v = f[np.arange(len(f)), j]
    empty = np.isinf(v)
    return np.where(empty, np.nan, v), np.where(empty, -1, j)


def _nanmax(m: np.ndarray) -> np.ndarray:
    """Row maximum ignoring NaN; NaN for all-NaN rows."""
    f = np.where(np.isnan(m), -np.inf, m)
    v = f.max(axis=1) if f.shape[1] else np.full(len(f), -np.inf)
    return np.where(np.isinf(v), np.nan, v)


def b2_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """B2 phase 1 at every hour of a regular hourly frame (NOTES §7 B2): the same calls as scripts/12_b2_catalogue.py
    on gcr (`matched_filter_bank`, sep_gcr hours masked, overdispersion `calibration.PHI`) and on its two parts
    (`calibration.b2_parts`, template chosen on gcr). The scan of an onset at t uses [t - 72 h, t + 168 h): at the
    end of a series (or of a saved window) the missing hours weigh 0, as for the real series at its end.

    Args:
        df: hours with gcr_counts, n_valid_gcr, ch8_counts, n_valid_ch, sep_gcr (any index: a RangeIndex gets a
            dummy hourly one, only the spacing matters).
    Returns:
        On the index of `df`, with a decrease > 0: b2_score (T of the best template of the bank with its onset at
        this hour), b2_depth (its relative depth on gcr), b2_amp_ch8 and b2_amp_elec (relative depth of ch8 and of
        the electron part with the same template).
    """
    from .calibration import PHI, b2_parts
    from .detection import matched_filter_bank

    idx = df.index if isinstance(df.index, pd.DatetimeIndex) else pd.date_range("2000-01-01", periods=len(df),
                                                                                 freq="1h")
    d = pd.DataFrame({c: num_col(df, c) for c in ("gcr_counts", "n_valid_gcr", "ch8_counts", "n_valid_ch")}, index=idx)
    mask = pd.Series(flag_col(df, "sep_gcr"), index=idx)
    scan = matched_filter_bank(d["gcr_counts"], d["n_valid_gcr"], mask=mask, phi=PHI["gcr"])
    parts = b2_parts(d, scan, mask)
    return pd.DataFrame({"b2_score": scan["T"].to_numpy(), "b2_depth": scan["depth"].to_numpy(),
                         "b2_amp_ch8": parts["depth_ch8"].to_numpy(),
                         "b2_amp_elec": parts["depth_electrons"].to_numpy()}, index=df.index)


def _with_b2(df: pd.DataFrame, fc: dict) -> pd.DataFrame:
    """`df` plus the hourly B2 columns that config `features` asks for and `df` does not have yet."""
    want = [c for c in [*(fc.get("b2_columns") or {}), fc.get("b2_score_col")] if c]
    missing = [c for c in dict.fromkeys(want) if c not in df.columns]
    if not missing:
        return df
    unknown = [c for c in missing if c not in B2_HOURLY]
    if unknown:
        raise ValueError(f"features.b2_columns / b2_score_col: {unknown} are neither columns of the hourly frame "
                         f"nor computed by b2_hourly {B2_HOURLY}")
    b = b2_hourly(df)
    df = df.copy()
    for c in missing:
        df[c] = b[c].to_numpy()
    return df


# ----------------------------------------------------------------------------------------------------
# Core: features at given positions of a regular hourly series
# ----------------------------------------------------------------------------------------------------
def _channel(df: pd.DataFrame, cols: tuple[str, str], sep_gcr: np.ndarray, fc: dict, i: np.ndarray) -> dict:
    """Counts, valid minutes, rate, cumulative sums and pre-anchor level of one GCR channel."""
    C, M = num_col(df, cols[0]), num_col(df, cols[1])
    ok = np.isfinite(C) & np.isfinite(M) & (M > 0) & ~sep_gcr
    C, M = np.where(ok, C, np.nan), np.where(ok, M, 0.0)
    r = np.where(ok, C / np.where(ok, M, 1.0), np.nan)
    pre = fc["pre_h"]
    level = pd.Series(r).rolling(pre, min_periods=fc["min_pre_h"]).median().shift(1).to_numpy()
    cs = {"C": _cs(C), "M": _cs(M), "ok": _cs(ok)}
    return {"C": C, "M": M, "r": r, "ok": ok, "cs": cs, "L": level[i], "Mpre": _wsum(cs["M"], i, -pre, 0)}


def _mean_rel(ch: dict, i: np.ndarray, a: int, b: int, min_cov: float) -> tuple[np.ndarray, np.ndarray]:
    """Mean rate of [i + a, i + b) relative to the pre-anchor level, and its Poisson sigma (post-window
    counts + median of the pre-window, variance of a median ~ pi/2 that of a mean)."""
    cs = ch["cs"]
    Cs, Ms, nv = _wsum(cs["C"], i, a, b), _wsum(cs["M"], i, a, b), _wsum(cs["ok"], i, a, b)
    L, Mpre = ch["L"], ch["Mpre"]
    good = (nv >= min_cov * (b - a)) & (Ms > 0) & np.isfinite(L) & (L > 0) & (Mpre > 0)
    Ms1, L1, Mpre1 = np.where(good, Ms, 1.0), np.where(good, L, 1.0), np.where(good, Mpre, 1.0)
    rel = Cs / Ms1 / L1 - 1
    sig = np.sqrt(Cs / Ms1 ** 2 + np.pi / 2 * L1 / Mpre1) / L1
    return np.where(good, rel, np.nan), np.where(good, sig, np.nan)


def _smoothed_rate(ch: dict, w: int, min_h: int) -> np.ndarray:
    """Centred w-hour rate (sum of counts / sum of minutes), NaN with fewer than min_h valid hours."""
    roll = lambda x: pd.Series(x).rolling(w, center=True, min_periods=1).sum().to_numpy()  # noqa: E731
    sC, sM, sn = roll(np.nan_to_num(ch["C"])), roll(ch["M"]), roll(ch["ok"].astype(float))
    return np.where((sn >= min_h) & (sM > 0), sC / np.where(sM > 0, sM, 1.0), np.nan)


def _shape(srate: np.ndarray, L: np.ndarray, i: np.ndarray, fc: dict) -> dict:
    """Minimum of the smoothed series in [t, t + post_h) relative to the level, time to it, fall time (to
    fall_frac of the depth), recovery half-time (back to rec_frac of the depth), their ratio, flag "recovery
    not reached", recovery slope over rec_slope_h after the minimum (per day)."""
    post = fc["post_h"]
    jj = np.arange(post)
    S = _take(srate, i[:, None] + jj[None, :]) / L[:, None] - 1
    mn, jm = _nanmin_arg(S)
    drop = np.isfinite(mn) & (mn < 0)
    rows = np.arange(len(S))
    fall = np.argmax((S <= fc["fall_frac"] * mn[:, None]) & (jj[None, :] <= jm[:, None]), axis=1).astype(float)
    after = (S >= fc["rec_frac"] * mn[:, None]) & (jj[None, :] > jm[:, None])
    reached = after.any(axis=1)
    rec = np.where(reached, np.argmax(after, axis=1) - jm, np.nan).astype(float)
    k = jm + fc["rec_slope_h"]
    s_k = np.where(k < post, S[rows, np.clip(k, 0, post - 1)], np.nan)
    return {
        "gcr_min_rel": mn,
        "gcr_t_min_h": np.where(np.isfinite(mn), jm, np.nan).astype(float),
        "gcr_rec_slope": np.where(drop, (s_k - mn) / (fc["rec_slope_h"] / 24), np.nan),
        "gcr_fall_h": np.where(drop, fall, np.nan),
        "gcr_rec_half_h": np.where(drop, rec, np.nan),
        "gcr_fall_rec_ratio": np.where(drop & reached, fall / np.maximum(rec, 1.0), np.nan),
        "gcr_rec_not_reached": np.where(drop, (~reached).astype(float), np.nan),
    }


def _pre_window(ch: dict, i: np.ndarray, fc: dict) -> dict:
    """Scatter of the hourly relative rate in [t - pre_h, t) in units of its median Poisson sigma, and its
    linear slope (per day): slow variations or a disturbed background before the anchor."""
    pre = fc["pre_h"]
    jp = i[:, None] + np.arange(-pre, 0)[None, :]
    L = ch["L"][:, None]
    y = _take(ch["r"], jp) / L - 1
    s_h = np.sqrt(_take(ch["C"], jp)) / _take(ch["M"], jp) / L
    w = np.isfinite(y)
    n = w.sum(axis=1)
    enough = n >= fc["min_pre_h"]
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        scatter = np.nanstd(y, axis=1) / np.nanmedian(np.where(w, s_h, np.nan), axis=1)
        x = np.broadcast_to(np.arange(-pre, 0) / 24.0, y.shape)
        xm = np.where(w, x, 0).sum(1) / np.maximum(n, 1)
        ym = np.where(w, y, 0).sum(1) / np.maximum(n, 1)
        dx = np.where(w, x - xm[:, None], 0)
        slope = (dx * np.where(w, y - ym[:, None], 0)).sum(1) / (dx ** 2).sum(1)
    return {"gcr_pre_scatter": np.where(enough, scatter, np.nan), "gcr_pre_slope": np.where(enough, slope, np.nan)}


def _features_at(df: pd.DataFrame, i: np.ndarray, refs: dict, fc: dict) -> pd.DataFrame:
    """Features at the positions i of a regular hourly frame (one row per hour, possibly all-NaN rows)."""
    i = np.asarray(i, dtype=np.int64)
    out = {}
    if len(i) == 0:
        return pd.DataFrame(columns=feature_names(fc, df.columns))
    pre, post, mc = fc["pre_h"], fc["post_h"], fc["min_cov"]
    sep_gcr = flag_col(df, "sep_gcr")
    ch = {k: _channel(df, cols, sep_gcr, fc, i) for k, cols in GCR_CHANNELS.items()}
    g = ch["gcr"]

    # drop
    for k in fc["drop_h"]:
        rel, sig = _mean_rel(g, i, 0, k, mc)
        out[f"gcr_drop{k}"] = rel
        out[f"gcr_drop{k}_sig"] = rel / sig
    early = _mean_rel(g, i, 0, 24, mc)[0]
    late = _mean_rel(g, i, 24, 72, mc)[0]
    out["gcr_late_minus_early"] = late - early
    srate = _smoothed_rate(g, fc["smooth_h"], fc["min_smooth_h"])
    for c0 in range(0, len(i), fc.get("chunk", 50000)):
        sl = slice(c0, c0 + fc.get("chunk", 50000))
        part = {**_shape(srate, g["L"][sl], i[sl], fc), **_pre_window({**g, "L": g["L"][sl]}, i[sl], fc)}
        for key, v in part.items():
            out.setdefault(key, np.empty(len(i)))[sl] = v

    # coherence of the two GCR measurements
    for k in fc["coherence_h"]:
        r8, s8 = _mean_rel(ch["ch8"], i, 0, k, mc)
        re, se = _mean_rel(ch["elec"], i, 0, k, mc)
        out[f"ch8_drop{k}"], out[f"elec_drop{k}"] = r8, re
        out[f"coh_sig{k}"] = (re - r8) / np.sqrt(s8 ** 2 + se ** 2)

    # SEP context
    sp, sq = fc["sep_pre_h"], fc["sep_post_h"]
    js = i[:, None] + np.arange(-sp, sq + 1)[None, :]
    for c in ("ch1", "hi2"):
        x = np.log10(np.maximum(num_col(df, f"{c}_rate"), 1e-6) / refs[f"{c}_ref"])
        out[f"sep_{c}_max"] = _nanmax(_take(x, js))
    f = _take(flag_col(df, "sep_flag"), i[:, None] + np.arange(-sp, 1)[None, :], fill=False).astype(bool)
    out["sep_hours_since"] = np.where(f.any(axis=1), sp - np.argmax(f, axis=1), np.nan).astype(float)
    for c in ("sep_gcr", "sep_tail"):
        cs = _cs(flag_col(df, c))
        out[f"{c}_frac_pre"] = _wsum(cs, i, -pre, 0) / pre
        out[f"{c}_frac_post"] = _wsum(cs, i, 0, post) / post

    # data quality
    present = _cs(np.isfinite(num_col(df, "gcr_counts")) & (np.nan_to_num(num_col(df, "n_valid_gcr")) > 0))
    out["valid_frac_pre"] = _wsum(present, i, -pre, 0) / pre
    out["valid_frac_post"] = _wsum(present, i, 0, post) / post
    out["gcr_xrel"] = _take(num_col(df, "gcr_xrel"), i)

    # B2: the score is the maximum within +-b2_max_h of the anchor; the other columns of config
    # `features.b2_columns` are read at the hour of that maximum (depth and amplitudes of the same candidate
    # onset); without a score column they are read at the anchor
    sc = fc.get("b2_score_col")
    has_sc = bool(sc) and sc in df.columns
    at = i
    if has_sc:
        b = fc["b2_max_h"]
        j = i[:, None] + np.arange(-b, b + 1)[None, :]
        S = _take(num_col(df, sc), j)
        at = np.where(np.isfinite(S).any(axis=1), j[np.arange(len(i)), np.argmax(np.where(np.isnan(S), -np.inf, S),
                                                                                  axis=1)], i)
    for col, name in (fc.get("b2_columns") or {}).items():
        if col in df.columns:
            out[name] = _take(num_col(df, col), at)
    if has_sc:
        out["b2_score_max"] = _nanmax(S)

    with np.errstate(invalid="ignore", divide="ignore"):
        res = pd.DataFrame(out)
    return res.replace([np.inf, -np.inf], np.nan).astype("float32")


def feature_names(fc: dict, columns=()) -> list[str]:
    """Names of the M1 input features, in the order of the feature table.

    Args:
        fc: config `features` (drop_h, coherence_h, optional b2_columns and b2_score_col).
        columns: columns present in the feature table; the B2 features are listed only if they are there
            (feature versions without B2, e.g. m1_features_v1).
    Returns:
        List of column names.
    """
    names = [n for k in fc["drop_h"] for n in (f"gcr_drop{k}", f"gcr_drop{k}_sig")]
    names += ["gcr_late_minus_early", "gcr_min_rel", "gcr_t_min_h", "gcr_rec_slope", "gcr_fall_h", "gcr_rec_half_h",
              "gcr_fall_rec_ratio", "gcr_rec_not_reached", "gcr_pre_scatter", "gcr_pre_slope"]
    names += [n for k in fc["coherence_h"] for n in (f"ch8_drop{k}", f"elec_drop{k}", f"coh_sig{k}")]
    names += ["sep_ch1_max", "sep_hi2_max", "sep_hours_since", "sep_gcr_frac_pre", "sep_gcr_frac_post",
              "sep_tail_frac_pre", "sep_tail_frac_post", "valid_frac_pre", "valid_frac_post", "gcr_xrel"]
    names += [n for c, n in (fc.get("b2_columns") or {}).items() if c in columns or n in columns]
    if fc.get("b2_score_col") and (fc["b2_score_col"] in columns or "b2_score_max" in columns):
        names.append("b2_score_max")
    return names


def families(columns) -> dict[str, list[str]]:
    """Feature families of NOTES §7.2 (for the ablations and the importance per family).

    Args:
        columns: feature names.
    Returns:
        {family: features} for drop, asymmetry, coherence, sep, quality, b2.
    """
    fam = {"drop": [], "asymmetry": [], "coherence": [], "sep": [], "quality": [], "b2": []}
    asym = {"gcr_fall_h", "gcr_rec_half_h", "gcr_fall_rec_ratio", "gcr_rec_not_reached"}
    for c in columns:
        if c.startswith("b2_"):
            fam["b2"].append(c)
        elif c in asym:
            fam["asymmetry"].append(c)
        elif c.startswith(("ch8_", "elec_", "coh_")):
            fam["coherence"].append(c)
        elif c.startswith("sep_"):
            fam["sep"].append(c)
        elif c in ("valid_frac_pre", "valid_frac_post", "gcr_xrel"):
            fam["quality"].append(c)
        elif c.startswith("gcr_"):
            fam["drop"].append(c)
    return fam


# ----------------------------------------------------------------------------------------------------
# Entry points
# ----------------------------------------------------------------------------------------------------
def _with_electrons(h: pd.DataFrame) -> pd.DataFrame:
    """The table with elec_counts (gcr minus its ch8 part) added if missing."""
    if "elec_counts" in h.columns:
        return h
    from .dataset import electron_counts
    return h.assign(elec_counts=electron_counts(h))


def _b2_inputs(fc: dict, columns) -> list[str]:
    """B2 columns of config `features` present in `columns` (depth / amplitude columns, then the score)."""
    cols = [c for c in (fc.get("b2_columns") or {}) if c in columns]
    sc = fc.get("b2_score_col")
    return cols + ([sc] if sc and sc in columns and sc not in cols else [])


def series_features(h: pd.DataFrame, refs: dict, cfg: dict, times=None) -> pd.DataFrame:
    """Features of one continuous hourly series (real hourly table, null data of the dataset). Missing hours are
    added as empty rows, so the windows of the features always span the same number of hours.

    Args:
        h: hourly series with a DatetimeIndex or a `time` column.
        refs: `quiet_refs`.
        cfg: configuration (block `features`).
        times: anchor times (default: every hour); they must be on the hourly grid of the series.
    Returns:
        One row per anchor: time and the features (`feature_names`).
    """
    fc = cfg["features"]
    h = _with_electrons(h)
    if "time" in h.columns:
        h = h.set_index("time")
    h = h.sort_index()
    grid = pd.date_range(h.index[0], h.index[-1], freq="1h")
    df = h[[c for c in INPUT_COLS + _b2_inputs(fc, h.columns) if c in h.columns]].reindex(grid)
    df = _with_b2(df, fc)
    t = h.index if times is None else pd.DatetimeIndex(times)
    pos = grid.get_indexer(t)
    if (pos < 0).any():
        raise ValueError("some anchor times are not on the hourly grid of the series")
    f = _features_at(df.reset_index(drop=True), pos, refs, fc)
    f.insert(0, "time", t)
    return f


def dataset_features(hours: pd.DataFrame, windows: pd.DataFrame, events: pd.DataFrame, refs: dict,
                     cfg: dict, all_hours: bool = False) -> pd.DataFrame:
    """Anchors of saved synthetic windows and their features.

    Anchors lie in [visible start + pre_h, visible end - post_h] (the whole M1 window inside the visible span).
    Training anchors (`train` = True): all positives, negatives every `neg_stride_h` hours (neighbouring hours are
    nearly the same sample), no ignore anchors.

    Args:
        hours, windows, events: `dataset.load` (with labels).
        refs: `quiet_refs`; cfg: configuration (block `features`).
        all_hours: return every hour of the anchor span (to score held-out windows hour by hour), the others with
            `train` = False.
    Returns:
        Meta columns window_id, fold, type, time, label, train, and the nearest injected event of the window
        (`ev_row` = row of `events`, -1 if none; `ev_dt_h` = anchor - onset; `ev_depth_gcr`), then the features.
    """
    fc = cfg["features"]
    pre, post, pad = fc["pre_h"], fc["post_h"], fc["pad_h"]
    if pad < max(pre, post, fc["sep_pre_h"], fc["sep_post_h"]):
        raise ValueError("features.pad_h must cover the look-back and look-ahead of every feature")
    hours = _with_electrons(hours)
    w = windows.set_index("window_id")
    vs = hours["window_id"].map(w["vis_start"])
    rel = np.rint(((hours["time"] - vs) / H).to_numpy(dtype=float)).astype(np.int64)
    span = np.rint(((w["vis_end"] - w["vis_start"]) / H).to_numpy(dtype=float)).astype(np.int64)
    span = pd.Series(span, index=w.index)
    wids = np.sort(hours["window_id"].unique())
    stride = int(span.loc[wids].max()) + pad
    off = pd.Series(pad + np.arange(len(wids)) * stride, index=wids)
    pos = off.loc[hours["window_id"]].to_numpy() + rel

    extra = _b2_inputs(fc, hours.columns)
    total = pad + len(wids) * stride
    cols = {}
    for c in INPUT_COLS + extra:
        x = np.full(total, np.nan)
        x[pos] = hours[c].to_numpy(dtype="float64", na_value=np.nan)
        cols[c] = x
    df = _with_b2(pd.DataFrame(cols), fc)

    lab = hours["label"].to_numpy()
    hi = hours["window_id"].map(span).to_numpy() - post
    zone = (rel >= pre) & (rel <= hi)
    train = zone & ((lab == 1) | ((lab == 0) & ((rel - pre) % fc["neg_stride_h"] == 0)))
    keep = zone if all_hours else train
    a = hours.loc[keep, ["window_id", "time", "label"]].reset_index(drop=True)
    a["train"] = train[keep]
    a.insert(1, "fold", a["window_id"].map(w["fold"]).to_numpy())
    a.insert(2, "type", a["window_id"].map(w["type"]).to_numpy())

    ev_row, ev_dt, ev_depth = np.full(len(a), -1), np.full(len(a), np.nan), np.full(len(a), np.nan)
    if len(events) and len(a):
        ev = events.reset_index(drop=True)[["window_id", "onset", "depth_gcr"]].reset_index(names="ev_row")
        m = a[["window_id", "time"]].reset_index(names="a_row").merge(ev, on="window_id")
        m["dt"] = ((m["time"] - m["onset"]) / H).astype(float)
        m = m.loc[m["dt"].abs().groupby(m["a_row"]).idxmin()]
        r = m["a_row"].to_numpy()
        ev_row[r], ev_dt[r], ev_depth[r] = m["ev_row"].to_numpy(), m["dt"].to_numpy(), m["depth_gcr"].to_numpy()
    a["ev_row"], a["ev_dt_h"], a["ev_depth_gcr"] = ev_row, ev_dt, ev_depth

    f = _features_at(df, pos[keep], refs, fc)
    return pd.concat([a, f], axis=1)


def load_anchors(f_dir: Path) -> pd.DataFrame:
    """All the anchors-fold-<k>.parquet files of a feature folder (scripts/15_m1_features.py) in one table.

    Args:
        f_dir: <processed_dir>/<dataset.version>/<features.version>/.
    Returns:
        The anchors of every fold, in fold order.
    Raises:
        SystemExit: no feature file in f_dir (the calling script stops with a hint on how to make them).
    """
    files = sorted(Path(f_dir).glob("anchors-fold-*.parquet"))
    if not files:
        raise SystemExit(f"no feature files in {f_dir}: run scripts/15_m1_features.py first")
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
