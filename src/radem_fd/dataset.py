"""Synthetic training set for B2 thresholds, M1 and M2 (dataset builder, NOTES §6.3, §7.1, §7.4).

Real hourly RADEM data are the hosts; FDs / SEPs are injected with the V5 injector (synthetic.py v2)
and baselines / flags are recomputed with the code of the real pipeline (synthetic.rederive).

Main ideas (decision 24/11: cross-validation on synthetic data, real test = gold set of the quiz)
- **No train / val / test split of the synthetic data.** The calendar months of the scope are the blocks;
  each month goes to one of `n_folds` cross-validation folds, balanced by the hours that can actually host
  windows after the real-event exclusions (greedy, largest first), then by SEP fraction. Models are tuned
  by group k-fold on these folds (hyper-parameters, thresholds at a fixed false-alarm rate, out-of-fold
  synthetic metrics), retrained on all folds, and tested on the real gold set (+ NASA matching).
- **Visible span inside one block.** Each window has a *visible* span (what the models see, 14 days,
  the M2 crop) that lies entirely inside its month, at least `block_margin_d` from the month edges. Only
  the warm-up before it (invisible to the models) may come from the previous month. The warm-up is 43
  days, so that baselines and flags equal those of the real table: `sep_flag` uses a 14-day rolling
  median and a 14-day rolling median of the deviations from it (MAD) → 28 days of history; the causal
  14-day baseline leaves out the `sep_flag` hours → 14 days more (checked on the real data: with 15 days
  the gcr x_rel of plain windows differed from the real table in 14 % of the hours, by up to 1.8 %; with
  29 days in 2.6 %, by up to 0.16 %; with 43 days identical).
- **Window types** (decision 24/11): FD (+ SEP before with p 0.5, + second FD with p 0.15), SEP-only and
  plain (no injection) in the proportions of the config, hosts sampled uniformly over all allowed visible
  spans. Null data = the real hourly table of every month with its fold, unchanged, never filtered by the
  real-event catalogues (false-alarm rate, NOTES §7.4).
- **Real events** come from catalogue files listed in the config (B1, B2 at a low threshold, gold-set
  events once the quiz is done). Events of every catalogue make the anchors near them *ignore* in every
  window. Those of the catalogues without `labels_only` are also kept out of the hosts (FD onsets at
  least `strong_exclude_d` from a strong real event, negative windows with no real event in or near their
  visible span) and mark `near_real` in the null data. `gold_overlap` checks that no gold-set event is
  close to a window.
- **Labels are not stored per hour**: the event table holds the true onsets, `anchor_labels` derives the
  hourly labels (positive ±6 h, ignore 6–24 h, ignore if shallower than 2 %) at loading time, so the
  tolerances can change without regenerating.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import synthetic as syn

H = pd.Timedelta("1h")
D = pd.Timedelta("1D")
TYPES = ("fd", "sep", "plain", "mirror")   # mirror: real host with the GCR counts reflected (hard negatives)
LABEL_POS, LABEL_NEG, LABEL_IGNORE = 1, 0, -1

# columns of the hourly table that the injector needs (counts, rates, coverage, baselines)
HOST_COLS = ["ch1_counts", "ch1_rate", "ch2_counts", "ch2_rate", "ch8_counts", "ch8_rate", "hi2_counts",
             "hi2_rate", "gcr_counts", "gcr_rate", "n_valid_ch", "n_valid_hi", "n_valid_gcr", "ch8_baseline",
             "hi2_baseline", "gcr_baseline", "in_scope"]
# columns saved for every visible hour (derived columns recomputed after the injection)
SAVE_COLS = ["ch1_counts", "ch2_counts", "ch8_counts", "hi2_counts", "gcr_counts", "ch1_rate", "ch2_rate",
             "ch8_rate", "hi2_rate", "gcr_rate", "n_valid_ch", "n_valid_hi", "n_valid_gcr",
             "ch8_baseline", "ch8_xrel", "ch8_z", "hi2_baseline", "hi2_xrel", "hi2_z",
             "gcr_baseline", "gcr_xrel", "gcr_z", "sep_flag", "sep_gcr", "sep_tail"]
FLAG_COLS = ("sep_flag", "sep_gcr", "sep_tail")


# ----------------------------------------------------------------------------------------------------
# Blocks and cross-validation folds
# ----------------------------------------------------------------------------------------------------
def month_blocks(h: pd.DataFrame) -> pd.DataFrame:
    """Calendar months of the scope (`in_scope` hours) as blocks: whole months go to one fold, so that the hours of
    a fold are not neighbours of training hours (the series is strongly autocorrelated).

    Args:
        h: real hourly table.
    Returns:
        One row per month: block (yyyymm), start, end (exclusive), scope_start / scope_end, sep_frac (fraction of
        sep_flag hours), valid_frac, n_hours.
    """
    s = h[h["in_scope"].astype(bool)]
    key = s.index.year * 100 + s.index.month
    rows = []
    for k, g in s.groupby(key):
        start = g.index[0].normalize().replace(day=1)
        rows.append({"block": int(k), "start": start, "end": start + pd.offsets.MonthBegin(1),
                     "scope_start": g.index[0], "scope_end": g.index[-1] + H,
                     "sep_frac": float(g["sep_flag"].astype(bool).mean()),
                     "valid_frac": float(g["gcr_counts"].notna().mean()), "n_hours": len(g)})
    return pd.DataFrame(rows)


def assign_folds(blocks: pd.DataFrame, n_folds: int) -> pd.DataFrame:
    """Cross-validation fold of every month, balancing the usable host hours (column `usable_h`) between the folds:
    months sorted by usable_h (then sep_frac, then block), each one to the fold with the fewest usable hours so far
    (ties: fewer months, then lower SEP fraction, then lower fold number). Months without usable hours (they only
    give null data) go to the fold with the fewest months, so the null data are spread over the folds.
    Deterministic.

    Args:
        blocks: `month_blocks` with usable_h.
        n_folds: number of folds.
    Returns:
        The blocks with a `fold` column.
    """
    b = blocks.copy()
    tot = np.zeros(n_folds)
    cnt = np.zeros(n_folds, dtype=int)
    sep = np.zeros(n_folds)
    fold = {}
    for _, r in b.sort_values(["usable_h", "sep_frac", "block"], ascending=[False, False, True]).iterrows():
        if r["usable_h"] > 0:
            f = min(range(n_folds), key=lambda i: (tot[i], cnt[i], sep[i], i))
        else:
            f = min(range(n_folds), key=lambda i: (cnt[i], tot[i], i))
        fold[r["block"]] = f
        tot[f] += r["usable_h"]
        cnt[f] += 1
        sep[f] += r["sep_frac"]
    b["fold"] = b["block"].map(fold).astype(int)
    return b


# ----------------------------------------------------------------------------------------------------
# Real events of the catalogues (host exclusions, ignore labels, near_real)
# ----------------------------------------------------------------------------------------------------
def load_catalogues(files: list[dict], root: Path, reference_fds: list[dict] | None = None) -> pd.DataFrame:
    """Real FD events from catalogue files (any detector) and the reference FDs of the config.

    Args:
        files: list of {file: path relative to the repo root or absolute (columns `onset` and optionally
            `depth`), optional min_depth, optional labels_only (default false; true = the events only make the
            anchors near them *ignore*: no host excluded, no near_real; for a low-threshold catalogue with many
            false alarms)}.
        root: repo root (for the relative paths).
        reference_fds: config channel_selection.reference_fds (start..end), or None.
    Returns:
        Events sorted by onset: onset, end, depth (NaN = unknown = strong), source, labels_only.
    """
    rows = []
    for f in files or []:
        p = Path(f["file"])
        p = p if p.is_absolute() else root / p
        if not p.exists():
            raise FileNotFoundError(f"catalogue {p} (dataset.exclude_catalogues) not found: make it first "
                                    "(README, Reproduce)")
        c = pd.read_csv(p, parse_dates=["onset"])
        if "min_depth" in f and "depth" in c:
            c = c[c["depth"] <= f["min_depth"]]
        for _, r in c.iterrows():
            t = pd.Timestamp(r["onset"])
            t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
            rows.append({"onset": t, "end": t, "depth": float(r["depth"]) if "depth" in c else np.nan,
                         "source": p.stem, "labels_only": bool(f.get("labels_only", False))})
    for e in reference_fds or []:
        rows.append({"onset": pd.Timestamp(e["start"], tz="UTC"), "end": pd.Timestamp(e["end"], tz="UTC"),
                     "depth": np.nan, "source": f"reference_{e['name']}", "labels_only": False})
    out = pd.DataFrame(rows, columns=["onset", "end", "depth", "source", "labels_only"])
    return out.sort_values("onset").reset_index(drop=True)


def _excluding(real: pd.DataFrame) -> pd.DataFrame:
    """The events that exclude hosts and mark near_real (not labels_only)."""
    return real[~real["labels_only"].astype(bool)] if "labels_only" in real else real


def _strong(real: pd.DataFrame, strong_depth: float) -> pd.DataFrame:
    """Real events deeper than strong_depth (depth <= strong_depth), or of unknown depth."""
    return real[real["depth"].isna() | (real["depth"] <= strong_depth)]


def _near(times: pd.DatetimeIndex, real: pd.DataFrame, pad: pd.Timedelta) -> np.ndarray:
    """True for the times within `pad` of any real event (from its onset to its end)."""
    out = np.zeros(len(times), dtype=bool)
    for _, r in real.iterrows():
        out |= (times > r["onset"] - pad) & (times < r["end"] + pad)
    return out


# ----------------------------------------------------------------------------------------------------
# Possible visible spans
# ----------------------------------------------------------------------------------------------------
def visible_starts(h: pd.DataFrame, blocks: pd.DataFrame, dc: dict) -> pd.DataFrame:
    """All hours that can start a visible span: the span [start, start + visible_d) inside the interior of one block
    (margin from its edges and from the scope edges) and enough valid gcr hours in it. The warm-up before it is cut
    at the start of the table when needed (as in the real pipeline).

    Args:
        h: real hourly table; blocks: `month_blocks`; dc: config `dataset`.
    Returns:
        start, block.
    """
    vis = dc["visible_d"] * D
    margin = dc["block_margin_d"] * D
    valid = h["gcr_counts"].notna().astype(float)
    n = int(vis / H)
    frac = valid.rolling(n, min_periods=1).mean().shift(-(n - 1))  # mean over [t, t + vis)
    rows = []
    for _, b in blocks.iterrows():
        lo = max(b["start"], b["scope_start"]) + margin
        hi = min(b["end"], b["scope_end"]) - margin - vis  # last allowed start
        if hi < lo:
            continue
        idx = h.index[(h.index >= lo) & (h.index <= hi)]
        idx = idx[(frac.reindex(idx) >= dc["min_valid_frac"]).to_numpy()]
        rows.append(pd.DataFrame({"start": idx, "block": b["block"]}))
    cols = ["start", "block"]
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=cols)


# ----------------------------------------------------------------------------------------------------
# Labels
# ----------------------------------------------------------------------------------------------------
def anchor_labels(times, events: pd.DataFrame, real_onsets=(), pos_h: float = 6, ignore_h: float = 24,
                  min_depth: float = 0.02, real_ignore_h: float = 48, depth_col: str = "depth_gcr") -> np.ndarray:
    """Label of every anchor hour (NOTES §7.1). Hours near a shallow or real event are ignored rather than negative,
    so that the model is not taught that an FD is not an FD.

    Args:
        times: anchor hours.
        events: injected events (onset and depth_col).
        real_onsets: onsets of real events of the catalogues.
        pos_h: half-width of the positive zone around an onset deeper than min_depth (hours).
        ignore_h: half-width of the ignore zone around any injected onset (so a whole FD shallower than min_depth
            is ignored, not positive).
        min_depth: smallest depth of a positive.
        real_ignore_h: half-width of the ignore zone around a real event (hours).
        depth_col: depth column of `events`.
    Returns:
        int8 array: 1 positive, -1 ignore, 0 negative (a positive always wins over ignore).
    """
    t = pd.DatetimeIndex(times)
    lab = np.zeros(len(t), dtype=np.int8)
    pos = np.zeros(len(t), dtype=bool)
    ign = np.zeros(len(t), dtype=bool)
    for _, e in events.iterrows():
        d = np.abs(np.asarray((t - e["onset"]) / H, dtype=float))
        if e[depth_col] < min_depth:
            ign |= d <= ignore_h
        else:
            pos |= d <= pos_h
            ign |= d <= ignore_h
    for r in real_onsets:
        ign |= np.abs(np.asarray((t - pd.Timestamp(r)) / H, dtype=float)) <= real_ignore_h
    lab[ign] = LABEL_IGNORE
    lab[pos] = LABEL_POS
    return lab


def add_labels(hours: pd.DataFrame, events: pd.DataFrame, windows: pd.DataFrame, **kw) -> pd.Series:
    """Hourly labels of saved windows, from the event table and the real events listed in `windows.real_onsets`.

    Args:
        hours: visible hours (window_id, time).
        events: events of the windows.
        windows: window table (real_onsets).
        **kw: tolerances of `anchor_labels`.
    Returns:
        Labels on the index of hours.
    """
    out = pd.Series(np.zeros(len(hours), dtype=np.int8), index=hours.index, name="label")
    ev = events.groupby("window_id")
    real = windows.set_index("window_id")["real_onsets"]
    for wid, g in hours.groupby("window_id"):
        e = ev.get_group(wid) if wid in ev.groups else events.iloc[0:0]
        r = [pd.Timestamp(x) for x in str(real.get(wid, "") or "").split(";") if x]
        out.loc[g.index] = anchor_labels(g["time"], e, r, **kw)
    return out


def electron_counts(hours: pd.DataFrame) -> pd.Series:
    """Electron part of gcr (gcr minus ch8) per hour, an independent measurement of the same GCR flux.

    Args:
        hours: table with gcr_counts, ch8_counts, n_valid_gcr, n_valid_ch.
    Returns:
        The electron counts; NaN if the two coverages differ (the difference would mix different minutes).
    """
    same = hours["n_valid_gcr"] == hours["n_valid_ch"]
    return (hours["gcr_counts"] - hours["ch8_counts"]).where(same)


def gold_overlap(windows: pd.DataFrame, gold_onsets, days: float = 14) -> pd.DataFrame:
    """Windows whose visible span is within `days` of a gold-set event: they must not be used to train a model tested
    on that event. Fix: add the gold events to `dataset.exclude_catalogues` and regenerate.

    Args:
        windows: window table (vis_start, vis_end).
        gold_onsets: onsets of the gold-set events.
        days: distance (days).
    Returns:
        window_id, gold_onset and distance_d (days, 0 = inside the span).
    """
    rows = []
    for g in gold_onsets:
        g = pd.Timestamp(g)
        g = g.tz_localize("UTC") if g.tzinfo is None else g
        dist = np.maximum((windows["vis_start"] - g) / D, (g - windows["vis_end"]) / D).clip(lower=0)
        close = windows[dist < days]
        rows.append(pd.DataFrame({"window_id": close["window_id"], "gold_onset": g, "distance_d": dist[dist < days]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["window_id", "gold_onset", "distance_d"])


# ----------------------------------------------------------------------------------------------------
# Observed depth (same measure as the injector study, scripts/09_injector_study.py)
# ----------------------------------------------------------------------------------------------------
def drop_curve(wr: pd.DataFrame, t: pd.Timestamp) -> pd.Series:
    """Deviation of gcr from its level before t, on the derived window.

    6 h mean of x_rel (sep_gcr hours removed, so an SEP does not fill the decrease) minus its median over
    the 72 h before t (0 if that median is undefined): an FD starting at t gives a negative dip.

    Args:
        wr: derived window (`synthetic.rederive`) with gcr_xrel and sep_gcr.
        t: onset time.
    Returns:
        Hourly series on the index of `wr`.
    """
    xm = wr["gcr_xrel"].where(~wr["sep_gcr"].astype(bool))
    lev = xm.loc[t - 72 * H:t - H].median()
    return xm.rolling(6, center=True, min_periods=3).mean() - (lev if np.isfinite(lev) else 0)


def observed_depth(wr: pd.DataFrame, t: pd.Timestamp) -> float:
    """Depth of the gcr decrease after t on the derived window, as the detectors would see it.

    Args:
        wr: derived window; t: onset.
    Returns:
        Minimum of `drop_curve` in [t, t + 5 d] with the sign changed (NaN if there is no valid hour).
    """
    seg = drop_curve(wr, t).loc[t:t + 5 * 24 * H].dropna()
    return -float(seg.min()) if len(seg) else np.nan


# ----------------------------------------------------------------------------------------------------
# Builder
# ----------------------------------------------------------------------------------------------------
def _counts(dc: dict) -> dict:
    """Number of windows of every type (rounding remainder added to the FD windows)."""
    n = dc["n_windows"]
    f = dc["type_frac"]
    k = {t: int(round(n * f.get(t, 0.0))) for t in TYPES}
    k["fd"] += n - sum(k.values())
    return k


def _pools(h: pd.DataFrame, starts: pd.DataFrame, real: pd.DataFrame, dc: dict) -> dict:
    """Allowed visible starts per window type. FD: starts with at least one allowed onset (far from strong
    real events, gcr data present) in [start + lo, start + hi], with the index range of those onsets in
    `on_idx`.
    SEP-only / plain: starts with no real event of any depth within negative_clear_d of the span.
    The labels_only events (load_catalogues) do not count here."""
    vis = dc["visible_d"] * D
    off_lo, off_hi = dc["onset_offset_d"]
    real = _excluding(real)
    strong = _strong(real, dc["strong_depth"])
    # FD onsets: far from strong real events and on an hour with gcr data (an onset inside a gap would be
    # a positive that no detector can see)
    on_idx = h.index[~_near(h.index, strong, dc["strong_exclude_d"] * D) & h["gcr_counts"].notna().to_numpy()]
    cand = pd.DatetimeIndex(starts["start"])
    lo_i = on_idx.searchsorted(cand + off_lo * D)
    hi_i = on_idx.searchsorted(cand + off_hi * D, side="right")
    fd_ok = hi_i > lo_i
    pad = dc["negative_clear_d"] * D
    neg_ok = np.array([not ((real["onset"] < v + vis + pad) & (real["end"] > v - pad)).any() for v in cand],
                      dtype=bool)
    # mirror: no SEP flag from mirror_clear_h before the span to its end (a reflected SEP would be a deep
    # fake decrease, and "SEP before + decrease = negative" would teach the opposite of the real FDs)
    sep_any = h[list(FLAG_COLS)].fillna(False).astype(bool).any(axis=1).astype(float)
    n_look = int((vis + dc.get("mirror_clear_h", 72) * H) / H)
    sep_ahead = sep_any.rolling(n_look, min_periods=1).max().shift(-(int(vis / H) - 1))   # [t - clear, t + vis)
    mir_ok = (sep_ahead.reindex(cand).fillna(1.0).to_numpy() == 0)
    return {"on_idx": on_idx, "fd": (cand[fd_ok], lo_i[fd_ok], hi_i[fd_ok]), "neg": cand[neg_ok],
            "mirror": cand[mir_ok], "fd_ok": fd_ok, "neg_ok": neg_ok, "mir_ok": mir_ok}


def _fd_record(w: pd.DataFrame, t: pd.Timestamp, fd: dict, wid: int, kind: str) -> dict:
    """One row of the event table for an FD injected at t in window wid."""
    bottom_h = syn.fd_depth_v2(np.array([0.0]), fd)[1]
    return {"window_id": wid, "kind": kind, "onset": t, "bottom": t + bottom_h * H,
            "depth_ch8": fd["depth"], "depth_gcr": syn.combined_depth(w, fd),
            "fall_h": fd["fall_h"], "slow": bool(fd.get("slow", False)), "tau_d": fd["tau_d"],
            "two_step": fd["two_step"], "step_frac": fd["step_frac"], "step_delay_h": fd["step_delay_h"],
            "plateau_h": fd["plateau_h"], "pre_depth": fd["pre_depth"], "pre_h": fd["pre_h"],
            **{f"ratio_{k}": v for k, v in fd["ratio"].items()}}


def prepare(h: pd.DataFrame, cfg: dict, real: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Everything the builder needs before drawing the windows.

    Args:
        h: real hourly table; cfg: configuration; real: real events (`load_catalogues`).
    Returns:
        The blocks with their usable host hours and folds, the allowed visible starts (with fd_ok, neg_ok,
        mirror_ok) and the pools per window type (`_pools`).
    """
    dc = cfg["dataset"]
    blocks = month_blocks(h)
    starts = visible_starts(h, blocks, dc)
    pools = _pools(h, starts, real, dc)
    starts = starts.assign(fd_ok=pools["fd_ok"], neg_ok=pools["neg_ok"], mirror_ok=pools["mir_ok"])
    use = starts.groupby("block")[["fd_ok", "neg_ok"]].sum()
    blocks["usable_fd_h"] = blocks["block"].map(use["fd_ok"]).fillna(0).astype(int)
    blocks["usable_neg_h"] = blocks["block"].map(use["neg_ok"]).fillna(0).astype(int)
    f = dc["type_frac"]
    blocks["usable_h"] = f["fd"] * blocks["usable_fd_h"] + (1 - f["fd"]) * blocks["usable_neg_h"]
    blocks = assign_folds(blocks, dc["n_folds"])
    return blocks, starts, pools


def _mirror_hosts(h: pd.DataFrame, dc: dict) -> pd.DataFrame | None:
    """Host table of the mirror windows (hard negatives, NOTES §6.3): GCR counts reflected around their slow
    reference (calibration.mirror_table), with every SEP-flagged hour left out of the reference. None if the
    dataset has no mirror window."""
    if _counts(dc)["mirror"] == 0:
        return None
    from .calibration import mirror_table
    return mirror_table(h, ["ch8", "gcr"], h[list(FLAG_COLS)].fillna(False).astype(bool).any(axis=1),
                        dc.get("mirror_days", 27))


def _draw_host(rng, typ: str, pool, lo_i, hi_i, on_idx, dc: dict) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Visible start of a window of type `typ` and its reference time: for an FD, an allowed onset hour in
    [start + lo, start + hi] (`_pools`); otherwise a random hour at the same offsets."""
    j = int(rng.integers(len(pool)))
    vs = pool[j]
    if typ == "fd":
        t = on_idx[int(rng.integers(lo_i[j], hi_i[j]))]
    else:
        off_lo, off_hi = dc["onset_offset_d"]
        t = (vs + float(rng.uniform(off_lo, off_hi)) * D).floor("h")
    return vs, t


def _inject_events(rng, w: pd.DataFrame, t: pd.Timestamp, typ: str, sc: dict, episodes: pd.DataFrame,
                   wid: int):
    """Inject the FD(s) and / or the SEP of one window: FD windows get an FD at t (with an SEP before it with
    probability sep.prob, and a second FD after it with probability second_fd_prob), SEP windows an SEP only,
    plain and mirror windows nothing.

    Returns:
        The injected window, the event records (`_fd_record`) and the SEP parameters (or None).
    """
    fd = syn.sample_fd_v2(rng, sc["fd"]) if typ == "fd" else None
    p_sep = sc["sep"]["prob"] if typ == "fd" else (1.0 if typ == "sep" else 0.0)
    sep = syn.sample_sep_v2(rng, sc["sep"], episodes) if rng.random() < p_sep else None
    wi = syn.inject_v2(w, t, fd, sep, rng) if (fd is not None or sep is not None) else w
    evs = []
    if fd is not None:
        evs.append(_fd_record(w, t, fd, wid, "fd"))
        if rng.random() < sc["second_fd_prob"]:
            t2 = (t + float(rng.uniform(*sc["second_fd_after_h"])) * H).floor("h")
            fd2 = syn.sample_fd_v2(rng, sc["fd"])
            fd2["depth"] = fd["depth"] * float(rng.uniform(*sc["second_fd_depth_ratio"]))
            wi = syn.inject_v2(wi, t2, fd2, None, rng)
            evs.append(_fd_record(w, t2, fd2, wid, "fd2"))
    return wi, evs, sep


def _window_record(wid, typ, t, vs, ve, evs, sep, wr, real, dc, block_of, fold_of) -> dict:
    """Row of the `windows` table: fold, block, visible span, injected events and SEP, the real onsets that give
    ignore labels (none for a mirror window: a reflected real event is a rise, not an FD) and the share of the
    visible hours with gcr data."""
    real_ign = dc["real_ignore_h"]
    r_in = real[(real["onset"] >= vs - real_ign * H) & (real["onset"] < ve + real_ign * H)]
    if typ == "mirror":
        r_in = r_in.iloc[:0]
    blk = int(block_of[vs])
    rec = {"window_id": wid, "fold": int(fold_of[blk]), "block": blk, "type": typ, "t_ref": t,
           "vis_start": vs, "vis_end": ve, "n_events": len(evs), "has_sep": sep is not None,
           "second_fd": len(evs) > 1, "real_onsets": ";".join(str(x) for x in r_in["onset"]),
           "valid_frac": float(wr.loc[vs:ve - H, "gcr_counts"].notna().mean())}
    if sep is not None:
        rec.update(sep_lead_h=sep["lead_h"], sep_rise_h=sep["rise_h"], sep_boost=sep["boost"],
                   sep_amp_gcr=sep["amp"]["gcr"], sep_amp_ch1=sep["amp"]["ch1"],
                   sep_amp_hi2=sep["amp"]["hi2"], sep_episode=sep["episode"])
    return rec


def _null_table(h: pd.DataFrame, blocks: pd.DataFrame, real: pd.DataFrame, dc: dict) -> pd.DataFrame:
    """Real in-scope hours of every month block with its fold, and `near_real`: within negative_clear_d of a known
    real event, where a detection is not a false alarm (NOTES §7.4)."""
    null = []
    for _, b in blocks.iterrows():
        seg = h.loc[(h.index >= b["start"]) & (h.index < b["end"]) & h["in_scope"].astype(bool), SAVE_COLS].copy()
        seg.insert(0, "time", seg.index)
        seg.insert(1, "near_real", _near(pd.DatetimeIndex(seg["time"]), _excluding(real),
                                         dc["negative_clear_d"] * D))
        seg.insert(0, "fold", int(b["fold"]))
        seg.insert(0, "block", int(b["block"]))
        null.append(seg.reset_index(drop=True))
    return _compact(pd.concat(null, ignore_index=True)) if null else pd.DataFrame()


def build(h: pd.DataFrame, cfg: dict, episodes: pd.DataFrame, real: pd.DataFrame, sigma: float,
          verbose: bool = False) -> dict:
    """Build the whole dataset in memory.

    Every window has its own random generator (SeedSequence(dataset.seed), one child per window type, one
    grandchild per window), so the dataset is the same at every run.

    Args:
        h: hourly table (scripts/01_preprocess_psa.py), with the derived columns.
        cfg: configuration (blocks `dataset`, `synthetic`).
        episodes: real SEP episodes (synthetic.sep_episodes), the gold-set ones already left out if wanted.
        real: real events (load_catalogues): all of them give the ignore labels (windows.real_onsets); those
            without labels_only are also kept out of the hosts and mark near_real.
        sigma: robust std of gcr_z on quiet hours (for sep_gcr, as in the real pipeline).
        verbose: print the number of windows per type.
    Returns:
        Dict with the tables `blocks` (months, usable hours, fold), `windows`, `events`, `hours` (visible hours of
        every window) and `null` (real hours of every month with its fold, and `near_real` = within
        negative_clear_d of a real event of the catalogues without labels_only).
    """
    sc, dc = cfg["synthetic"], cfg["dataset"]
    blocks, starts, pools = prepare(h, cfg, real)
    fold_of = blocks.set_index("block")["fold"]
    block_of = starts.set_index("start")["block"]
    vis, warm, tail = dc["visible_d"] * D, dc["warmup_d"] * D, dc["tail_d"] * D
    on_idx = pools["on_idx"]
    windows, events, hours = [], [], []
    wid = 0
    hm = _mirror_hosts(h, dc)
    for typ, sseq in zip(TYPES, np.random.SeedSequence(dc["seed"]).spawn(len(TYPES))):
        k = _counts(dc)[typ]
        lo_i = hi_i = None
        if typ == "fd":
            pool, lo_i, hi_i = pools["fd"]
        elif typ == "mirror":
            pool = pools["mirror"]
        else:
            pool = pools["neg"]
        if k > 0 and len(pool) == 0:
            raise RuntimeError(f"no possible host for the {typ} windows: the real-event exclusions cover "
                               "all the months (relax them)")
        for wseq in sseq.spawn(k):
            rng = np.random.default_rng(wseq)
            vs, t = _draw_host(rng, typ, pool, lo_i, hi_i, on_idx, dc)
            ve = vs + vis
            w = (hm if typ == "mirror" else h).loc[max(vs - warm, h.index[0]):ve + tail - H, HOST_COLS]
            wi, evs, sep = _inject_events(rng, w, t, typ, sc, episodes, wid)
            wr = syn.rederive(wi, cfg, sigma)
            for e in evs:
                e["obs_depth_gcr"] = observed_depth(wr, e["onset"])
                e["in_visible"] = bool(vs <= e["onset"] < ve)
            windows.append(_window_record(wid, typ, t, vs, ve, evs, sep, wr, real, dc, block_of, fold_of))
            events.extend(evs)
            vh = wr.loc[vs:ve - H, SAVE_COLS].copy()
            vh.insert(0, "time", vh.index)
            vh.insert(0, "window_id", np.int32(wid))
            hours.append(vh.reset_index(drop=True))
            wid += 1
        if verbose:
            print(f"  {typ}: {k} windows")
    out = {"blocks": blocks, "windows": pd.DataFrame(windows),
           "events": pd.DataFrame(events, columns=list(events[0]) if events else ["window_id", "onset", "depth_gcr"]),
           "hours": _compact(pd.concat(hours, ignore_index=True)) if hours else pd.DataFrame()}
    out["null"] = _null_table(h, blocks, real, dc)
    return out


def _compact(df: pd.DataFrame) -> pd.DataFrame:
    """float32 for the derived columns (counts stay float64: SEP counts can exceed 2**24), bool flags."""
    for c in df.columns:
        if c in FLAG_COLS:
            df[c] = df[c].fillna(False).astype(bool)
        elif c.endswith(("_baseline", "_xrel", "_z", "_rate")):
            df[c] = df[c].astype(np.float32)
    return df


def save(ds: dict, out_dir: Path, cfg: dict, part_windows: int = 2000) -> list[Path]:
    """Write the tables of `build` as Parquet (+ the config used) into out_dir; the visible hours go to
    `hours/fold-<k>-part-<i>.parquet` (a few tens of MB per file), the old hour files are removed first.

    Args:
        ds: output of `build`; out_dir: output folder; cfg: configuration.
        part_windows: windows per hour file.
    Returns:
        The files written.
    """
    import yaml
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for k, df in ds.items():
        if k == "hours":
            d = out_dir / "hours"
            d.mkdir(exist_ok=True)
            for old in d.glob("*.parquet"):
                old.unlink()
            fold = ds["windows"].set_index("window_id")["fold"]
            f_of = df["window_id"].map(fold)
            for fo in sorted(f_of.unique()):
                sub = df[f_of == fo]
                ids = sub["window_id"].unique()
                for i in range(0, len(ids), part_windows):
                    f = d / f"fold-{fo}-part-{i // part_windows:03d}.parquet"
                    sub[sub["window_id"].isin(ids[i:i + part_windows])].to_parquet(f, index=False)
                    files.append(f)
            continue
        f = out_dir / f"{k}.parquet"
        df.to_parquet(f, index=False)
        files.append(f)
    f = out_dir / "config_used.yaml"
    f.write_text(yaml.safe_dump({"dataset": cfg["dataset"], "synthetic": cfg["synthetic"]}, sort_keys=False),
                 encoding="utf-8")
    files.append(f)
    return files


def load(out_dir: Path, folds=None, labels: bool = True, **label_kw) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hours, windows and events of the given folds, read from a saved dataset.

    Args:
        out_dir: dataset folder (`save`).
        folds: fold or list of folds (None = all; e.g. folds=[0, 1, 2, 3] to train and folds=[4] to validate).
        labels: add the hourly `label` column (anchor_labels) with the tolerances of the dataset's
            config_used.yaml (dataset.labels, dataset.real_ignore_h).
        **label_kw: tolerances that override those of config_used.yaml.
    Returns:
        hours (with the electron part `elec_counts` and `label`), windows, events.
    """
    import yaml
    out_dir = Path(out_dir)
    used = yaml.safe_load((out_dir / "config_used.yaml").read_text(encoding="utf-8"))["dataset"]
    label_kw = {**used.get("labels", {}), "real_ignore_h": used.get("real_ignore_h", 48), **label_kw}
    windows = pd.read_parquet(out_dir / "windows.parquet")
    if folds is not None:
        folds = [folds] if np.isscalar(folds) else list(folds)
        windows = windows[windows["fold"].isin(folds)].reset_index(drop=True)
    parts = sorted((out_dir / "hours").glob("fold-*-part-*.parquet"))
    if folds is not None:
        parts = [p for p in parts if int(p.name.split("-")[1]) in folds]
    hours = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
    events = pd.read_parquet(out_dir / "events.parquet")
    events = events[events["window_id"].isin(windows["window_id"])].reset_index(drop=True)
    hours["elec_counts"] = electron_counts(hours)
    if labels:
        hours["label"] = add_labels(hours, events, windows, **label_kw)
    return hours, windows, events
